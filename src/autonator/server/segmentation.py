"""Candidates: masks proposed by SAM 2 (prompts, propagation), SAM 3 (text), Cellpose-SAM, the ridge filter and
morphology. Nothing is written into the labels until `accept`."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from autonator import models, render
from autonator.server.core import (CANDIDATES, candidate_on_plane, candidate_view, get_task, locate_plane,
                                   new_candidate, tool)


@tool
def segment(task: str, region: list[int], axis: str | None = None, index: int | None = None,
            points: list[list[int]] | None = None, point_labels: list[int] | None = None,
            box: list[int] | None = None, n_candidates: int = 3) -> list:
    """SAM 2.1 on one plane. region [row0, col0, row1, col1] is the crop SAM sees (keep it a few times larger
    than the object). points [[row, col], ...] with point_labels 1 (inside) / 0 (outside), and/or box
    [row0, col0, row1, col1], all in absolute voxels. Returns up to n_candidates candidate masks (yellow),
    best predicted first; accept one with `accept`."""
    t = get_task(task)
    axes, pbox, (r0, c0, r1, c1) = locate_plane(t, axis, index, region)
    raw = render.stretch(t.image(pbox))
    pts = [[p[1] - c0, p[0] - r0] for p in points] if points else None
    bx = [box[1] - c0, box[0] - r0, box[3] - c0, box[2] - r0] if box else None
    res = models.sam2_image(raw, pts, point_labels or ([1] * len(pts) if pts else None), bx)
    out = []
    for m, s in res[:n_candidates]:
        cid = new_candidate(t, "plane", pbox, m, s, f"segment {axis}={index}")
        out += [f"candidate {cid}: predicted IoU {s:.2f}, {int(m.sum())} px",
                candidate_view(t, axis, index, [r0, c0, r1, c1], m, cid, f"IoU {s:.2f}")]
    return out


@tool
def find(task: str, text: str, region: list[int] | None = None, axis: str | None = None, index: int | None = None,
         threshold: float = 0.5) -> list:
    """SAM 3: every instance of a concept named by a short noun phrase (e.g. "mitochondrion") in a plane
    region. Each instance becomes a candidate."""
    t = get_task(task)
    axes, pbox, reg = locate_plane(t, axis, index, region)
    raw = render.stretch(t.image(pbox))
    res = models.sam3_text(raw, text, threshold)
    if not res:
        return f"SAM 3 found no {text!r} above {threshold}"
    out = []
    allm = np.zeros(raw.shape[:2], np.int32)
    for k, (m, s) in enumerate(res, 1):
        cid = new_candidate(t, "plane", pbox, m, s, f"find {text!r}")
        out.append(f"candidate {cid}: score {s:.2f}, {int(m.sum())} px")
        allm[m] = 1
    out.append(candidate_view(t, axis, index, list(reg), allm, f"{len(res)} found", text))
    return out


@tool
def cellpose(task: str, region: list[int] | None = None, axis: str | None = None, index: int | None = None,
             diameter: float | None = None, channel: int | None = None, min_size: int = 15) -> list:
    """Cellpose-SAM: cell or nucleus instances in a plane region (default the whole plane). diameter: expected
    object diameter in pixels (None: Cellpose estimates it). channel: use only this channel of a multi-channel
    image (default: up to 3 channels as RGB). Objects smaller than min_size pixels are dropped. Returns one
    candidate holding all instances; `accept` it with instance=True to write each as its own object."""
    t = get_task(task)
    axes, pbox, reg = locate_plane(t, axis, index, region)
    im = t.image(pbox)
    if channel is not None and im.ndim == 3:
        im = im[..., channel]
    labels = models.cellpose_instances(render.stretch(im), diameter)
    ids, sizes = np.unique(labels[labels > 0], return_counts=True)
    labels[np.isin(labels, ids[sizes < min_size])] = 0
    n = len(ids) - int((sizes < min_size).sum())
    if n == 0:
        return "Cellpose-SAM found no objects"
    cid = new_candidate(t, "plane", pbox, labels > 0, None, f"cellpose diameter {diameter}", labels=labels)
    return [f"candidate {cid}: {n} objects, {int((labels > 0).sum())} px",
            candidate_view(t, axis, index, list(reg), labels > 0, cid, f"{n} objects")]


@tool
def propagate(task: str, axis: str, start: int, stop: int, region: list[int],
              prompts: list[dict] | None = None, from_candidate: int | None = None, from_class: str | None = None,
              prompt_index: int | None = None) -> list:
    """SAM 2.1 video propagation of one object through planes start..stop-1 along axis (3D tasks), inside
    region [row0, col0, row1, col1]. Prompts, any of: prompts [{"index", "points", "point_labels", "box"}]
    on one or more planes (absolute voxels); from_candidate (a plane candidate used as mask prompt); from_class
    with prompt_index (the class's current mask on that plane, restricted to the region). Returns one 3D
    candidate and a strip of planes to check."""
    t = get_task(task)
    if len(t.shape) != 3:
        raise ValueError("propagate needs a 3D task")
    if not 0 < stop - start <= 400:
        raise ValueError("propagate at most 400 planes per call")
    axes, _, (r0, c0, r1, c1) = locate_plane(t, axis, start, region)
    ai = t.spatial.index(axis)
    box3 = [slice(r0, r1), slice(c0, c1)]
    box3.insert(ai, slice(start, stop))
    vol = t.image(tuple(box3))
    vol = np.moveaxis(vol, ai, 0)
    lo, hi = np.percentile(vol, [0.5, 99.5])
    frames = np.clip((vol.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    pr: dict[int, dict] = {}
    for p in prompts or []:
        fi = int(p["index"]) - start
        pr[fi] = {"points": [[q[1] - c0, q[0] - r0] for q in p.get("points", [])] or None,
                  "labels": p.get("point_labels") or [1] * len(p.get("points", [])),
                  "box": [p["box"][1] - c0, p["box"][0] - r0, p["box"][3] - c0, p["box"][2] - r0] if p.get("box") else None}
    if from_candidate is not None:
        c = CANDIDATES[from_candidate]
        idx = next(b for b in c["box"] if isinstance(b, int))
        full = np.zeros((r1 - r0, c1 - c0), bool)
        cb = [b for b in c["box"] if isinstance(b, slice)]
        sub = c["mask"][max(0, r0 - cb[0].start):, max(0, c0 - cb[1].start):]
        rr, cc = max(0, cb[0].start - r0), max(0, cb[1].start - c0)
        h, w = min(sub.shape[0], full.shape[0] - rr), min(sub.shape[1], full.shape[1] - cc)
        full[rr:rr + h, cc:cc + w] = sub[:h, :w]
        pr[idx - start] = {"mask": full}
    if from_class is not None:
        v = t.class_value(from_class)
        pi = prompt_index if prompt_index is not None else start
        _, pb, _ = locate_plane(t, axis, pi, [r0, c0, r1, c1])
        pr[pi - start] = {"mask": np.asarray(t.semantic[pb]) == v}
    if not pr:
        raise ValueError("give prompts, from_candidate or from_class")
    bad = [k for k in pr if not 0 <= k < stop - start]
    if bad:
        raise ValueError(f"prompt planes outside start..stop: {[k + start for k in bad]}")
    m = models.sam2_propagate(frames, pr)
    m3 = np.moveaxis(m, 0, ai)
    cid = new_candidate(t, "volume", tuple(box3), m3, None, f"propagate {axis} {start}..{stop}")
    per = m.reshape(m.shape[0], -1).sum(1)
    show = sorted(set([start + int(k) for k in np.linspace(0, stop - start - 1, 6)] + [start + k for k in pr]))[:8]
    strip = []
    for i in show:
        strip.append(candidate_view(t, axis, i, [r0, c0, r1, c1], m[i - start], cid, f"{axis}={i}"))
    empty = int((per == 0).sum())
    return [f"candidate {cid}: {int(m.sum())} voxels over {stop - start} planes; {empty} planes empty; "
            f"area per plane min {per.min()}, median {int(np.median(per))}, max {per.max()}"] + strip


@tool
def ridges(task: str, region: list[int], sigma: float, threshold: float, axis: str | None = None,
           index: int | None = None, stop: int | None = None, within_class: str | None = None,
           within_candidate: int | None = None, dark: bool = True, min_size: int = 20, smooth: float = 1.5) -> list:
    """Thin lines (membranes, filaments): ridge filter at scale sigma (in pixels) on planes index..stop-1
    (one plane if stop is None), thresholded (0..1, response relative to the strongest ridges). Optionally
    kept only inside a class mask or a candidate (e.g. a SAM mask of the whole organelle). Removes components
    smaller than min_size pixels per plane. smooth: Gaussian denoising (pixels) before filtering. Returns a
    candidate."""
    t = get_task(task)
    stop = (index + 1) if (stop is None and index is not None) else stop  # 2D tasks: no index
    axes, _, (r0, c0, r1, c1) = locate_plane(t, axis, index, region)
    planes = []
    ai = t.spatial.index(axis) if len(t.shape) == 3 else None
    within = None
    if within_candidate is not None:
        within = CANDIDATES[within_candidate]
    for i in range(index if ai is not None else 0, stop if ai is not None else 1):
        _, pb, _ = locate_plane(t, axis, i, [r0, c0, r1, c1])
        r = models.ridges(render.stretch(t.image(pb)), sigma, dark, smooth) >= threshold
        if within_class:
            r &= np.asarray(t.semantic[pb]) == t.class_value(within_class)
        if within is not None:
            r &= candidate_on_plane(within, axis, i, pb, t)
        lab, n = ndimage.label(r, np.ones((3, 3)))
        if n:
            sz = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
            r = np.isin(lab, [k + 1 for k, s in enumerate(sz) if s >= min_size])
        planes.append(r)
    if ai is None:
        m, box = planes[0], locate_plane(t, axis, index, [r0, c0, r1, c1])[1]
        kind = "plane"
    else:
        m = np.moveaxis(np.stack(planes), 0, ai)
        b = [slice(r0, r1), slice(c0, c1)]
        b.insert(ai, slice(index, stop))
        box, kind = tuple(b), "volume"
        if stop - index == 1:
            m, box, kind = planes[0], locate_plane(t, axis, index, [r0, c0, r1, c1])[1], "plane"
    cid = new_candidate(t, kind, box, m, None, f"ridges sigma {sigma} thr {threshold}")
    if ai is None:
        return [f"candidate {cid}: {int(m.sum())} px", candidate_view(t, axis, index, [r0, c0, r1, c1], m, cid, "")]
    show = [index] if stop - index == 1 else sorted(set(int(k) for k in np.linspace(index, stop - 1, 4)))
    return [f"candidate {cid}: {int(m.sum())} px"] + [
        candidate_view(t, axis, i, [r0, c0, r1, c1], planes[i - index], cid, f"{axis}={i}") for i in show]


@tool
def combine(task: str, a: int, b: int, op: str) -> str:
    """Combine two candidates with the same box: op "and", "or", "minus" (a without b). Returns a new candidate."""
    ca, cb = CANDIDATES[a], CANDIDATES[b]
    if ca["box"] != cb["box"]:
        raise ValueError("candidates must share the same box (made on the same region and planes)")
    m = {"and": ca["mask"] & cb["mask"], "or": ca["mask"] | cb["mask"], "minus": ca["mask"] & ~cb["mask"]}[op]
    cid = new_candidate(get_task(task), ca["kind"], ca["box"], m, None, f"{a} {op} {b}")
    return f"candidate {cid}: {int(m.sum())} px"


@tool
def morph(task: str, candidate: int, op: str, radius: int = 1) -> str:
    """Morphology on a candidate (per plane for volumes along the first axis): dilate, erode, open, close,
    fill_holes, largest (keep the largest component), rim (the band of width radius inside the mask's
    border, e.g. a boundary membrane from an organelle mask). Returns a new candidate."""
    c = CANDIDATES[candidate]
    m = c["mask"]
    st = ndimage.generate_binary_structure(m.ndim, 1)
    f = {"dilate": lambda x: ndimage.binary_dilation(x, st, radius),
         "erode": lambda x: ndimage.binary_erosion(x, st, radius),
         "open": lambda x: ndimage.binary_opening(x, st, radius),
         "close": lambda x: ndimage.binary_closing(x, st, radius),
         "fill_holes": ndimage.binary_fill_holes}
    if op == "rim":
        out = m & ~ndimage.binary_erosion(m, st, radius, border_value=1)
    elif op == "largest":
        lab, n = ndimage.label(m)
        out = lab == (np.argmax(ndimage.sum(m, lab, range(1, n + 1))) + 1) if n else m
    elif op in f:
        out = f[op](m)
    else:
        raise ValueError("op: dilate, erode, open, close, fill_holes, largest, rim")
    cid = new_candidate(get_task(task), c["kind"], c["box"], out, None, f"{op}({candidate})")
    return f"candidate {cid}: {int(out.sum())} px"


@tool
def discard(candidates: list[int]) -> str:
    """Forget candidates."""
    for c in candidates:
        CANDIDATES.pop(c, None)
    return f"discarded {candidates}"
