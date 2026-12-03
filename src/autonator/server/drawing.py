"""Editable shapes: outlines and lines drawn as control points, edited by number, snapped to image features and
written into the labels only when accepted (geometry in autonator.shapes)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from mcp.server.mcpserver import Image
from scipy import ndimage

from autonator import models, render, shapes
from autonator.server.core import (as_image, candidate_view, CANDIDATES, get_task, locate_plane, new_candidate, tool,
                                   view_image)


def _plane_image(t, axis, index, region, channels=None) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """2D float 0..1 image of a plane region (selected channels stretched, then their maximum)."""
    axes, box, reg = locate_plane(t, axis, index, region)
    im = t.image(box).astype(np.float32)
    if im.ndim == 3:
        im = im[..., channels] if channels is not None else im
    else:
        im = im[..., None]
    lo, hi = np.percentile(im, [1, 99.7], axis=(0, 1))
    return np.clip((im - lo) / np.maximum(hi - lo, 1e-6), 0, 1).max(-1), reg


def _shape_view(t, s: dict, region=None, grid: int = 0, channel: int | None = None, others: bool = True,
                note: str = "", gamma: float | None = None, marks: list | None = None, compare=None,
                compare_channel: int | None = None) -> Image:
    """Raw | overlay with the shape's curve (cyan) and numbered control points (point 0 marked, numbers in
    drawing order); other shapes on the plane in grey. compare: another task whose image of the same region
    replaces the raw panel."""
    from PIL import ImageDraw
    axis, index = s.get("axis"), s.get("index")
    if region is None:
        r0, c0, r1, c1 = shapes.bbox(s)
        m = max(30, int(0.12 * max(r1 - r0, c1 - c0)))
        region = [r0 - m, c0 - m, r1 + m, c1 + m]
    axes, _, (r0, c0, r1, c1) = locate_plane(t, axis, index, region)
    gamma = s.get("gamma", 1.0) if gamma is None else gamma
    canvas = view_image(t, axis, index, [r0, c0, r1, c1], "semantic", "outline", True, grid=grid, channel=channel,
                         gamma=gamma, note=f"shape {s['id']} ({s['kind']}{', smooth' if s.get('smooth') else ''}) {note}")
    if compare is not None:
        _paste_left(canvas, compare, axis, index, (r0, c0, r1, c1), compare_channel, gamma, grid)
    x0, y0, k = render.panel_geometry(r1 - r0, c1 - c0, panel=1)
    d = ImageDraw.Draw(canvas)
    to = lambda p: (x0 + (p[1] - c0) * k, y0 + (p[0] - r0) * k)  # noqa: E731
    if others:
        for o in shapes.load_all(t.root).values():
            if o["id"] != s["id"] and o.get("axis") == axis and o.get("index") == index:
                oc = shapes.curve(o, 2.0)
                d.line([to(p) for p in oc] + ([to(oc[0])] if o["kind"] == "closed" else []),
                       fill=(150, 150, 150), width=1)
    C = shapes.curve(s, 1.0)
    pts = [to(p) for p in C] + ([to(C[0])] if s["kind"] == "closed" else [])
    d.line(pts, fill=(0, 255, 255), width=2)
    P = s["points"]
    cs = set(shapes.corner_ids(P))
    inside = [i for i, p in enumerate(P) if r0 <= p[0] < r1 and c0 <= p[1] < c1]
    every = max(1, int(np.ceil(len(inside) / 50)))
    every = next(e for e in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if e >= every)
    fn = render.font(11, True)
    for i in inside:
        X, Y = to(P[i])
        labelled = i % every == 0 or i == 0 or i in cs
        rad = 2.5 if (labelled or every == 1) else 1.2
        if i in cs:
            d.rectangle([X - 3.5, Y - 3.5, X + 3.5, Y + 3.5], fill=(255, 0, 255))
        else:
            d.ellipse([X - rad, Y - rad, X + rad, Y + rad], fill=(255, 60, 60) if i == 0 else (255, 255, 0))
        if labelled:
            d.text((X + 4, Y - 7), str(i), fill=(255, 255, 255), font=fn, stroke_width=2, stroke_fill=(0, 0, 0))
    for r, c in (marks or []):
        if r0 <= r < r1 and c0 <= c < c1:
            X, Y = to((r, c))
            d.line([(X - 3, Y - 3), (X + 3, Y + 3)], fill=(255, 0, 0), width=2)
            d.line([(X - 3, Y + 3), (X + 3, Y - 3)], fill=(255, 0, 0), width=2)
    if every > 1:
        d.text((x0 + 4, y0 + 4), f"numbers every {every} points; magenta squares = corners", fill=(255, 255, 255),
               font=fn, stroke_width=2, stroke_fill=(0, 0, 0))
    return as_image(canvas)


def _paste_left(canvas, u, axis, index, region: tuple[int, int, int, int], channel: int | None,
                gamma: float, grid: int = 0) -> None:
    """Put task u's image of the same plane region into the left panel (e.g. another channel of the specimen);
    grid lines, if any, are drawn again on top."""
    from PIL import Image as PILImage, ImageDraw
    r0, c0, r1, c1 = region
    if len(u.shape) == 2:
        axis, index = None, None
    _, box, reg = locate_plane(u, axis, index, [r0, c0, r1, c1])
    if reg != (r0, c0, r1, c1):
        raise ValueError(f"the compare task's plane does not cover region {list(region)}")
    im = u.image(box)
    if channel is not None and im.ndim == 3:
        im = im[..., channel]
    raw = render.stretch(im)
    if gamma != 1.0:
        raw = (255 * (raw / 255.0) ** gamma).astype(np.uint8)
    if raw.ndim == 2:
        raw = np.repeat(raw[..., None], 3, -1)
    x0, y0, k = render.panel_geometry(r1 - r0, c1 - c0, panel=0)
    size = (int((c1 - c0) * k), int((r1 - r0) * k))
    canvas.paste(PILImage.fromarray(raw).resize(size, PILImage.BILINEAR), (int(x0), int(y0)))
    if grid:  # the paste covered compose()'s grid in this panel
        d = ImageDraw.Draw(canvas)
        col = lambda v: (255, 255, 0) if v % (5 * grid) == 0 else (120, 120, 0)  # noqa: E731
        for v in range(int(np.ceil(c0 / grid) * grid), c1 + 1, grid):
            X = x0 + (v - c0) * k
            d.line([(X, y0), (X, y0 + size[1])], fill=col(v), width=1)
        for v in range(int(np.ceil(r0 / grid) * grid), r1 + 1, grid):
            Y = y0 + (v - r0) * k
            d.line([(x0, Y), (x0 + size[0], Y)], fill=col(v), width=1)
            d.text((x0 + 2, Y + 1), str(v), fill=(255, 255, 0), font=render.font(10))


def _shape_reply(t, s, msg, show=True, marks=None):
    out = [f"shape {s['id']}: {msg}; {len(s['points'])} points"]
    if show:
        out.append(_shape_view(t, s, marks=marks))
    return out


def _update(t, s, new_points, msg, show=True, marks=None, **changes):
    old = s["points"]
    s["points"] = [list(map(float, p)) for p in new_points]
    s.update(changes)
    shapes.put(t.root, s, old_points=old)
    return _shape_reply(t, s, msg, show, marks)


@tool
def shape_new(task: str, points: list[list[float]], kind: str = "closed", smooth: bool = True,
              axis: str | None = None, index: int | None = None, width: float = 3.0, note: str = "",
              show: bool = True) -> list:
    """Start an editable shape on one plane from rough points [[row, col], ...] (absolute voxels). kind: closed
    (an outline) or open (a line; accepted as a band of `width`). smooth: spline through the points instead of
    straight segments. Nothing is written into the labels until shape_accept. Returns the shape with its points
    numbered; edit it with shape_edit / shape_replace / shape_snap / shape_smooth / shape_push / shape_offset."""
    t = get_task(task)
    if kind not in ("closed", "open"):
        raise ValueError("kind must be closed or open")
    if len(points) < (3 if kind == "closed" else 2):
        raise ValueError("a closed shape needs at least 3 points, an open one 2")
    locate_plane(t, axis, index, None)
    s = shapes.put(t.root, {"axis": axis, "index": index, "kind": kind, "smooth": bool(smooth), "width": float(width),
                            "note": note, "points": [list(map(float, p)) for p in points]})
    return _shape_reply(t, s, "created", show)


@tool
def shape_from_candidate(task: str, candidate: int, tolerance: float = 1.5, smooth: bool = False,
                         show: bool = True) -> list:
    """Turn a candidate mask (from segment, find, ridges, ...) into an editable closed shape: the outline of its
    largest region, simplified to within `tolerance` px."""
    t = get_task(task)
    c = CANDIDATES.get(candidate)
    if c is None or c["task"] != task:
        raise ValueError(f"no candidate {candidate} for task {task}")
    if c["kind"] != "plane":
        raise ValueError("only single-plane candidates can become shapes")
    spatial_box = c["box"]
    ints = [i for i, b in enumerate(spatial_box) if isinstance(b, int)]
    axis = t.spatial[ints[0]] if ints else None
    index = int(spatial_box[ints[0]]) if ints else None
    sl = [b for b in spatial_box if isinstance(b, slice)]
    origin = (sl[0].start or 0, sl[1].start or 0)
    pts = shapes.from_mask(c["mask"], origin, tolerance)
    s = shapes.put(t.root, {"axis": axis, "index": index, "kind": "closed", "smooth": bool(smooth), "width": 3.0,
                            "note": f"from candidate {candidate}", "points": pts})
    return _shape_reply(t, s, f"from candidate {candidate}", show)


@tool
def shape_view(task: str, shape: int, region: list[int] | None = None, grid: int = 0, channel: int | None = None,
               others: bool = True, gamma: float | None = None, compare_task: str | None = None,
               compare_channel: int | None = None) -> list:
    """Look at a shape: left raw, right the curve (cyan) with its numbered control points (0 in red; when there
    are many, every n-th number is written). region crops (default: around the shape); zoom in with a small
    region to place points precisely; grid draws labelled lines every N voxels. gamma: display gamma (below 1
    brightens dim tissue); the value given is remembered for this shape's later views. compare_task: show that
    task's image of the same region as the left panel instead (e.g. another channel of the same specimen;
    compare_channel picks one of its channels); the plane must have the same size."""
    t = get_task(task)
    s = shapes.get(t.root, shape)
    if gamma is not None:
        s["gamma"] = float(gamma)
        shapes.put(t.root, s, keep_history=False)
    u = get_task(compare_task) if compare_task else None
    if u is not None:
        a, b = s.get("axis"), s.get("index")
        if locate_plane(t, a, b, None)[2] != locate_plane(u, None if len(u.shape) == 2 else a, b, None)[2]:
            raise ValueError(f"the planes of {task} and {compare_task} differ in size")
    note = f"left: {compare_task}" if u is not None else ""
    return [f"shape {shape}: {len(s['points'])} points, {s['kind']}{'; left panel ' + compare_task if u else ''}",
            _shape_view(t, s, region, grid, channel, others, note=note, compare=u, compare_channel=compare_channel)]


@tool
def shape_edit(task: str, shape: int, move: dict[str, list[float]] | None = None, delete: list[int] | None = None,
               insert_after: dict[str, list[list[float]]] | None = None, corner: list[int] | None = None,
               uncorner: list[int] | None = None, smooth: bool | None = None, kind: str | None = None,
               width: float | None = None, show: bool = True) -> list:
    """Edit control points by number (numbers as shown by shape_view, before this edit): move {"12": [row, col]},
    delete [3, 4], insert_after {"7": [[row, col], ...]} ("-1" inserts before point 0), corner [5, 9] marks
    sharp corners (the spline bends there, snapping and smoothing keep them; e.g. notch tips, petal corners),
    uncorner removes the mark. Also switch smooth, kind or width."""
    t = get_task(task)
    s = shapes.get(t.root, shape)
    pts = [list(p) for p in s["points"]]
    for i in (corner or []) + (uncorner or []):
        if not 0 <= int(i) < len(pts):
            raise ValueError(f"point {i} does not exist (0..{len(pts) - 1})")
    for i in corner or []:
        pts[int(i)] = [*pts[int(i)][:2], 1.0]
    for i in uncorner or []:
        pts[int(i)] = pts[int(i)][:2]
    new = shapes.edit_points(pts, move, delete, insert_after)
    ch = {k: v for k, v in (("smooth", smooth), ("kind", kind), ("width", width)) if v is not None}
    return _update(t, s, new, "edited", show, **ch)


@tool
def shape_replace(task: str, shape: int, points: list[list[float]], start: int | None = None,
                  stop: int | None = None, corners: list[int] | None = None, show: bool = True) -> list:
    """Redraw one section: points start..stop (inclusive; may wrap around on a closed shape) are replaced by the
    given points [[row, col], ...]. Or corners [a, b] (corner numbers in drawing order, wrapping on a closed
    shape): the points between the a-th and b-th corner are replaced and the two corners stay. For re-tracing a
    wrong stretch without touching the rest."""
    t = get_task(task)
    s = shapes.get(t.root, shape)
    sec = _section(s, start, stop, corners)
    if sec is None:
        raise ValueError("give start and stop, or corners")
    start, stop = sec
    note = ""
    P = shapes.xy(s["points"])
    if len(points) >= 2 and 0 <= start < len(P) and 0 <= stop < len(P):
        q = np.asarray(points, float)[:, :2]
        same = np.linalg.norm(q[0] - P[start]) + np.linalg.norm(q[-1] - P[stop])
        rev = np.linalg.norm(q[-1] - P[start]) + np.linalg.norm(q[0] - P[stop])
        if rev < same:  # given from the stop end: turn round so the outline does not cross itself
            points = points[::-1]
            note = " (points given from the stop end; reversed)"
    n_new = len(points)
    if corners is not None:  # the corners are names: keep them, replace what lies between
        points = [s["points"][start]] + list(points) + [s["points"][stop]]
    new = shapes.replace_section(s["points"], start, stop, points, s["kind"] == "closed")
    what = f"corners {corners[0]}..{corners[1]}" if corners is not None else f"points {start}..{stop}"
    return _update(t, s, new, f"{what} replaced by {n_new}{note}", show)


def _section(s: dict, start: int | None, stop: int | None, corners: list[int] | None) -> tuple[int, int] | None:
    """A section as point numbers, given either by point numbers or by corner numbers."""
    if corners is not None:
        if start is not None or stop is not None:
            raise ValueError("give corners or start/stop, not both")
        return shapes.corner_section(s["points"], corners, s["kind"] == "closed")
    if (start is None) != (stop is None):
        raise ValueError("give both start and stop, or neither")
    return (start, stop) if start is not None else None


def _snap_image(t, s: dict, reach: float, sigma: float, channels: list[int] | None):
    """The plane image around the whole shape (snapping samples all of it), and its origin."""
    r0, c0, r1, c1 = shapes.bbox(s, reach + 4 * sigma + 4)
    im, (r0, c0, r1, c1) = _plane_image(t, s.get("axis"), s.get("index"), [r0, c0, r1, c1], channels)
    return im, (r0, c0)


def _snap_message(feature: str, reach: float, sigma: float, info: dict) -> str:
    msg = (f"snapped to {feature} (reach {reach}, sigma {sigma}): {info['samples']} samples, shift "
           f"mean {info['mean_shift_px']:.1f} px, max {info['max_shift_px']:.1f} px; {info['at_reach_limit']} at the "
           f"reach limit, {info['weak_samples']} with a weak feature")
    if info.get("unchanged"):
        return (msg + f". NOT APPLIED: {info['weak_samples'] / max(info['samples'], 1):.0%} of the samples free to "
                f"move found only a weak feature, so the shape is unchanged (red crosses); try another feature, "
                f"sigma, reach or channels")
    if "section_now" in info:
        msg += f"; the section is now points {info['section_now'][0]}..{info['section_now'][1]}"
    bad = info["flagged"] / max(info["samples"], 1)
    if bad > 0.3:
        msg += (f". WARNING: {bad:.0%} of the samples are weak or at the limit: the feature is probably not there "
                f"(red crosses); check, and shape_undo if it went wrong")
    return msg


@tool
def shape_snap(task: str, shape: int, feature: str, reach: float, sigma: float = 2.0, stiffness: float = 1.0,
               start: int | None = None, stop: int | None = None, corners: list[int] | None = None,
               inside: str | None = None, channels: list[int] | None = None, spacing: float = 15.0,
               max_step: float = 3.0, show: bool = True) -> list:
    """Pull the curve onto an image feature within `reach` px along its normals, keeping it smooth. feature:
    edge (strongest intensity change; inside "dark" or "bright" keeps only changes of that sign, inside = inside
    of a closed shape / left of an open one), ridge (bright line), valley (dark line), tissue_edge (border between
    background and tissue; the background may be black or grey, dim specimens work), texture_edge (border between
    regions of different fine texture, at scale sigma).
    sigma: feature scale in px. stiffness: higher keeps the curve straighter (default 1). max_step: the most the
    shift may change between neighbouring samples 2 px apart (default 3; lower stops jumps across narrow gaps).
    start/stop: snap only the section between these point numbers; or corners [a, b]: the section between the
    a-th and b-th corner (corner numbers in drawing order from 0, wrapping on a closed shape; unlike point
    numbers they do not change when a snap adds points). The section ends and corner points stay fixed, the
    shift tapers in from them, and only the section gets new points (reported as its new number range; the other
    points keep their coordinates). spacing: new points every `spacing` px (default 15; 0 keeps every bend).
    Reports how far it moved, how many samples hit the reach limit or found only a weak feature (relative to the
    best the section offers); those places are marked with red crosses in the returned view. If more than 80% of
    the samples free to move are weak, the shape is left unchanged. Undo with shape_undo."""
    t = get_task(task)
    s = shapes.get(t.root, shape)
    sec = _section(s, start, stop, corners)
    im, origin = _snap_image(t, s, reach, sigma, channels)
    new, info = shapes.snap(s, im, origin, feature, reach, sigma, stiffness, sec, inside, spacing, max_step)
    msg = _snap_message(feature, reach, sigma, info)
    if info.get("unchanged"):
        return _shape_reply(t, s, msg, show, info["marks"])
    return _update(t, s, new, msg, show, marks=info["marks"])


@tool
def shape_snap_sections(task: str, shape: int, sections: list[dict], show: bool = True) -> list:
    """Snap several sections in one call, one after another: sections = [{"corners": [a, b], "feature": ...,
    "reach": ..., and optionally "sigma", "stiffness", "inside", "channels", "spacing", "max_step"}, ...] with the
    same meaning as in shape_snap ("start"/"stop" instead of "corners" also work, but point numbers shift after
    each snap; corner numbers do not). Corner numbers are resolved on the current points before each snap. A
    section whose feature is mostly weak is left as it was (reported). One shape_undo reverts the whole call."""
    t = get_task(task)
    s = shapes.get(t.root, shape)
    new, infos = shapes.snap_sections(s, sections, lambda cur, reach, sigma, ch: _snap_image(t, cur, reach, sigma, ch))
    lines, marks = [], []
    for sec, info in zip(sections, infos):
        lines.append(f"section {info['section']}: " +
                     _snap_message(sec["feature"], sec["reach"], sec.get("sigma", 2.0), info))
        marks += info["marks"]
    if all(info.get("unchanged") for info in infos):  # nothing moved: no undo step
        return _shape_reply(t, s, "\n".join(lines), show, marks)
    return _update(t, s, new, "\n".join(lines), show, marks=marks)


@tool
def shape_points(task: str, shape: int, start: int | None = None, stop: int | None = None) -> str:
    """The control points as text: number, row, col, and "corner" for corner points (start..stop inclusive)."""
    t = get_task(task)
    s = shapes.get(t.root, shape)
    P = s["points"]
    a, b = (0 if start is None else start), (len(P) - 1 if stop is None else stop)
    rows = [f"{i}: {P[i][0]:.0f}, {P[i][1]:.0f}{' corner' if len(P[i]) > 2 and P[i][2] else ''}"
            for i in range(max(0, a), min(len(P), b + 1))]
    return f"shape {shape} ({s['kind']}, {len(P)} points)\n" + "\n".join(rows)


@tool
def shape_distance(task: str, shape: int, other: int, group: int = 10, corners: list[int] | None = None) -> str:
    """Distance from each control point of `shape` to the nearest point of shape `other` (e.g. a limbus line to the
    tissue edge, to check that a band has constant width), summarised per group of `group` points: median, min,
    max in px. corners [a, b]: only the points from the a-th to the b-th corner of `shape` (wrapping on a closed
    shape)."""
    t = get_task(task)
    s, o = shapes.get(t.root, shape), shapes.get(t.root, other)
    P = shapes.xy(s["points"])
    ids = np.arange(len(P))
    where = ""
    if corners is not None:
        a, b = shapes.corner_section(s["points"], corners, s["kind"] == "closed")
        ids = np.arange(a, b + 1) if a < b else np.r_[a:len(P), 0:b + 1]
        where = f" (corners {corners[0]}..{corners[1]} = points {a}..{b})"
    Q = shapes.curve(o, 1.0)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(Q).query(P[ids])
    rows = [f"points {ids[i]}..{ids[min(i + group, len(ids)) - 1]}: median {np.median(d[i:i + group]):.0f}, "
            f"min {d[i:i + group].min():.0f}, max {d[i:i + group].max():.0f}" for i in range(0, len(ids), group)]
    return (f"distance shape {shape}{where} -> shape {other}: median {np.median(d):.0f} px, min {d.min():.0f}, "
            f"max {d.max():.0f}\n" + "\n".join(rows))


@tool
def shape_smooth(task: str, shape: int, sigma: float = 5.0, spacing: float = 20.0, show: bool = True) -> list:
    """Smooth the curve (Gaussian, sigma px along it) and resample its control points every `spacing` px; removes
    jitter and leaves few points to edit. Open shapes keep their end points."""
    t = get_task(task)
    s = shapes.get(t.root, shape)
    return _update(t, s, shapes.smooth_points(s, sigma, spacing), f"smoothed (sigma {sigma}, spacing {spacing})",
                   show)


@tool
def shape_push(task: str, shape: int, at: list[float], by: float, radius: float = 30.0, spacing: float = 0.0,
               show: bool = True) -> list:
    """Bend the curve locally: the part near `at` [row, col] moves `by` px along the normal (positive = outward
    for a closed shape, to the right of the drawing direction for an open one; negative the other way), fading
    out over `radius` px along the curve. Corners stay where they are (the push fades to 0 at them) and stay
    corners; smooth stays as it was."""
    t = get_task(task)
    s = shapes.get(t.root, shape)
    return _update(t, s, shapes.push_points(s, at, by, radius, spacing), f"pushed {by:+g} px at {at}", show)


@tool
def shape_offset(task: str, shape: int, by: float, as_new: bool = True, spacing: float = 0.0,
                 show: bool = True) -> list:
    """Shift the whole shape `by` px along its normals (closed: outward if positive, inward if negative, without
    loops). as_new keeps the original and returns a new shape (e.g. a line at constant distance from another).
    Corners stay marked (moved with the curve), and so does smooth."""
    t = get_task(task)
    s = shapes.get(t.root, shape)
    pts = shapes.offset_points(s, by, spacing)
    if as_new:
        n = shapes.put(t.root, {k: v for k, v in s.items() if k not in ("id", "history", "accepted")} |
                       {"points": pts, "note": f"offset {by:+g} px of shape {shape}"})
        return _shape_reply(t, n, f"offset {by:+g} px of shape {shape}", show)
    return _update(t, s, pts, f"offset {by:+g} px", show)


@tool
def shape_band(task: str, shape: int, corners: list[int], width: float, as_new: bool = True,
               sigma: float | None = None, spacing: float = 10.0, show: bool = True) -> list:
    """The stretch between two corners [a, b] (corner numbers in drawing order, wrapping on a closed shape) moved
    `width` px inward (closed shape; for an open one to the left of the drawing direction; negative width the
    other way) along smoothed normals, then smoothed (sigma px along the curve, default |width| / 2, at least 2):
    a line at constant distance that does not copy every wiggle, e.g. the limbus as "tissue edge minus band
    width".
    as_new: a new open shape (its ends and corners inside the stretch marked as corners); otherwise the stretch
    of this shape is replaced in place (its two corners move with it and stay corners)."""
    t = get_task(task)
    s = shapes.get(t.root, shape)
    start, stop = shapes.corner_section(s["points"], corners, s["kind"] == "closed")
    pts = shapes.band_points(s, start, stop, width, sigma, spacing)
    what = f"corners {corners[0]}..{corners[1]} of shape {shape} moved {width:g} px in"
    if as_new:
        n = shapes.put(t.root, {"axis": s.get("axis"), "index": s.get("index"), "kind": "open",
                                "smooth": s.get("smooth", True), "width": float(s.get("width", 3.0)),
                                "note": what, "points": pts} | ({"gamma": s["gamma"]} if "gamma" in s else {}))
        return _shape_reply(t, n, what, show)
    new = shapes.replace_section(s["points"], start, stop, pts, s["kind"] == "closed")
    return _update(t, s, new, what, show)


@tool
def shape_copy(task: str, shape: int, to_task: str, show: bool = True) -> list:
    """Copy a shape (points, corners, kind, smooth, width, plane) into another task whose plane has the same size,
    e.g. to check an outline drawn on one channel against another channel of the same specimen."""
    t, u = get_task(task), get_task(to_task)
    s = shapes.get(t.root, shape)
    axis, index = s.get("axis"), s.get("index")
    if len(u.shape) == 2:
        axis, index = None, None  # a 2D target has one plane
    size_from = locate_plane(t, s.get("axis"), s.get("index"), None)[2]
    size_to = locate_plane(u, axis, index, None)[2]
    if size_from != size_to:
        raise ValueError(f"plane sizes differ: {task} {size_from[2:]} vs {to_task} {size_to[2:]}")
    n = shapes.put(u.root, {"axis": axis, "index": index, "kind": s["kind"], "smooth": s.get("smooth", True),
                            "width": float(s.get("width", 3.0)), "note": f"copy of {task} shape {shape}",
                            "points": [list(p) for p in s["points"]]})
    return [f"copied as shape {n['id']} of {to_task}"] + _shape_reply(u, n, f"copy of {task} shape {shape}", show)


@tool
def shape_refine(task: str, shape: int, margin: float = 0.3, n_candidates: int = 2) -> list:
    """Ask SAM 2 for the object the closed shape outlines: its box and points inside and just outside it as
    prompts, on a crop `margin` times larger than the shape. Returns candidates; accept one, or turn it back into a
    shape with shape_from_candidate."""
    t = get_task(task)
    s = shapes.get(t.root, shape)
    if s["kind"] != "closed":
        raise ValueError("shape_refine needs a closed shape")
    r0, c0, r1, c1 = shapes.bbox(s)
    m = int(margin * max(r1 - r0, c1 - c0))
    axis, index = s.get("axis"), s.get("index")
    axes, pbox, (R0, C0, R1, C1) = locate_plane(t, axis, index, [r0 - m, c0 - m, r1 + m, c1 + m])
    raw = render.stretch(t.image(pbox))
    M = shapes.raster(s, (R0, C0, R1, C1))
    dist_in = ndimage.distance_transform_edt(M)
    dist_out = ndimage.distance_transform_edt(~M)
    rng = np.random.default_rng(0)
    pin = np.argwhere(dist_in > 0.5 * dist_in.max())
    ring = np.argwhere((dist_out > 6) & (dist_out < 6 + 0.05 * max(r1 - r0, c1 - c0)))
    pts, labs = [], []
    for arr, lab, n in ((pin, 1, 4), (ring, 0, 6)):
        for p in arr[rng.choice(len(arr), min(n, len(arr)), replace=False)] if len(arr) else []:
            pts.append([int(p[1]), int(p[0])])
            labs.append(lab)
    bx = [c0 - C0, r0 - R0, c1 - C0, r1 - R0]
    res = models.sam2_image(raw, pts or None, labs or None, bx)
    out = []
    for mk, sc in res[:n_candidates]:
        cid = new_candidate(t, "plane", pbox, mk, sc, f"shape_refine {shape}")
        iou = (mk & M).sum() / max((mk | M).sum(), 1)
        out += [f"candidate {cid}: predicted IoU {sc:.2f}, overlap with the shape {iou:.2f}",
                candidate_view(t, axis, index, [R0, C0, R1, C1], mk, cid, f"IoU {sc:.2f}")]
    return out


@tool
def shape_accept(task: str, shape: int, class_name: str, mode: str = "paint") -> str:
    """Write the shape into the semantic labels as class_name: a closed shape filled, an open one as a band of its
    width. mode: paint (overwrite), fill (only unlabelled voxels) or erase. Undo with `undo`."""
    t = get_task(task)
    s = shapes.get(t.root, shape)
    axis, index = s.get("axis"), s.get("index")
    axes, pb, reg = locate_plane(t, axis, index, list(shapes.bbox(s, 2)))
    mask = shapes.raster(s, reg)
    rec = t.apply("semantic", pb, mask, t.class_value(class_name), mode, f"shape {shape}", source={"shape": shape})
    s["accepted"] = {"class": class_name, "mode": mode, "edit": rec["edit"]}
    shapes.put(t.root, s, keep_history=False)
    return f"edit {rec['edit']}: {rec['changed_voxels']} voxels {mode} as {class_name} from shape {shape}"


@tool
def shape_undo(task: str, shape: int, show: bool = True) -> list:
    """Return the shape to its previous points (repeatable, up to 30 steps)."""
    t = get_task(task)
    s = shapes.get(t.root, shape)
    if not s.get("history"):
        raise ValueError(f"shape {shape} has no earlier version")
    s["points"] = s["history"].pop()
    shapes.put(t.root, s, keep_history=False)
    return _shape_reply(t, s, "previous version restored", show)


@tool
def shape_list(task: str) -> str:
    """All shapes of a task: id, plane, kind, number of points, bounding box, note, whether accepted."""
    t = get_task(task)
    rows = []
    for s in shapes.load_all(t.root).values():
        where = f"{s.get('axis')}={s.get('index')}" if s.get("axis") else "2D"
        rows.append(f"{s['id']}: {where} {s['kind']}{' smooth' if s.get('smooth') else ''}, {len(s['points'])} points, "
                    f"box {list(shapes.bbox(s))}, {s.get('note', '')}"
                    f"{', accepted as ' + s['accepted']['class'] if s.get('accepted') else ''}")
    return "\n".join(rows) or "no shapes"


@tool
def shape_delete(task: str, ids: list[int]) -> str:
    """Forget shapes (labels already written by shape_accept stay; use undo for those)."""
    t = get_task(task)
    for i in ids:
        shapes.delete(t.root, i)
    return f"deleted shapes {ids}"


@tool
def shape_save(task: str, shape: int, path: str, step: float = 2.0) -> str:
    """Write the shape as JSON to `path`: {"kind", "axis", "index", "points": control points, "curve": the drawn
    curve sampled every `step` px, "provenance": dataset, toolset, tool and task}, [row, col] in absolute voxels.
    Converting to a dataset's own format (e.g. LabelMe, which uses [x, y]) is the caller's job."""
    t = get_task(task)
    s = shapes.get(t.root, shape)
    out = {"kind": s["kind"], "axis": s.get("axis"), "index": s.get("index"), "smooth": s.get("smooth"),
           "points": s["points"], "curve": np.round(shapes.curve(s, step), 2).tolist(),
           "provenance": {**t.provenance(), "task": t.spec.name, "shape": shape}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out))
    return f"shape {shape} written to {path} ({len(out['curve'])} curve points)"
