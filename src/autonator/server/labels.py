"""Writing labels: accepting candidates, drawing polygons and lines, erasing, undo, importing and exporting."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image as PILImage, ImageDraw
from scipy import ndimage

from autonator.server.core import CANDIDATES, get_task, locate_plane, tool


@tool
def accept(task: str, candidate: int, class_name: str, mode: str = "paint", instance: bool = False) -> str:
    """Write a candidate into the labels as class_name. mode: paint (overwrite), fill (only unlabelled
    voxels), erase (remove class_name where the candidate is). instance=True also writes it as a new object
    in the instance layer (a candidate holding several instances, e.g. from `cellpose`, becomes one object per
    instance)."""
    t = get_task(task)
    c = CANDIDATES[candidate]
    if c["task"] != task:
        raise ValueError(f"candidate {candidate} belongs to task {c['task']}")
    v = t.class_value(class_name)
    source = {"candidate": candidate, "made_by": c.get("tool")}  # the tool that made the mask, not just accept
    rec = t.apply("semantic", c["box"], c["mask"], v, mode, f"candidate {candidate}: {c['note']}", source=source)
    msg = f"edit {rec['edit']}: {rec['changed_voxels']} voxels {mode} as {class_name}"
    if instance and mode != "erase":
        objs = t.objects()
        k = max(objs, default=0) + 1
        if c.get("labels") is None:
            r2 = t.apply("instances", c["box"], c["mask"], k, "fill", f"instance {k} from candidate {candidate}",
                         source=source)
            objs[k] = class_name
            msg += f"; instance {k} (edit {r2['edit']})"
        else:
            ids, values = _renumber(c["labels"], k)
            r2 = t.apply("instances", c["box"], values > 0, 0, "fill",
                         f"instances {k}..{k + len(ids) - 1} from candidate {candidate}", values=values,
                         source=source)
            objs.update({k + i: class_name for i in range(len(ids))})
            msg += f"; instances {k}..{k + len(ids) - 1} (edit {r2['edit']})"
        t.write_objects(objs)
    return msg


def _renumber(labels: np.ndarray, first: int) -> tuple[list[int], np.ndarray]:
    """Instance labels renumbered first, first + 1, ... (0 stays background)."""
    ids = [int(v) for v in np.unique(labels) if v]
    values = np.zeros(labels.shape, np.uint32)
    for i, v in enumerate(ids):
        values[labels == v] = first + i
    return ids, values


@tool
def paint_polygon(task: str, points: list[list[float]], class_name: str, axis: str | None = None,
                  index: int | None = None, mode: str = "paint") -> str:
    """Draw a region by hand: a polygon [[row, col], ...] in absolute voxels on one plane, filled and written as
    class_name (mode paint, fill or erase). For when no segmentation tool gives the right boundary."""
    t = get_task(task)
    axes, pb, _ = locate_plane(t, axis, index, None)
    H, W = (t.shape[t.spatial.index(a)] for a in axes)
    im = PILImage.new("L", (W, H), 0)
    ImageDraw.Draw(im).polygon([(float(c), float(r)) for r, c in points], fill=1)
    rec = t.apply("semantic", pb, np.array(im) > 0, t.class_value(class_name), mode, f"polygon {len(points)} points")
    return f"edit {rec['edit']}: {rec['changed_voxels']} voxels {mode} as {class_name}"


@tool
def paint_polyline(task: str, points: list[list[float]], width: float, class_name: str, axis: str | None = None,
                   index: int | None = None, mode: str = "paint", snap: list[int] | None = None) -> str:
    """Draw a band along a line by hand: points [[row, col], ...] in absolute voxels on one plane, band of `width`
    voxels, written as class_name (mode paint or erase). For thin structures (membranes, vessels) and for closing
    gaps along them. snap: image channels (e.g. [1, 2]) whose bright ridge the line should follow; then a few
    rough points along the structure suffice (each segment follows the brightest path between its two points)."""
    t = get_task(task)
    axes, pb, _ = locate_plane(t, axis, index, None)
    H, W = (t.shape[t.spatial.index(a)] for a in axes)
    im = PILImage.new("L", (W, H), 0)
    if snap is not None and len(points) >= 2:
        points = _snap_path(t, axis, index, points, snap)
    pts = [(float(c), float(r)) for r, c in points]
    d = ImageDraw.Draw(im)
    d.line(pts, fill=1, width=max(1, int(round(width))), joint="curve")
    r = width / 2
    for x, y in pts:
        d.ellipse([x - r, y - r, x + r, y + r], fill=1)
    rec = t.apply("semantic", pb, np.array(im) > 0, t.class_value(class_name), mode, f"polyline {len(points)} points w{width}")
    return f"edit {rec['edit']}: {rec['changed_voxels']} voxels {mode} as {class_name}"


def _snap_path(t, axis, index, points, channels, margin=40):
    """Minimal-cost path through the bright ridge of the given channels, segment by segment."""
    from skimage.filters import sato
    from skimage.graph import route_through_array
    P = np.array(points, float)
    r0, c0 = np.maximum(P.min(0).astype(int) - margin, 0)
    r1, c1 = P.max(0).astype(int) + margin
    _, box, (r0, c0, r1, c1) = locate_plane(t, axis, index, [r0, c0, r1, c1])
    im = t.image(box).astype(np.float32)
    im = im[..., channels] if im.ndim == 3 else im[..., None]
    lo, hi = np.percentile(im, [1, 99.7], axis=(0, 1))
    im = np.clip((im - lo) / np.maximum(hi - lo, 1e-6), 0, 1).max(-1)
    ridge = sato(im, sigmas=[1.5, 3], black_ridges=False)
    ridge = ridge / max(float(ridge.max()), 1e-6)
    cost = 1.0 / (0.02 + 0.5 * ridge + 0.5 * im)
    out = []
    for (ra, ca), (rb, cb) in zip(P[:-1], P[1:]):
        a = (int(np.clip(ra - r0, 0, r1 - r0 - 1)), int(np.clip(ca - c0, 0, c1 - c0 - 1)))
        b = (int(np.clip(rb - r0, 0, r1 - r0 - 1)), int(np.clip(cb - c0, 0, c1 - c0 - 1)))
        path, _ = route_through_array(cost, a, b, fully_connected=True, geometric=True)
        out.extend([[r + r0, c + c0] for r, c in path[::2]])
    return out


@tool
def erase(task: str, region: list[int], axis: str | None = None, index: int | None = None, stop: int | None = None,
          class_name: str | None = None) -> str:
    """Erase labels in a region on planes index..stop-1 (one plane if stop is None); only class_name if given."""
    t = get_task(task)
    stop = (index + 1) if (stop is None and index is not None) else stop
    axes, pb, (r0, c0, r1, c1) = locate_plane(t, axis, index, region)
    if len(t.shape) == 3:
        ai = t.spatial.index(axis)
        b = [slice(r0, r1), slice(c0, c1)]
        b.insert(ai, slice(index, stop))
        box = tuple(b)
    else:
        box = pb
    shape = tuple(s.stop - s.start for s in box)
    rec = t.apply("semantic", box, np.ones(shape, bool), t.class_value(class_name) if class_name else 0, "erase",
                  f"erase {class_name or 'all'}")
    return f"edit {rec['edit']}: erased {rec['changed_voxels']} voxels"


@tool
def undo(task: str, edit: int) -> str:
    """Revert one edit (by number, as returned by accept or erase)."""
    rec = get_task(task).undo(edit)
    return f"edit {edit} undone ({rec['changed_voxels']} voxels)"


@tool
def import_labels(task: str, path: str, class_map: dict[str, str] | None = None, offset: list[int] | None = None,
                  key: str | None = None, mode: str = "paint", layer: str = "semantic", scale: int = 1,
                  instance_class: str | None = None) -> str:
    """Import a label array the agent prepared (npy/npz/tif/zarr). semantic layer: class_map maps values in the
    file (as strings) to class names. instances layer: every nonzero value is an object id (kept), all of class
    instance_class; their bounding boxes are stored for apply_model. offset: where the (upscaled) array's origin
    lies in the task, in voxels (may be negative: parts outside are cut). scale: integer upscaling factor
    (nearest neighbour), for labels at a coarser resolution. Processed in slabs, so large volumes are fine."""
    from autonator.store import open_array
    t = get_task(task)
    a = open_array(path, key)
    off = np.array(offset or [0] * len(a.shape))
    big = np.array(a.shape) * scale
    lo, hi = np.maximum(off, 0), np.minimum(off + big, t.shape)
    if np.any(hi <= lo):
        raise ValueError("the array does not overlap the task")
    vals = {int(k): t.class_value(v) for k, v in (class_map or {}).items()}
    if layer == "instances" and not instance_class:
        raise ValueError("instance_class is required for the instances layer")
    if layer == "instances":
        t.class_value(instance_class)
    changed, slab, bboxes = 0, 128, {}
    for z0 in range(lo[0], hi[0], slab):
        z1 = min(z0 + slab, hi[0])
        box = (slice(z0, z1),) + tuple(slice(int(start), int(stop)) for start, stop in zip(lo[1:], hi[1:]))
        src = tuple(slice((b.start - o) // scale, (b.stop - 1 - o) // scale + 1) for b, o in zip(box, off))
        part = np.asarray(a[src])
        if scale > 1:  # nearest-neighbour upscaling of just this slab
            idx = [(np.arange(b.start, b.stop) - o) // scale - s_.start for b, o, s_ in zip(box, off, src)]
            part = part[np.ix_(*idx)]
        if layer == "instances":
            m = part > 0
            if m.any():
                rec = t.apply("instances", box, m, 0, "paint", f"import {Path(path).name}", values=part,
                              source={"file": str(path)})
                changed += rec["changed_voxels"]
                for v in np.unique(part[m]):
                    w = np.argwhere(part == v)
                    starts = [bb.start for bb in box]
                    b0 = (w.min(0) + starts).tolist()
                    b1 = (w.max(0) + 1 + starts).tolist()
                    o = bboxes.get(int(v))
                    bboxes[int(v)] = [b0, b1] if o is None else [np.minimum(o[0], b0).tolist(), np.maximum(o[1], b1).tolist()]
        else:
            for val, cv in vals.items():
                m = part == val
                if m.any():
                    changed += t.apply("semantic", box, m, cv, mode, f"import {Path(path).name} {val}",
                                       source={"file": str(path), "value": val})["changed_voxels"]
    if layer == "instances":
        objs = t.objects()
        objs.update({k: instance_class for k in bboxes})
        t.write_objects(objs)
        bb = t.bboxes()
        bb.update(bboxes)
        t.write_bboxes(bb)
        return f"{len(bboxes)} objects of class {instance_class}, {changed} voxels"
    return f"{changed} voxels changed"


@tool
def export_labels(task: str, path: str, region: list[list[int]] | None = None, layer: str = "semantic",
                  fmt: str = "npy") -> str:
    """Write labels (whole task, or a box [[start, stop] per spatial axis]) to path in npy, tif or zarr. The
    agent converts these to the user's format itself. Writes the provenance (dataset, toolset, tool, task, layer,
    newest edit, box) next to it as <path>.provenance.json, and also into the attributes of a zarr export."""
    t = get_task(task)
    arr = t.semantic if layer == "semantic" else t.instances
    box = tuple(slice(a, b) for a, b in region) if region else tuple(slice(0, n) for n in t.shape)
    a = np.asarray(arr[box])
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "npy":
        np.save(p, a)
    elif fmt == "tif":
        import tifffile
        tifffile.imwrite(p, a, compression="zlib")
    elif fmt == "zarr":
        import zarr
        z = zarr.open_array(str(p), mode="w", shape=a.shape, dtype=a.dtype, chunks=arr.chunks)
        z[:] = a
    else:
        raise ValueError("fmt: npy, tif, zarr")
    prov = {**t.export_provenance(layer), "box": [[s.start, s.stop] for s in box]}
    if fmt == "zarr":
        z.attrs["provenance"] = prov
    side = write_provenance(p, prov)
    vals, cnt = np.unique(a, return_counts=True)
    return (f"wrote {p} shape {a.shape} {a.dtype}; values {dict(zip(vals.tolist(), cnt.tolist()))}; "
            f"provenance {side.name} (dataset {prov['dataset']}, toolset {prov['toolset']})")


def write_provenance(path: Path, prov: dict) -> Path:
    """The sidecar <path>.provenance.json, for formats that cannot carry it themselves."""
    side = Path(f"{path}.provenance.json")
    side.write_text(json.dumps(prov, indent=1))
    return side


@tool
def export_objects(task: str, folder: str, class_map: dict[str, int], objects: list[int] | None = None,
                   margin: int = 8, origin: list[int] | None = None, background_outside_object: bool = True) -> str:
    """One npz per object (key "labels": the semantic labels in the object's box, values remapped with class_map
    {class name: value}, other classes 0; key "start": the box start in task voxels plus `origin`, e.g. the
    task's position in a larger volume). With background_outside_object, labels farther than margin from the
    object are cleared (so neighbouring objects do not leak in). Each npz also holds key "provenance": a JSON
    string with dataset, toolset, tool, task and newest edit. The agent renames or converts these files into
    the user's format. Runs synchronously; fine for hundreds of objects of moderate size."""
    t = get_task(task)
    bb = t.bboxes()
    ids = objects or sorted(bb)
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    org = np.array(origin or [0] * len(t.shape))
    remap = {t.class_value(k): int(v) for k, v in class_map.items()}
    prov = np.array(json.dumps(t.export_provenance("semantic")))
    for oid in ids:
        b0, b1 = bb[oid]
        box = tuple(slice(max(0, a - margin), min(n, b + margin)) for a, b, n in zip(b0, b1, t.shape))
        sem = np.asarray(t.semantic[box])
        lab = np.zeros(sem.shape, np.uint8)
        for src, dst in remap.items():
            lab[sem == src] = dst
        if background_outside_object:
            om = np.asarray(t.instances[box]) == oid
            near = ndimage.binary_dilation(om, iterations=margin)
            lab[~near] = 0
        np.savez_compressed(out / f"object{oid}.npz", labels=lab,
                            start=np.array([s.start for s in box]) + org, provenance=prov)
    return f"wrote {len(ids)} files to {out}"
