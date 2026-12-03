"""Tasks and looking: create and describe tasks, render planes, orthogonal views, strips and measurements."""
from __future__ import annotations

import json

import numpy as np
from PIL import Image as PILImage
from scipy import ndimage

from autonator.server.core import as_image, get_task, locate_plane, store, tool, view_image
from autonator.store import TaskSpec


# ---------------------------------------------------------------- tasks
@tool
def list_tasks() -> str:
    """List annotation tasks with their image shapes and classes."""
    out = []
    for n in store().names():
        t = get_task(n)
        out.append(f"{n}: shape {dict(zip(t.spatial, t.shape))}, pixel size {t.spec.pixel_size} {t.spec.unit}, "
                   f"classes {t.spec.classes}" + (f", dataset {t.spec.dataset}" if t.spec.dataset else ""))
    return "\n".join(out) or "no tasks"


@tool
def create_task(name: str, image: str, axes: str, pixel_size: list[float], unit: str = "nm", key: str | None = None,
                classes: dict[str, int] | None = None, critic_views: list[str] | None = None, notes: str = "",
                dataset: str | None = None) -> str:
    """Create a task for one image (2D or 3D). image: path on the server of a zarr array/group, tif/tiff,
    png/jpg or npy/npz file (key selects an array in a zarr group or npz). axes: letters of the stored array
    from z, y, x, c (channels), e.g. "zyx", "yx", "yxc". pixel_size: per spatial axis in axes order.
    classes: {name: value}, values 1..65535 (0 is background). critic_views: planes critics see ("xy",
    optionally "xz", "yz"). dataset: the dataset (made with dataset_create) the task belongs to; its edits and
    exports are then stamped with the dataset's toolset version. Labels start empty."""
    t = store().create(TaskSpec(name=name, image=image, axes=axes, pixel_size=pixel_size, unit=unit, key=key,
                              classes=classes or {}, critic_views=critic_views or ["xy"], notes=notes,
                              dataset=dataset))
    where = f", dataset {dataset}" if dataset else ""
    return f"task {name}: spatial axes {t.spatial}, shape {t.shape}, channels {t.channels}{where}"


@tool
def task_info(task: str) -> str:
    """Shape, pixel size, classes, notes, dataset, edit count and settings of a task."""
    t = get_task(task)
    eds = t.edits()
    return json.dumps({"spatial_axes": t.spatial, "shape": t.shape, "channels": t.channels,
                       "pixel_size": t.spec.pixel_size, "unit": t.spec.unit, "classes": t.spec.classes,
                       "critic_views": t.spec.critic_views, "notes": t.spec.notes, "dataset": t.spec.dataset,
                       "edits": len(eds), "undone": sum(1 for e in eds if e.get("undone")),
                       "instances": len(t.objects())}, indent=1)


@tool
def set_classes(task: str, classes: dict[str, int], notes: str | None = None) -> str:
    """Replace the class table {name: value} (existing labels keep their values) and optionally the notes."""
    t = get_task(task)
    t.spec.classes = {k: int(v) for k, v in classes.items()}
    if notes is not None:
        t.spec.notes = notes
    t.save_spec()
    return f"classes {t.spec.classes}"


# ---------------------------------------------------------------- looking
@tool
def view(task: str, axis: str | None = None, index: int | None = None, region: list[int] | None = None,
         layers: str = "semantic", style: str = "fill", raw_too: bool = True, grid: int = 0,
         channel: int | None = None, gamma: float = 1.0) -> list:
    """Render one plane: left the raw image (contrast-stretched), right with labels. axis/index pick the plane
    of a 3D task (e.g. axis "z", index 100 shows a y-x plane). region [row0, col0, row1, col1] crops it
    (absolute voxels; default whole plane). layers: semantic, instances, both, none. style: fill or outline.
    Ticks show absolute voxel coordinates. grid: labelled grid lines every N voxels. channel: show only this
    channel of a multi-channel image (default: up to 3 channels as RGB). gamma below 1 (e.g. 0.4) brightens dim
    tissue next to bright structures, to see faint edges."""
    t = get_task(task)
    return [f"plane {axis}={index}, region {region}", as_image(view_image(t, axis, index, region, layers, style, raw_too, grid=grid,
                                                                      channel=channel, gamma=gamma))]


@tool
def orthoviews(task: str, center: list[int], size: int = 256, layers: str = "semantic") -> list:
    """Three planes through one point of a 3D task (center in voxels, spatial axis order), each size x size."""
    t = get_task(task)
    if len(t.shape) != 3:
        raise ValueError("orthoviews needs a 3D task")
    out = []
    for i, a in enumerate(t.spatial):
        rest = [j for j in range(3) if j != i]
        h = size // 2
        reg = [center[rest[0]] - h, center[rest[1]] - h, center[rest[0]] + h, center[rest[1]] + h]
        out.append(as_image(view_image(t, a, int(center[i]), reg, layers, "fill")))
    return [f"orthogonal planes through {center}"] + out


@tool
def stack_strip(task: str, axis: str, indices: list[int], region: list[int], layers: str = "semantic") -> list:
    """Several planes of the same region side by side (overlay only), to check a structure across a stack."""
    t = get_task(task)
    if len(indices) > 12:
        raise ValueError("at most 12 planes")
    tiles = [view_image(t, axis, i, region, layers, "fill", raw_too=False) for i in indices]
    w = sum(x.width for x in tiles)
    strip = PILImage.new("RGB", (w, max(x.height for x in tiles)), "white")
    x = 0
    for tl in tiles:
        strip.paste(tl, (x, 0))
        x += tl.width
    if strip.width > 4000:
        strip = strip.resize((4000, int(strip.height * 4000 / strip.width)))
    return [f"{axis} = {indices}", as_image(strip)]


@tool
def measure(task: str, axis: str | None = None, index: int | None = None, region: list[int] | None = None) -> str:
    """Per class and per instance in a plane region: voxel count, area in unit^2, connected components; and
    intensity statistics of the raw image there."""
    t = get_task(task)
    axes, box, _ = locate_plane(t, axis, index, region)
    raw = t.image(box).astype(np.float32)
    sem = np.asarray(t.semantic[box])
    px = t.pixel_size(axes[0]) * t.pixel_size(axes[1])
    lines = [f"raw: mean {raw.mean():.1f}, std {raw.std():.1f}, p1 {np.percentile(raw, 1):.0f}, p99 {np.percentile(raw, 99):.0f}"]
    for n, v in t.spec.classes.items():
        m = sem == v
        if m.any():
            _, nc = ndimage.label(m)
            lines.append(f"{n}: {int(m.sum())} px, {m.sum() * px:.0f} {t.spec.unit}^2, {nc} components, "
                         f"raw mean {raw[m].mean():.1f}")
    return "\n".join(lines)
