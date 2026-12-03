"""3D volumes: three slices, orthogonal sections (XZ, YZ) at the true aspect, and a surface render with a
cutaway. The surface is drawn with PIL (marching cubes, shaded triangles back to front), so no plotting library
is needed."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from autonator.preview import draw
from autonator.preview.sources import Item

MAX_MESH_SIDE = 160    # the surface is computed on a volume subsampled to at most this many voxels per side
MAX_MESH_OBJECTS = 40  # more instance ids than this are drawn as one foreground surface


def render_item(item: Item, out: Path, seed: int, target: int = 600) -> list[str]:
    d = out / item.name
    d.mkdir(parents=True, exist_ok=True)
    Z, Y, X = (int(n) for n in item.labels.shape)
    zs = (Z // 4, Z // 2, (3 * Z) // 4)
    sample = np.stack([np.asarray(item.image[z]) for z in zs])
    limits = draw.contrast_limits(sample, item.channels_last)
    colours = draw.label_colours(np.stack([np.asarray(item.labels[z]) for z in zs]), item.classes, seed)
    legend = draw.legend_entries(colours, item.classes)
    files = []

    columns = []
    for z in zs:
        raw, lab = _plane(item, (z, slice(None), slice(None)), limits, draw.fit(Y, X, target))
        columns.append(draw.column([draw.caption(Image.fromarray(raw), f"z {z} of {Z}: image"),
                                    draw.caption(Image.fromarray(draw.overlay(raw, lab, colours)), "annotation")]))
    draw.with_legend(draw.row(columns), f"{item.name}: three slices", legend).save(d / "slices.png")
    files.append(f"{item.name}/slices.png")

    pz, py, px = _pixel_size(item)
    rows = []
    for name, box, width, across in (("x-z section at y", (slice(None), Y // 2, slice(None)), X, px),
                                     ("y-z section at x", (slice(None), slice(None), X // 2), Y, py)):
        aspect = pz / across
        scale = draw.fit(1, width, int(target * 1.5))
        stretch = max(1.0, 120 / max(Z * aspect * scale, 1e-6))  # thin stacks are stretched to stay readable
        raw, lab = _plane(item, box, limits, scale, aspect * stretch)
        where = Y // 2 if "at y" in name else X // 2
        note = f" (z stretched x{stretch:.1f})" if stretch > 1 else ""
        rows.append(draw.row([draw.caption(Image.fromarray(raw), f"{name} {where}{note}"),
                              draw.caption(Image.fromarray(draw.overlay(raw, lab, colours)), "annotation")]))
    draw.with_legend(draw.column(rows), f"{item.name}: orthogonal sections", legend).save(d / "sections.png")
    files.append(f"{item.name}/sections.png")

    surface = surface_views(item, colours)
    if surface is not None:
        draw.with_legend(surface, f"{item.name}: surface, whole and cut open at mid y", legend).save(d / "surface.png")
        files.append(f"{item.name}/surface.png")
    return files


def _pixel_size(item: Item) -> tuple[float, float, float]:
    return tuple(item.pixel_size) if len(item.pixel_size) == 3 else (1.0, 1.0, 1.0)


def _plane(item: Item, box: tuple, limits, scale: float, height_scale: float = 1.0):
    rgb = draw.to_rgb(np.asarray(item.image[box]), limits)
    return draw.resized(rgb, np.asarray(item.labels[box]), scale, height_scale)


def surface_views(item: Item, colours: dict[int, tuple], size: int = 520) -> Image.Image | None:
    """Whole surface (oblique) and the far half of the volume seen from a cut at mid y."""
    step = max(1, int(np.ceil(max(item.labels.shape) / MAX_MESH_SIDE)))
    labels = np.asarray(item.labels[::step, ::step, ::step])
    spacing = tuple(p * step for p in _pixel_size(item))
    ids = [int(v) for v in np.unique(labels) if v]
    if not ids:
        return None
    if item.classes is None and len(ids) > MAX_MESH_OBJECTS:
        groups = [(labels > 0, (200, 200, 200))]
    else:
        groups = [(labels == v, draw.colour_of(colours, v)) for v in ids]
    cut = labels.shape[1] // 2
    whole = [m for m in (mesh(mask, spacing, colour) for mask, colour in groups) if m is not None]
    halves = []
    for mask, colour in groups:
        far = mask.copy()
        far[:, :cut] = False
        halves.append(mesh(far, spacing, colour))
    halves = [m for m in halves if m is not None]
    panels = [draw.caption(render_meshes(whole, elevation=25, azimuth=35, size=size), "whole")]
    if halves:
        panels.append(draw.caption(render_meshes(halves, elevation=15, azimuth=0, size=size), "cut open at mid y"))
    return draw.row(panels)


def mesh(mask: np.ndarray, spacing: tuple, colour: tuple):
    """(vertices as x, y, z; faces; colour) of a binary volume's surface, or None if there is too little. The
    mask is smoothed slightly first, so the surface shows the shape rather than voxel steps; thin structures,
    whose smoothed peak stays below 0.5, get a lower level so they do not vanish."""
    from skimage.measure import marching_cubes
    if mask.sum() < 4:
        return None
    smooth = ndimage.gaussian_filter(np.pad(mask, 1).astype(np.float32), 0.7)
    level = 0.5 if smooth.max() > 0.6 else 0.5 * float(smooth.max())
    verts, faces, _, _ = marching_cubes(smooth, level, spacing=spacing)
    verts = verts - np.asarray(spacing)  # undo the padding
    return verts[:, ::-1], faces, colour


def rotation(elevation: float, azimuth: float) -> np.ndarray:
    a, e = np.radians(azimuth), np.radians(elevation)
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    tilt = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return tilt @ turn


def render_meshes(meshes: list, elevation: float, azimuth: float, size: int) -> Image.Image:
    """Shaded triangles drawn back to front. The camera looks along +y after rotation; z is up."""
    im = Image.new("RGB", (size, size), (20, 20, 20))
    if not meshes:
        return im
    R = rotation(elevation, azimuth)
    centre = np.concatenate([v for v, _, _ in meshes]).mean(0)
    tris, cols = [], []
    for verts, faces, colour in meshes:
        tris.append(((verts - centre) @ R.T)[faces])
        cols.append(np.repeat([colour], len(faces), 0))
    tri, col = np.concatenate(tris), np.concatenate(cols).astype(np.float32)
    extent = np.abs(tri[..., [0, 2]]).max()
    scale = 0.45 * size / max(extent, 1e-6)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-9
    light = np.array([0.3, -1.0, 0.5]) / np.linalg.norm([0.3, -1.0, 0.5])
    shade = 0.25 + 0.75 * np.abs(normal @ light)
    depth = tri[:, :, 1].mean(1)
    d = ImageDraw.Draw(im)
    for k in np.argsort(-depth):
        xy = [(size / 2 + p[0] * scale, size / 2 - p[2] * scale) for p in tri[k]]
        d.polygon(xy, fill=tuple(int(c) for c in col[k] * shade[k]))
    return im
