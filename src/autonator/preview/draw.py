"""Drawing helpers shared by the preview families: contrast, colours, outlines, legends, panels."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from autonator import render

GAP = 10


def contrast_limits(image: np.ndarray, channels_last: bool, max_samples: int = 2_000_000) -> np.ndarray:
    """Per-channel 0.5 and 99.5 percentiles, from a subsample, so every frame or slice of a stack shares one scale."""
    a = np.asarray(image)
    flat = a.reshape(-1, a.shape[-1]) if channels_last else a.reshape(-1, 1)
    step = max(1, len(flat) // max_samples)
    return np.percentile(flat[::step].astype(np.float32), [0.5, 99.5], axis=0)  # 2 x C


def to_rgb(plane: np.ndarray, limits: np.ndarray | None = None) -> np.ndarray:
    """A 2D plane (H x W, or H x W x C with channels last) as uint8 RGB: one channel grey, two channels red and
    green, three or more the first three."""
    a = plane.astype(np.float32)
    if a.ndim == 2:
        a = a[..., None]
    if limits is None:
        limits = np.percentile(a.reshape(-1, a.shape[-1]), [0.5, 99.5], axis=0)
    lo, hi = limits
    a = np.clip((a - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
    if a.shape[-1] == 1:
        a = np.repeat(a, 3, -1)
    elif a.shape[-1] == 2:
        a = np.concatenate([a, np.zeros_like(a[..., :1])], -1)
    return (a[..., :3] * 255).astype(np.uint8)


def label_colours(labels_seen: np.ndarray, classes: dict[str, int] | None, seed: int) -> dict[int, tuple]:
    """Colour per label value: class colours as the server's views use them, or a seeded random colour per
    object id when the labels are instances."""
    if classes:
        return render.class_colors(classes)
    ids = [int(v) for v in np.unique(labels_seen) if v]
    rng = np.random.default_rng(seed)
    return {v: tuple(int(c) for c in rng.integers(60, 256, 3)) for v in ids}


def colour_of(colours: dict[int, tuple], value: int) -> tuple:
    if value in colours:
        return colours[value]
    rng = np.random.default_rng(value)  # values first seen in a later frame or tile still get a stable colour
    colours[value] = tuple(int(c) for c in rng.integers(60, 256, 3))
    return colours[value]


def fit(height: int, width: int, target: int) -> float:
    """Display scale so the longer side is `target` px."""
    return target / max(height, width, 1)


def resized(rgb: np.ndarray, labels: np.ndarray | None, scale: float, height_scale: float = 1.0):
    """Image (bilinear) and labels (nearest) at display size; height_scale stretches rows (anisotropic sections)."""
    h, w = rgb.shape[:2]
    size = (max(1, round(w * scale)), max(1, round(h * scale * height_scale)))
    im = np.asarray(Image.fromarray(rgb).resize(size, Image.BILINEAR))
    lab = None if labels is None else np.asarray(Image.fromarray(labels.astype(np.int32)).resize(size, Image.NEAREST))
    return im, lab


def boundaries(labels: np.ndarray) -> np.ndarray:
    """Pixels of a label that touch another value (background or another label): outlines of classes and of
    touching instances alike."""
    lab = labels
    edge = np.zeros(lab.shape, bool)
    edge[1:] |= lab[1:] != lab[:-1]
    edge[:-1] |= lab[:-1] != lab[1:]
    edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    edge[:, :-1] |= lab[:, :-1] != lab[:, 1:]
    return edge & (lab > 0)


def overlay(rgb: np.ndarray, labels: np.ndarray, colours: dict[int, tuple], style: str = "outline",
            width: int = 2) -> np.ndarray:
    """Labels drawn on an RGB image (both at display size): outlines `width` px wide (thickened inward, so
    neighbouring outlines stay visible), or translucent fill."""
    out = rgb.copy()
    if style == "outline":
        edge = boundaries(labels)
        for v in np.unique(labels[edge]):
            inside = labels == v
            line = edge & inside
            if width > 1:
                line = ndimage.binary_dilation(line, iterations=width - 1) & inside
            out[line] = colour_of(colours, int(v))
    else:
        for v in np.unique(labels):
            if v:
                m = labels == v
                out[m] = (0.45 * out[m] + 0.55 * np.array(colour_of(colours, int(v)))).astype(np.uint8)
    return out


def caption(im: Image.Image, text: str) -> Image.Image:
    ImageDraw.Draw(im).text((8, 6), text, fill=(255, 255, 255), font=render.font(14, True),
                            stroke_width=2, stroke_fill=(0, 0, 0))
    return im


def row(panels: list[Image.Image]) -> Image.Image:
    out = Image.new("RGB", (sum(p.width for p in panels) + GAP * (len(panels) - 1), max(p.height for p in panels)),
                    "white")
    x = 0
    for p in panels:
        out.paste(p, (x, 0))
        x += p.width + GAP
    return out


def column(panels: list[Image.Image]) -> Image.Image:
    out = Image.new("RGB", (max(p.width for p in panels), sum(p.height for p in panels) + GAP * (len(panels) - 1)),
                    "white")
    y = 0
    for p in panels:
        out.paste(p, (0, y))
        y += p.height + GAP
    return out


def with_legend(im: Image.Image, title: str, entries: list[tuple[str, tuple]]) -> Image.Image:
    """A white header above the image: a title and one coloured box per legend entry."""
    font = render.font(15)
    probe = ImageDraw.Draw(im)
    widths = [30 + probe.textlength(name, font=font) + 24 for name, _ in entries]
    lines, x = [[]], 10 + probe.textlength(title, font=render.font(15, True)) + 30
    for (name, colour), w in zip(entries, widths):  # wrap the legend when the image is narrow
        if x + w > max(im.width, 400) and lines[-1]:
            lines.append([])
            x = 10
        lines[-1].append((name, colour, x))
        x += w
    header = 34 * len(lines) + 6
    out = Image.new("RGB", (max(im.width, 400), im.height + header), "white")
    out.paste(im, (0, header))
    d = ImageDraw.Draw(out)
    d.text((10, 10), title, fill="black", font=render.font(15, True))
    for k, line in enumerate(lines):
        for name, colour, x in line:
            y = 10 + 34 * k
            d.rectangle([x, y + 2, x + 20, y + 18], fill=colour, outline="black")
            d.text((x + 28, y + 1), name, fill="black", font=font)
    return out


def legend_entries(colours: dict[int, tuple], classes: dict[str, int] | None) -> list[tuple[str, tuple]]:
    if classes:
        return [(name, colours[v]) for name, v in sorted(classes.items(), key=lambda t: t[1]) if v in colours]
    return [("objects (colour = id)", (200, 200, 200))]
