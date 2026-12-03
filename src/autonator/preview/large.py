"""Whole-slide and other very large 2D images: an overview with region outlines and numbered tile frames, and
zoomed tiles at full resolution. Only a subsampled overview and the tiles are read, never the whole image."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from autonator import render
from autonator.preview import draw
from autonator.preview.sources import Item


def render_item(item: Item, out: Path, seed: int, n_tiles: int = 4, tile: int = 512, overview_px: int = 1600,
                target: int = 600) -> list[str]:
    d = out / item.name
    d.mkdir(parents=True, exist_ok=True)
    H, W = (int(n) for n in item.labels.shape)
    step = max(1, int(np.ceil(max(H, W) / overview_px)))
    small_image = np.asarray(item.image[::step, ::step])
    small_labels = np.asarray(item.labels[::step, ::step])
    limits = draw.contrast_limits(small_image, item.channels_last)
    colours = draw.label_colours(small_labels, item.classes, seed)
    legend = draw.legend_entries(colours, item.classes)

    tile = min(tile, H, W)
    corners = tile_corners(small_labels, step, (H, W), tile, n_tiles, seed)
    raw, lab = draw.resized(draw.to_rgb(small_image, limits), small_labels, 1.0)
    overview = Image.fromarray(draw.overlay(raw, lab, colours))
    pen = ImageDraw.Draw(overview)
    for k, (r, c) in enumerate(corners, 1):
        box = [c / step, r / step, (c + tile) / step, (r + tile) / step]
        pen.rectangle(box, outline=(255, 255, 255), width=2)
        pen.text((box[0] + 4, box[1] + 2), str(k), fill=(255, 255, 255), font=render.font(16, True),
                 stroke_width=2, stroke_fill=(0, 0, 0))
    draw.with_legend(overview, f"{item.name}: overview ({H} x {W} px, shown 1:{step}), tiles numbered",
                     legend).save(d / "overview.png")
    files = [f"{item.name}/overview.png"]

    for k, (r, c) in enumerate(corners, 1):
        box = (slice(r, r + tile), slice(c, c + tile))
        raw, lab = draw.resized(draw.to_rgb(np.asarray(item.image[box]), limits), np.asarray(item.labels[box]),
                                draw.fit(tile, tile, target))
        pair = draw.row([draw.caption(Image.fromarray(raw), f"tile {k} at row {r}, col {c}"),
                         draw.caption(Image.fromarray(draw.overlay(raw, lab, colours)), "annotation")])
        draw.with_legend(pair, f"{item.name}: tile {k}", legend).save(d / f"tile_{k:02d}.png")
        files.append(f"{item.name}/tile_{k:02d}.png")
    return files


def tile_corners(small_labels: np.ndarray, step: int, shape: tuple[int, int], tile: int, n: int,
                 seed: int) -> list[tuple[int, int]]:
    """Top-left corners of n tiles: centred on randomly drawn labelled places (seeded), or anywhere if nothing
    is labelled; clipped to the image."""
    rng = np.random.default_rng(seed)
    places = np.argwhere(small_labels > 0)
    if len(places) == 0:
        places = np.argwhere(np.ones(small_labels.shape, bool))
    picks = places[rng.choice(len(places), size=min(n, len(places)), replace=False)] * step
    H, W = shape
    return [(int(np.clip(r - tile // 2, 0, H - tile)), int(np.clip(c - tile // 2, 0, W - tile))) for r, c in picks]
