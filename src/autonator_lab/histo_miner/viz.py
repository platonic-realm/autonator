"""Overlays and galleries for the agent to inspect."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from skimage.segmentation import find_boundaries


def outline(img: np.ndarray, lab: np.ndarray, color=(0, 255, 0), colors: dict | None = None) -> np.ndarray:
    out = img.copy()
    b = find_boundaries(lab, mode="inner")
    if colors is None:
        out[b] = color
    else:
        for k, c in colors.items():
            out[b & (lab == k)] = c
    return out


def sheet(tiles: list[np.ndarray], titles: list[str], cols: int, scale: int = 1) -> Image.Image:
    h, w = tiles[0].shape[:2]
    h, w = h * scale, w * scale
    rows = (len(tiles) + cols - 1) // cols
    im = Image.new("RGB", (cols * (w + 4), rows * (h + 16)), "white")
    d = ImageDraw.Draw(im)
    for i, (t, s) in enumerate(zip(tiles, titles)):
        x, y = (i % cols) * (w + 4), (i // cols) * (h + 16)
        im.paste(Image.fromarray(t).resize((w, h), Image.NEAREST), (x, y + 14))
        d.text((x + 2, y + 1), s, fill="black")
    return im
