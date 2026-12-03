"""Tumour-region annotation on TumSeg 1.25x thumbnails: tissue mask, grid cells, Midnight-12k embeddings."""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.morphology import remove_small_objects

Image.MAX_IMAGE_PIXELS = None
CELL = 32   # grid cell, px at 1.25x (~240 um)
CTX = 64    # embedding context window, px (~470 um)


def load(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def tissue_mask(img: np.ndarray) -> np.ndarray:
    od = -np.log(np.clip(img.astype(float) / 255, 1 / 255, 1)).sum(-1)
    sat = img.max(-1).astype(float) - img.min(-1)
    m = (od > 0.25) & (sat > 18)
    m = ndimage.binary_opening(m, iterations=2)
    m = remove_small_objects(m, 400)
    return ndimage.binary_fill_holes(m)


def grid(img: np.ndarray, mask: np.ndarray, min_tissue=0.25):
    """Cells (row, col) whose tissue fraction >= min_tissue; returns array of (r, c)."""
    H, W = mask.shape
    R, C = H // CELL, W // CELL
    frac = mask[:R * CELL, :C * CELL].reshape(R, CELL, C, CELL).mean((1, 3))
    rc = np.argwhere(frac >= min_tissue)
    return rc, frac


def context_crop(img: np.ndarray, r: int, c: int, size=CTX) -> np.ndarray:
    cy, cx = r * CELL + CELL // 2, c * CELL + CELL // 2
    y0, x0 = cy - size // 2, cx - size // 2
    pad = size
    p = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), constant_values=240)
    return p[y0 + pad:y0 + pad + size, x0 + pad:x0 + pad + size]
