"""Nucleus instance segmentation back-ends (no training on the target data)."""
from __future__ import annotations

import numpy as np
from skimage.transform import resize

_cp = None
_amg = None


def cellpose_sam(img: np.ndarray, scale: float = 1.0, **kw) -> np.ndarray:
    """Cellpose-SAM (cpsam). `scale` resizes the image before inference; labels come back at input size."""
    global _cp
    from cellpose import models
    if _cp is None:
        _cp = models.CellposeModel(gpu=True)
    h, w = img.shape[:2]
    x = img if scale == 1 else (resize(img, (round(h * scale), round(w * scale)), order=1, preserve_range=True)).astype(np.uint8)
    masks, _, _ = _cp.eval(x, **kw)
    if scale != 1:
        masks = resize(masks, (h, w), order=0, preserve_range=True, anti_aliasing=False).astype(np.int32)
    return masks.astype(np.int32)


def sam2_auto(img: np.ndarray, size: int = 1024, points_per_side: int = 48, max_area_frac: float = 0.05) -> np.ndarray:
    """SAM 2.1 automatic mask generator on an upscaled tile; keeps small, blob-like masks, largest-first overlap removal."""
    global _amg
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    if _amg is None:
        _amg = SAM2AutomaticMaskGenerator.from_pretrained(
            "facebook/sam2.1-hiera-large", points_per_side=points_per_side,
            pred_iou_thresh=0.7, stability_score_thresh=0.85, min_mask_region_area=20)
    h, w = img.shape[:2]
    x = resize(img, (size, size), order=1, preserve_range=True).astype(np.uint8)
    anns = _amg.generate(x)
    lab = np.zeros((size, size), np.int32)
    k = 0
    for a in sorted(anns, key=lambda a: a["area"]):
        if a["area"] > max_area_frac * size * size:
            continue
        m = a["segmentation"] & (lab == 0)
        if m.sum() < 0.6 * a["area"]:
            continue
        k += 1
        lab[m] = k
    return resize(lab, (h, w), order=0, preserve_range=True, anti_aliasing=False).astype(np.int32)
