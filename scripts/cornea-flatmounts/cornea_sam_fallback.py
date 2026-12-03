"""Automatic SAM 2 prompts for the cornea (fallback for eyes where the U-Net fails): positives in the deep tissue
(far from any tissue edge), negatives just inside the outer rim of the tissue (edge points far from the centre,
i.e. the limbus/periphery side, not the radial cuts). Scores on example eyes (IoU), or writes masks for given
planes. cornea_sam_fallback.py eval <examples npy> | apply <planes comma-separated|flagged> <out npy>"""
import json, sys
import numpy as np, zarr
from scipy import ndimage
from autonator import models
from autonator_lab import paths
W = paths.CORNEA_WORK
meta = json.load(open(W / "stack_x4.json")); st = zarr.open_array(str(W / "stack_x4.zarr"), mode="r")


def plane(i):
    h, w = meta["shapes"][meta["planes"][i]]
    full = np.asarray(st[i]).astype(np.float32); lo, hi = np.percentile(full, [0.5, 99.5])
    return np.clip((full[:h, :w] - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)


def sam_cornea(img, rim_in=12, rim_pct=70):
    tis = ndimage.binary_fill_holes(ndimage.binary_opening(ndimage.gaussian_filter(img.astype(float), 2) > 4, iterations=2))
    L, n = ndimage.label(tis)
    if not n:
        return None
    tis = L == (np.argmax(ndimage.sum(tis, L, range(1, n + 1))) + 1)
    d = ndimage.distance_transform_edt(tis)
    cy, cx = ndimage.center_of_mass(tis)
    deep = np.argwhere(d > 0.6 * d.max())
    pos = deep[np.linspace(0, len(deep) - 1, 6).astype(int)]
    ring = np.argwhere((d > rim_in - 2) & (d < rim_in + 2))
    r = np.hypot(ring[:, 0] - cy, ring[:, 1] - cx)
    outer = ring[r > np.percentile(r, rim_pct)]
    ang = np.arctan2(outer[:, 0] - cy, outer[:, 1] - cx)
    neg = [outer[np.argmin(np.abs(np.angle(np.exp(1j * (ang - a)))))] for a in np.linspace(-np.pi, np.pi, 12, endpoint=False)]
    neg = np.unique(np.array(neg), axis=0)
    pts = [[p[1], p[0]] for p in pos] + [[p[1], p[0]] for p in neg]
    lab = [1] * len(pos) + [0] * len(neg)
    m, _ = models.sam2_image(img, pts, lab, None, multimask=False)[0]
    m = ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=6)) & tis
    L, n = ndimage.label(m)
    return L == (np.argmax(ndimage.sum(m, L, range(1, n + 1))) + 1) if n else None


if sys.argv[1] == "eval":
    ex = np.load(W / sys.argv[2], mmap_mode="r"); res = []
    for i in range(len(meta["planes"])):
        g = np.asarray(ex[i]) == 1
        if not g.any():
            continue
        img = plane(i); g = g[:img.shape[0], :img.shape[1]]
        m = sam_cornea(img)
        iou = 0 if m is None else (m & g).sum() / (m | g).sum()
        res.append((i, meta["planes"][i][:30], round(float(iou), 3)))
    for r in res:
        print(*r)
    print("mean IoU", round(float(np.mean([r[2] for r in res])), 3), "median", round(float(np.median([r[2] for r in res])), 3))
else:
    planes = [int(v) for v in sys.argv[2].split(",")]
    out = np.zeros((len(meta["planes"]),) + tuple(meta["canvas"]), np.uint8)
    for i in planes:
        img = plane(i); m = sam_cornea(img)
        if m is not None:
            out[i, :m.shape[0], :m.shape[1]] = m
    np.save(sys.argv[3], out); print("wrote", len(planes))
