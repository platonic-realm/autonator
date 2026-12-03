"""Flag eyes whose automatic cornea looks wrong: polygon area / tissue area unusually small, or a ragged outline
(low solidity). Compares with the same measures on the example eyes. cornea_flag.py <examples npy>"""
import json, sys
import numpy as np, zarr
from scipy import ndimage
from skimage.measure import regionprops
from autonator_lab import paths
W = paths.CORNEA_WORK
meta = json.load(open(W / "stack_x4.json")); st = zarr.open_array(str(W / "stack_x4.zarr"), mode="r")
auto = np.load(W / "auto_masks_x4.npy", mmap_mode="r"); ex = np.load(W / sys.argv[1], mmap_mode="r")


def measures(img, m):
    tis = ndimage.binary_fill_holes(ndimage.binary_closing(ndimage.gaussian_filter(img.astype(float), 3) > 1.0, iterations=4))
    L, n = ndimage.label(tis)
    if n:
        tis = L == (np.argmax(ndimage.sum(tis, L, range(1, n + 1))) + 1)
    rp = regionprops(m.astype(np.uint8))
    return m.sum() / max(tis.sum(), 1), (rp[0].solidity if rp else 0)


rows, exr = [], []
for i, k in enumerate(meta["planes"]):
    h, w = meta["shapes"][k]; img = np.asarray(st[i, :h, :w])
    a = np.asarray(auto[i, :h, :w]) > 0; e = np.asarray(ex[i, :h, :w]) == 1
    rows.append((i, k, *measures(img, a)))
    if e.any():
        exr.append(measures(img, e))
exr = np.array(exr)
print("examples: area/tissue 5-50-95%", np.percentile(exr[:, 0], [5, 50, 95]).round(2), " solidity", np.percentile(exr[:, 1], [5, 50, 95]).round(2))
lo_a, lo_s = np.percentile(exr[:, 0], 2) * 0.9, np.percentile(exr[:, 1], 2) * 0.95
flag = [r for r in rows if r[2] < lo_a or r[3] < lo_s]
print(f"flagged {len(flag)} of {len(rows)} (area/tissue < {lo_a:.2f} or solidity < {lo_s:.2f}):")
print(json.dumps([[r[0], round(r[2], 2), round(r[3], 2)] for r in flag]))
