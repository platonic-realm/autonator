"""How wide is the peripheral (non-cornea) tissue band? For every example eye: distance from the tissue edge of
non-cornea tissue pixels; prints percentiles of the per-eye maximum. cornea_band_width.py <examples npy>"""
import json, sys
import numpy as np, zarr
from scipy import ndimage
from autonator_lab import paths
W = paths.CORNEA_WORK
meta = json.load(open(W / "stack_x4.json")); st = zarr.open_array(str(W / "stack_x4.zarr"), mode="r")
lab = np.load(W / sys.argv[1], mmap_mode="r")
mx = []
for i in range(len(meta["planes"])):
    g = np.asarray(lab[i]) == 1
    if not g.any():
        continue
    h, w = meta["shapes"][meta["planes"][i]]; img = np.asarray(st[i, :h, :w]); g = g[:h, :w]
    tis = ndimage.binary_fill_holes(ndimage.binary_opening(ndimage.gaussian_filter(img.astype(float), 2) > 4, iterations=2))
    d = ndimage.distance_transform_edt(tis)
    per = tis & ~ndimage.binary_dilation(g, iterations=2)
    mx.append(np.percentile(d[per], 99) if per.any() else 0)
print(len(mx), "eyes; per-eye 99th pct distance of peripheral tissue from the tissue edge:", np.percentile(mx, [50, 90, 100]).round(1))
