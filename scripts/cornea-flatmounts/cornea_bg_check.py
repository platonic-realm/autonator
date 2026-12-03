"""Background level check: intensity percentiles of the gap pixels outside the user's polygons (border-connected
dark area) vs cornea pixels, at 1/16 scale, contrast-stretched. cornea_bg_check.py"""
import json
import numpy as np, zarr
from scipy import ndimage
from autonator_lab import paths
W = paths.CORNEA_WORK
meta = json.load(open(W / "stack_x4.json")); st = zarr.open_array(str(W / "stack_x4.zarr"), mode="r")
ex = np.load(W / "stack_x4_examples.npy", mmap_mode="r"); cor, bg = [], []
for i in meta["with_example"]:
    h, w = meta["shapes"][meta["planes"][i]]
    full = np.asarray(st[i]).astype(np.float32); lo, hi = np.percentile(full, [0.5, 99.5])
    img = ndimage.gaussian_filter(np.clip((full[:h, :w] - lo) / max(hi - lo, 1e-6) * 255, 0, 255), 1)
    g = np.asarray(ex[i, :h, :w]) == 1
    cor.append(np.percentile(img[g], [0.1, 1, 5])); bg.append(np.percentile(img[~ndimage.binary_dilation(g, iterations=5)], [50, 75]))
print("cornea 0.1/1/5 pct (min over eyes):", np.min(cor, 0).round(1), "median:", np.median(cor, 0).round(1))
print("outside 50/75 pct median:", np.median(bg, 0).round(1))
