"""Final cornea polygons from the corrected 1/8-scale labels (cornea8 task export): per eye the largest component,
holes filled, lightly smoothed, simplified; written in 1/16-scale coordinates as <out>_polygons_x4.json (the
format delivery and rendering read). Source: "example" for the user's own examples, "checked" otherwise.
cornea_x2_to_polys.py <labels npy> <out name>"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
from skimage.measure import approximate_polygon, find_contours
import zarr
from autonator_lab import paths
sys.path.insert(0, str(Path(__file__).parent))
_src = (Path(__file__).parent / "cornea_naive_region.py").read_text()
exec(_src[_src.index("def smooth_polygon"):_src.index("planes = list(range")])
W = paths.CORNEA_WORK
m2 = json.load(open(W / "stack_x2.json")); lab = np.load(sys.argv[1], mmap_mode="r")
st = zarr.open_array(str(W / "stack_x2.zarr"), mode="r")
user = set(m2["with_example"]); polys, source, notes = {}, {}, {}
for i, k in enumerate(m2["planes"]):
    h, w = m2["shapes"][k]; m = np.asarray(lab[i, :h, :w]) == 1
    L, n = ndimage.label(m)
    if not n:
        notes[k] = "empty"; continue
    m = ndimage.binary_fill_holes(L == (np.argmax(ndimage.sum(m, L, range(1, n + 1))) + 1))
    if i in user:
        m = ndimage.gaussian_filter(m.astype(float), 1.5) > 0.5
        c = approximate_polygon(max(find_contours(np.pad(m, 1).astype(float), 0.5), key=len) - 1, tolerance=1.0)
        polys[k] = [[float(x) / 2, float(y) / 2] for y, x in c[:-1]]
    else:  # smooth arcs along the band, cut edges kept (same as the naive approach)
        full = np.asarray(st[i]).astype(np.float32); lo, hi = np.percentile(full, [0.5, 99.5])
        img = np.clip((full[:h, :w] - lo) / max(hi - lo, 1e-6) * 255, 0, 255)
        g1 = ndimage.gaussian_filter(img, 1)
        bgl, _ = ndimage.label(g1 <= max(4, 0.35 * np.median(g1[m])))
        e = np.unique(np.concatenate([bgl[0], bgl[-1], bgl[:, 0], bgl[:, -1]]))
        outside = np.isin(bgl, e[e > 0])
        m = ndimage.binary_fill_holes(m & ~outside) if (m & ~outside).any() else m
        L, n = ndimage.label(m); m = L == (np.argmax(ndimage.sum(m, L, range(1, n + 1))) + 1)
        P, _ = smooth_polygon(m, outside)
        polys[k] = [[x / 2, y / 2] for x, y in P]
    source[k] = "example" if i in user else "checked"
json.dump({"polygons": polys, "source": source, "notes": notes, "scale_to_full": 16}, open(W / f"{sys.argv[2]}_polygons_x4.json", "w"))
print(len(polys), "polygons", notes)
