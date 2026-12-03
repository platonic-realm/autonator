"""Cornea annotation at 1/8 scale: U-Net (512 px tiles) with flip/rotation averaging; largest component, holes
filled; dark background connected to the image border removed (radial cuts); outline smoothed (Gaussian on the
mask) and simplified to a polygon. The user's own examples override the model. Polygons are written in 1/16-scale
coordinates (as auto_polygons_x4.json) so delivery and rendering stay unchanged.
cornea_annotate_x2.py <model .pt> <out name>"""
import json, sys
import numpy as np, zarr
from scipy import ndimage
from skimage.measure import approximate_polygon, find_contours
from autonator import finetune
from autonator_lab import paths

finetune.TILE = 512
W = paths.CORNEA_WORK
meta = json.load(open(W / "stack_x2.json")); st = zarr.open_array(str(W / "stack_x2.zarr"), mode="r")
user = np.load(W / "stack_x2_examples.npy", mmap_mode="r")
net, _ = finetune.load(sys.argv[1]); OUT = sys.argv[2]
polys, source, notes = {}, {}, {}


def largest(m):
    L, n = ndimage.label(m)
    return ndimage.binary_fill_holes(L == (np.argmax(ndimage.sum(m, L, range(1, n + 1))) + 1)) if n else m


for i, key in enumerate(meta["planes"]):
    h, w = meta["shapes"][key]
    full = np.asarray(st[i]).astype(np.float32); lo, hi = np.percentile(full, [0.5, 99.5])
    img = np.clip((full[:h, :w] - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    u = np.asarray(user[i, :h, :w]) == 1
    if u.any():
        m = largest(u); source[key] = "example"
    else:
        ps = []
        for k in range(4):
            for fl in (False, True):
                a = np.rot90(img, k); a = a[:, ::-1] if fl else a
                q = finetune.predict(net, np.ascontiguousarray(a)[None], 0)[1]; q = q[:, ::-1] if fl else q
                ps.append(np.rot90(q, -k))
        p = np.mean(ps, 0)
        m = largest(p >= 0.5); source[key] = "model"
        if not m.any():
            notes[key] = "no cornea found"; continue
        g = ndimage.gaussian_filter(img.astype(float), 2)
        bgl, _ = ndimage.label(g <= max(6, 0.4 * np.median(g[m])))
        edge = np.unique(np.concatenate([bgl[0], bgl[-1], bgl[:, 0], bgl[:, -1]]))
        m &= ~np.isin(bgl, edge[edge > 0])
        m = largest(ndimage.gaussian_filter(m.astype(float), 4) > 0.5)  # smooth outline, no staircase
    c = approximate_polygon(max(find_contours(np.pad(m, 1).astype(float), 0.5), key=len) - 1, tolerance=1.5)
    polys[key] = [[float(x) / 2, float(y) / 2] for y, x in c[:-1]]  # 1/16-scale coordinates
    if i % 50 == 0:
        print(i, key, len(polys[key]), "points", flush=True)
json.dump({"polygons": polys, "notes": notes, "source": source, "scale_to_full": 16}, open(W / f"{OUT}_polygons_x4.json", "w"))
print(len(polys), "polygons", notes)
