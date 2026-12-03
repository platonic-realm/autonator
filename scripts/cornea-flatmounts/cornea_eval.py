"""Score a cornea model on held-out eyes (development check): IoU and boundary distance against the example, and an
overview sheet (example yellow, prediction cyan). cornea_eval.py <model .pt> <planes, comma-separated> <out png> [stack suffix, e.g. _x4] [tta] [clip=1.05]"""
import json
import sys
import numpy as np
import zarr
from PIL import Image
from scipy import ndimage
from skimage.segmentation import find_boundaries
from autonator import finetune
from autonator_lab import paths

W = paths.CORNEA_WORK
SUF = sys.argv[4] if len(sys.argv) > 4 else ""
meta = json.load(open(W / f"stack{SUF}.json"))
stack = zarr.open_array(str(W / f"stack{SUF}.zarr"), mode="r")
EXF = next((a.split("=", 1)[1] for a in sys.argv[5:] if a.startswith("examples=")), f"stack{SUF}_examples.npy")
lab = np.load(W / EXF, mmap_mode="r")
nets = [finetune.load(m)[0] for m in sys.argv[1].split(",")]  # several: probabilities averaged
planes = [int(v) for v in sys.argv[2].split(",")]
tiles, rows = [], []
for i in planes:
    h, w = meta["shapes"][meta["planes"][i]]
    full = np.asarray(stack[i]).astype(np.float32)  # same contrast stretch as train_model (whole plane)
    lo_, hi_ = np.percentile(full, [0.5, 99.5])
    img = np.clip((full[:h, :w] - lo_) / max(hi_ - lo_, 1e-6) * 255, 0, 255).astype(np.uint8)
    TTA = "tta" in sys.argv[5:] if len(sys.argv) > 5 else False
    def pred(a):
        return np.mean([finetune.predict(n_, a[None], 0)[1] for n_ in nets], 0)
    if TTA:  # flips and 90-degree rotations, averaged
        ps = []
        for k in range(4):
            for fl in (False, True):
                a = np.rot90(img, k); a = a[:, ::-1] if fl else a
                q = pred(np.ascontiguousarray(a)); q = q[:, ::-1] if fl else q
                ps.append(np.rot90(q, -k))
        p = np.mean(ps, 0)
    else:
        p = pred(img)
    m = p >= 0.5
    L, n = ndimage.label(m)
    if n:
        m = ndimage.binary_fill_holes(L == (np.argmax(ndimage.sum(m, L, range(1, n + 1))) + 1))
    g = np.asarray(lab[i, :h, :w]) == 1
    DEEP = next((float(a.split("=")[1]) for a in sys.argv[5:] if a.startswith("deep=")), None)
    if DEEP:  # tissue deeper than the widest peripheral band is always cornea (fills inward cuts in dark corneas)
        tis = ndimage.binary_fill_holes(ndimage.binary_opening(ndimage.gaussian_filter(img.astype(float), 2) > 4, iterations=2))
        deep = ndimage.distance_transform_edt(tis) > DEEP
        m = m | deep
        L, n = ndimage.label(m)
        if n:
            m = ndimage.binary_fill_holes(L == (np.argmax(ndimage.sum(m, L, range(1, n + 1))) + 1))
    CLIP = next((float(a.split("=")[1]) for a in sys.argv[5:] if a.startswith("clip=")), None)
    if CLIP and m.any():  # limbus is a circle before flattening: clip bulges beyond the robust outer radius
        cy, cx = ndimage.center_of_mass(m)
        yy, xx = np.nonzero(find_boundaries(m))
        r = np.hypot(yy - cy, xx - cx); th = np.arctan2(yy - cy, xx - cx)
        bins = np.digitize(th, np.linspace(-np.pi, np.pi, 181))
        rmax = np.array([r[bins == b].max() for b in np.unique(bins)])
        R = np.median(rmax[rmax >= np.percentile(rmax, 40)])
        Y, X = np.mgrid[:h, :w]
        m = m & (np.hypot(Y - cy, X - cx) <= CLIP * R)
    # the delivered form: one polygon (simplified contour of the mask), rasterised again for scoring
    from skimage.measure import find_contours, approximate_polygon
    from PIL import ImageDraw
    cs = find_contours(np.pad(m, 1).astype(float), 0.5)
    if cs:
        c = approximate_polygon(max(cs, key=len) - 1, tolerance=1.0)
        pm = Image.new("L", (w, h), 0)
        ImageDraw.Draw(pm).polygon([(x, y) for y, x in c], fill=1)
        m = np.array(pm) > 0
    iou = (m & g).sum() / max((m | g).sum(), 1)
    dg, dm = ndimage.distance_transform_edt(~find_boundaries(g)), ndimage.distance_transform_edt(~find_boundaries(m))
    bd = (np.mean(dg[find_boundaries(m)]) + np.mean(dm[find_boundaries(g)])) / 2
    rows.append((meta["planes"][i], round(float(iou), 3), round(float(bd), 1), len(c) if cs else 0))
    rgb = np.repeat(img[..., None], 3, -1)
    rgb[ndimage.binary_dilation(find_boundaries(g), iterations=3)] = (255, 220, 0)
    rgb[ndimage.binary_dilation(find_boundaries(m), iterations=3)] = (0, 220, 255)
    t = Image.fromarray(rgb); t = t.resize((700, int(700 * t.height / t.width))) if t.width < 700 else t; t.thumbnail((700, 700)); tiles.append(t)
for r in rows:
    print(r[0], "IoU", r[1], "mean boundary distance (px at this scale)", r[2], "polygon points", r[3])
print("mean IoU", np.mean([r[1] for r in rows]).round(3), "mean boundary distance", np.mean([r[2] for r in rows]).round(1))
sheet = Image.new("RGB", (len(tiles) * 710, 710), "black")
for k, t in enumerate(tiles):
    sheet.paste(t, (k * 710, 0))
sheet.save(sys.argv[3], quality=85)
