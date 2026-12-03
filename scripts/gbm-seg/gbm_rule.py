"""GBM annotation by the biological definition (docs/datasets/gbm-seg/convention.md): collagen IV band (ch1) with nephrin (ch0)
directly against it. Per slice. Renders comparisons with the three experts on the test crops.
gbm_rule.py <out dir> [files...]"""
import glob, sys
from pathlib import Path
import numpy as np, tifffile
from PIL import Image
from scipy import ndimage
from autonator_lab import paths

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
D = paths.GBM_DATA


def stretch(c):
    lo, hi = np.percentile(c, [1, 99.7]); return np.clip((c.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1)


def gbm_slice(neph, col, wga):
    """GBM as the literature places it: the collagen IV wall directly bordering a capillary lumen, with the
    podocyte slit-diaphragm line (nephrin) just outside it. Mesangial matrix (collagen without nephrin) and
    Bowman's capsule (outside the tuft) are excluded; the urinary space (dark, but lined by nephrin rather
    than collagen) is not taken for a lumen."""
    from skimage.filters import threshold_otsu
    from skimage.measure import label as cclabel, regionprops
    from skimage.morphology import remove_small_objects
    n, c, w = stretch(neph), stretch(col), stretch(wga)
    nb = ndimage.gaussian_filter(n, 3)
    # membrane: collagen IV (WGA where collagen is faint) brighter than its surroundings
    mem = ndimage.gaussian_filter(np.maximum(c, 0.7 * w), 1.5)
    memb = (mem > ndimage.uniform_filter(mem, 41) + 0.02) & (mem > np.percentile(mem, 55))
    # lumens: dark in all stains, compact
    allm = ndimage.gaussian_filter(np.maximum(np.maximum(c, w), n), 3)
    dark = ndimage.binary_opening(allm < np.minimum(threshold_otsu(allm), ndimage.uniform_filter(allm, 151) * 0.6), iterations=3)
    L = cclabel(dark); lum = np.zeros_like(dark)
    for r in regionprops(L):
        if 800 <= r.area <= 400000 and r.solidity >= 0.7:
            lum[L == r.label] = True
    lum = ndimage.binary_fill_holes(lum)
    grown = lum.copy()
    for _ in range(20):  # out to the membrane, not through it
        grown |= ndimage.binary_dilation(grown) & ~memb
    # drop dark spaces whose rim is nephrin (urinary space between podocytes)
    nhi = ndimage.gaussian_filter(n, 2) > max(np.percentile(n, 75), ndimage.uniform_filter(n, 61).mean())
    rim = grown & ~ndimage.binary_erosion(grown, iterations=6)
    G = cclabel(grown)
    for r in regionprops(G):
        m = G == r.label; rr = m & rim
        if rr.sum() and (rr & nhi).sum() / rr.sum() > 0.35:
            grown[m] = False
    dg = ndimage.distance_transform_edt(~grown)
    wall = memb & (dg <= 5) & ~grown
    # nephrin just outside the wall
    near = ndimage.distance_transform_edt(~(nhi & (dg > 3) & (dg <= 18))) <= 10
    g = wall & near
    g = ndimage.binary_closing(g, iterations=3) & (dg <= 7) & ~grown
    g = ndimage.binary_dilation(g, iterations=1) & ~grown
    g &= glomerular_tuft(nb) & inside_bowman(c)
    return remove_small_objects(g, 150)


def inside_bowman(c):
    """Bowman's capsule is the thickest, brightest collagen IV ring; the tuft lies inside it. Where the slice
    shows no closed capsule, nothing is excluded."""
    cap = ndimage.gaussian_filter(c, 4) > np.percentile(c, 97)
    cap = ndimage.binary_closing(cap, iterations=15)
    filled = ndimage.binary_fill_holes(cap)
    if (filled & ~cap).sum() < 0.05 * c.size:
        return np.ones_like(cap)
    L, k = ndimage.label(filled)
    sz = ndimage.sum(filled, L, range(1, k + 1))
    return ndimage.binary_dilation(L == (np.argmax(sz) + 1), iterations=5)


def glomerular_tuft(nb):
    """The region dense in podocytes: nephrin smoothed at the scale of capillary loops, its large components."""
    from skimage.filters import threshold_otsu
    d = ndimage.gaussian_filter(nb, 30)
    t = d > 0.6 * threshold_otsu(d)  # loose: nephrin is fainter in parts of the tuft
    t = ndimage.binary_fill_holes(t)
    L, k = ndimage.label(t)
    if not k:
        return t
    sz = ndimage.sum(t, L, range(1, k + 1))
    t = np.isin(L, [i + 1 for i, s_ in enumerate(sz) if s_ >= 0.25 * sz.max()])
    from skimage.morphology import convex_hull_image
    L, k = ndimage.label(t)
    t = np.logical_or.reduce([convex_hull_image(L == i) for i in range(1, k + 1)])
    return ndimage.binary_dilation(t, iterations=15)


def annotate(a):
    return np.stack([gbm_slice(a[z, 0], a[z, 1], a[z, 2]) for z in range(len(a))])


def dice(x, y):
    return 2 * (x & y).sum() / max(x.sum() + y.sum(), 1)


rows = []
for vol in ("AUY380.Series004", "BDP669.Series008", "CKM105.Series002"):
    exp = {}
    for who in ("Chris", "David", "Robin"):
        f = glob.glob(str(D / f"ds_test_labeled/ds_test_labeled/{who}/*{vol}*.tif"))[0]; a = tifffile.imread(f); exp[who] = a[:, 3] > 0
    g = annotate(a[:, :3])
    r = {w: round(float(dice(g, m)), 3) for w, m in exp.items()}
    ws = list(exp); r.update({f"{ws[i]}-{ws[j]}": round(float(dice(exp[ws[i]], exp[ws[j]])), 3) for i in range(3) for j in range(i + 1, 3)})
    print(vol, r, flush=True)
    z = len(a) // 2
    rgb = np.stack([stretch(a[z, 0]), stretch(a[z, 1]), stretch(a[z, 2])], -1); rgb = (rgb * 255).astype(np.uint8)
    def ov(m, col):
        o = rgb.copy(); b = m & ~ndimage.binary_erosion(m); o[ndimage.binary_dilation(b)] = col; return o
    sep = np.full((rgb.shape[0], 8, 3), 255, np.uint8)
    im = np.concatenate([rgb, sep, ov(g[z], (255, 255, 0)), sep, ov(exp["Chris"][z], (0, 255, 0)), sep, ov(exp["David"][z], (255, 128, 0)), sep, ov(exp["Robin"][z], (255, 255, 255))], 1)
    Image.fromarray(im).save(out / f"test_{vol}.png")
