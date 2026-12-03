"""Naive corneas (all planes with "all"): cornea = smooth dark tissue = tissue (above background) minus the bright speckled band
(high local density of bright spots). Renders tests for given planes. cornea_naive_region.py <planes> <out dir>"""
import json, sys
from pathlib import Path
import numpy as np, zarr
from PIL import Image
from scipy import ndimage
from skimage.segmentation import find_boundaries
from autonator_lab import paths
W = paths.CORNEA_WORK; out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
m2 = json.load(open(W / "stack_x2.json")); st = zarr.open_array(str(W / "stack_x2.zarr"), mode="r")


def largest(m):
    L, n = ndimage.label(m)
    return L == (np.argmax(ndimage.sum(m, L, range(1, n + 1))) + 1) if n else m


def naive_cornea(img):
    g = img.astype(np.float32)
    bg = ndimage.gaussian_filter(g, 4)
    tissue = ndimage.binary_fill_holes(ndimage.binary_opening(bg > max(3, np.percentile(bg, 25) * 1.5), iterations=3))
    tissue = largest(tissue)
    spots = (g - ndimage.uniform_filter(g, 15)) > 25                         # bright punctate signal
    dens = ndimage.uniform_filter(spots.astype(np.float32), 41)               # local spot density
    smooth = dens < np.percentile(dens[tissue], 55) * 1.0 + 0.01
    c = tissue & smooth
    c = ndimage.binary_opening(c, iterations=6)
    c = largest(c)
    c = ndimage.binary_closing(c, iterations=8) & tissue
    c = ndimage.binary_fill_holes(c)
    # remove narrow peninsulas into gaps of the band, then smooth the outer edge; cut edges stay exact (& tissue)
    disk = lambda r: np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r
    c = largest(ndimage.binary_opening(np.pad(c, 25), structure=disk(18))[25:-25, 25:-25])
    c = (ndimage.gaussian_filter(c.astype(np.float32), 10) > 0.5) & tissue
    c = ndimage.binary_fill_holes(largest(c))
    # background open to the outside (radial cut gaps reach the centre): dark pixels, unblurred, connected to the
    # image border, are never cornea
    g1 = ndimage.gaussian_filter(g, 1)
    thr = max(4, 0.35 * np.median(g1[c])) if c.any() else 4
    bgl, _ = ndimage.label(g1 <= thr)
    edge = np.unique(np.concatenate([bgl[0], bgl[-1], bgl[:, 0], bgl[:, -1]]))
    outside = np.isin(bgl, edge[edge > 0])
    outside = ndimage.binary_dilation(outside, iterations=1)
    c &= ~outside
    c = largest(ndimage.binary_opening(c, iterations=2))
    # leaks into gaps of the band: seen from the centre the outer edge varies smoothly with angle, a leak is an
    # outward spike; clip every direction to the median edge radius of its neighbourhood (cut gaps are background,
    # removed above, so they do not pull the median down where the tissue is)
    cy, cx = ndimage.center_of_mass(c)
    Y, X = np.mgrid[:c.shape[0], :c.shape[1]]
    ang = np.arctan2(Y - cy, X - cx); rad = np.hypot(Y - cy, X - cx)
    NB = 360
    b = ((ang + np.pi) / (2 * np.pi) * NB).astype(int) % NB
    rmax = np.zeros(NB)
    edge = c & ~ndimage.binary_erosion(c)
    for k in range(NB):
        e = rad[edge & (b == k)]
        rmax[k] = np.percentile(e, 90) if len(e) else 0
    tissue_r = np.zeros(NB)
    te = (tissue & ~outside); te = te & ~ndimage.binary_erosion(te)
    for k in range(NB):
        e = rad[te & (b == k)]
        tissue_r[k] = e.max() if len(e) else 0
    valid = rmax > 0.6 * np.median(rmax[rmax > 0])          # directions that hit the band (not a cut gap)
    rr = np.where(valid, rmax, np.nan)
    win = 45
    pad = np.concatenate([rr[-win:], rr, rr[:win]])
    med = np.array([np.nanpercentile(pad[k:k + 2 * win + 1], 40) for k in range(NB)])
    limit = np.where(np.isnan(med), rmax, med * 1.10)
    c &= rad <= limit[b]
    c = ndimage.binary_fill_holes(largest(ndimage.binary_opening(c, iterations=3)))
    # thin fingers into gaps of the band (narrower than ~28 px) go; petals are far wider
    dk = np.hypot(*np.mgrid[-14:15, -14:15]) <= 14
    c = ndimage.binary_fill_holes(largest(ndimage.binary_opening(np.pad(c, 16), structure=dk)[16:-16, 16:-16]))
    return c, tissue & ~outside, dens


def smooth_polygon(c, outside, sigma=18):
    """Clean polygon in the style of the user's examples. The contour is resampled every ~2 px; vertices on the
    background (cut edges and tips) stay as they are; along each run of other vertices (outer edge on the band)
    the distance from the centre is smoothed (Gaussian over the run), so outer edges become smooth arcs.
    Returns [[x, y], ...] and its mask."""
    from skimage.measure import approximate_polygon, find_contours
    from PIL import ImageDraw
    cont = max(find_contours(np.pad(c, 1).astype(float), 0.5), key=len) - 1
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(cont, axis=0).T))]
    t = np.arange(0, d[-1], 2.0)
    P = np.c_[np.interp(t, d, cont[:, 0]), np.interp(t, d, cont[:, 1])]
    near_bg = ndimage.binary_dilation(outside, iterations=5)
    fixed = np.array([near_bg[min(int(round(y)), c.shape[0] - 1), min(int(round(x)), c.shape[1] - 1)] for y, x in P])
    cy, cx = ndimage.center_of_mass(c)
    ang = np.arctan2(P[:, 0] - cy, P[:, 1] - cx); rad = np.hypot(P[:, 0] - cy, P[:, 1] - cx)
    n = len(P)
    if fixed.all() or not fixed.any():
        runs = [np.arange(n)] if not fixed.any() else []
    else:
        start = int(np.argmax(fixed))  # rotate so the sequence starts on a fixed vertex
        order = np.roll(np.arange(n), -start)
        runs, cur = [], []
        for j in order:
            if fixed[j]:
                if cur:
                    runs.append(np.array(cur)); cur = []
            else:
                cur.append(j)
        if cur:
            runs.append(np.array(cur))
    rs = rad.copy()
    for r in runs:
        if len(r) < 5:
            continue
        # pad with the end values so ends meet the fixed cut vertices
        sm = ndimage.gaussian_filter1d(rad[r], sigma, mode="nearest")
        w = np.minimum(np.arange(len(r)), np.arange(len(r))[::-1]) / 6.0
        w = np.clip(w, 0, 1)
        rs[r] = w * sm + (1 - w) * rad[r]
    P = np.c_[cy + rs * np.sin(ang), cx + rs * np.cos(ang)]
    P = approximate_polygon(np.vstack([P, P[:1]]), tolerance=0.8)[:-1]
    im = Image.new("L", (c.shape[1], c.shape[0]), 0)
    ImageDraw.Draw(im).polygon([(x, y) for y, x in P], fill=1)
    return [[float(x), float(y)] for y, x in P], np.array(im) > 0


planes = list(range(len(m2["planes"]))) if sys.argv[1] == "all" else [int(v) for v in sys.argv[1].split(",")]
planes = [i for i in planes if "Naive" in m2["planes"][i]]
polys = {}
for i in planes:
    k = m2["planes"][i]; h, w = m2["shapes"][k]
    full = np.asarray(st[i]).astype(np.float32); lo, hi = np.percentile(full, [0.5, 99.5])
    img = np.clip((full[:h, :w] - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    c, t, d = naive_cornea(img)
    g1 = ndimage.gaussian_filter(img.astype(np.float32), 1)
    bgl, _ = ndimage.label(g1 <= max(4, 0.35 * np.median(g1[c])))
    edge = np.unique(np.concatenate([bgl[0], bgl[-1], bgl[:, 0], bgl[:, -1]]))
    poly, c = smooth_polygon(c, np.isin(bgl, edge[edge > 0]))
    polys[k] = poly
    rgb = np.repeat(img[..., None], 3, -1); o = rgb.copy()
    o[c] = (o[c] * 0.6 + np.array((0, 220, 255)) * 0.4).astype(np.uint8)
    o[ndimage.binary_dilation(find_boundaries(c), iterations=2)] = (0, 220, 255)
    o[find_boundaries(t)] = (255, 255, 0)
    Image.fromarray(np.concatenate([rgb, np.full((h, 10, 3), 255, np.uint8), o], 1)).save(out / f"{i}_{k[-10:]}.png")
    # zoom on the centre (where the cut tips are), 2x
    cy, cx = [int(v) for v in ndimage.center_of_mass(c)]
    z = o[max(0, cy - 220):cy + 220, max(0, cx - 220):cx + 220]
    Image.fromarray(z).resize((z.shape[1] * 2, z.shape[0] * 2), Image.NEAREST).save(out / f"{i}_centre.png")
    np.save(out / f"{i}.npy", c)
    print(i, k, "cornea frac of tissue %.2f" % (c.sum() / max(t.sum(), 1)), len(poly), "points", flush=True)
json.dump(polys, open(out / "polygons_x2.json", "w"))
