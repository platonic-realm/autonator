"""Annotate every eye of the cornea stack: U-Net probabilities averaged over flips and 90-degree rotations, the
largest component with holes filled, clipped at the robust outer radius (the limbus is a circle before
flattening), then one simplified polygon. With --resample, each eye is first resampled to the tissue size of the example eyes (not needed once the examples include every kind of image). Writes work/auto_masks_x4.npy (stack, 1 = cornea) and
work/auto_polygons_x4.json ({eye key: [[x, y], ...]} at 1/16 scale).
cornea_annotate.py <model .pt> [clip factor]"""
import json
import sys
import numpy as np
import zarr
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage.measure import approximate_polygon, find_contours
from skimage.segmentation import find_boundaries
from autonator import finetune
from autonator_lab import paths

W = paths.CORNEA_WORK
meta = json.load(open(W / "stack_x4.json")); st = zarr.open_array(str(W / "stack_x4.zarr"), mode="r")
net, _ = finetune.load(sys.argv[1]); CLIP = float(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 1.0
H, Wd = meta["canvas"]
DEEP = 130
BG = 6  # background level (0..255, contrast-stretched) for open-to-outside gaps


def tissue_diameter(img):
    """Equivalent diameter of the flatmount (largest bright connected region, holes filled), in pixels."""
    g = ndimage.gaussian_filter(img.astype(np.float32), 3)
    t = g > 0.25 * np.percentile(g, 99)
    L, n = ndimage.label(ndimage.binary_closing(t, iterations=5))
    if not n:
        return None
    t = ndimage.binary_fill_holes(L == (np.argmax(ndimage.sum(t, L, range(1, n + 1))) + 1))
    return 2 * np.sqrt(t.sum() / np.pi)


# eyes are resampled to the typical size of the example eyes (the naive corneas were imaged at a higher
# resolution, so the same eye is about twice as many pixels)
ex = json.load(open(W / "stack_x4.json"))["with_example"]
D0 = float(np.median([tissue_diameter(np.asarray(st[i, :meta["shapes"][meta["planes"][i]][0], :meta["shapes"][meta["planes"][i]][1]]))
                      for i in ex]))
DMIN = float(min(tissue_diameter(np.asarray(st[i, :meta["shapes"][meta["planes"][i]][0], :meta["shapes"][meta["planes"][i]][1]])) or D0
                  for i in ex))
print("example tissue diameter (px): median", round(D0, 1), "min", round(DMIN, 1), flush=True)
masks = np.zeros((len(meta["planes"]), H, Wd), np.uint8); polys, notes, source = {}, {}, {}
LAB = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("labels=")), None)
labels = np.load(W / LAB, mmap_mode="r") if LAB else None  # user's and agent's own labels win over the model
for i, key in enumerate(meta["planes"]):
    h, w = meta["shapes"][key]
    full = np.asarray(st[i]).astype(np.float32)  # same contrast stretch as train_model (whole plane)
    lo_, hi_ = np.percentile(full, [0.5, 99.5])
    img0 = np.clip((full[:h, :w] - lo_) / max(hi_ - lo_, 1e-6) * 255, 0, 255).astype(np.uint8)
    D = tissue_diameter(img0) or D0
    # resample eyes far smaller than any example (low-resolution acquisitions), or all with --resample
    f = D0 / D if ("--resample" in sys.argv or D < 0.6 * DMIN) else 1.0
    img = np.array(Image.fromarray(img0).resize((max(32, round(w * f)), max(32, round(h * f))), Image.LANCZOS)) if abs(f - 1) > 0.1 else img0
    ps = []
    for k in range(4):
        for fl in (False, True):
            a = np.rot90(img, k); a = a[:, ::-1] if fl else a
            q = finetune.predict(net, np.ascontiguousarray(a)[None], 0)[1]; q = q[:, ::-1] if fl else q
            ps.append(np.rot90(q, -k))
    m = np.mean(ps, 0) >= 0.5
    if img.shape != img0.shape:
        m = np.array(Image.fromarray(m.astype(np.uint8)).resize((w, h), Image.NEAREST)) > 0
    L, n = ndimage.label(m)
    if not n:
        notes[key] = "no cornea found"; continue
    m = ndimage.binary_fill_holes(L == (np.argmax(ndimage.sum(m, L, range(1, n + 1))) + 1))
    # tissue deeper than the widest peripheral band of the examples (130 px at 1/16) is always cornea: fills
    # inward cuts where a dark cornea has no vessels
    lab_i = np.asarray(labels[i, :h, :w]) == 1 if labels is not None else None
    if lab_i is not None and lab_i.any():
        L, n = ndimage.label(lab_i)
        m = ndimage.binary_fill_holes(L == (np.argmax(ndimage.sum(lab_i, L, range(1, n + 1))) + 1))
        source[key] = "example"
    else:
        source[key] = "model"
    tis = ndimage.binary_fill_holes(ndimage.binary_opening(ndimage.gaussian_filter(img0.astype(float), 2) > 4, iterations=2))
    if source[key] == "model":
        m |= ndimage.distance_transform_edt(tis) > DEEP
        # fill notches cut into the cornea (inside the tissue); radial cuts are background and stay open
        disk = np.hypot(*np.mgrid[-10:11, -10:11]) <= 10
        m = ndimage.binary_closing(np.pad(m, 12), structure=disk)[12:-12, 12:-12] & tis | m
        m = ndimage.binary_opening(m, structure=np.hypot(*np.mgrid[-3:4, -3:4]) <= 3)
    L, n = ndimage.label(m)
    m = ndimage.binary_fill_holes(L == (np.argmax(ndimage.sum(m, L, range(1, n + 1))) + 1))
    cy, cx = ndimage.center_of_mass(m)
    yy, xx = np.nonzero(find_boundaries(m))
    r = np.hypot(yy - cy, xx - cx); th = np.arctan2(yy - cy, xx - cx)
    b = np.digitize(th, np.linspace(-np.pi, np.pi, 181))
    rmax = np.array([r[b == v].max() for v in np.unique(b)])
    R = np.median(rmax[rmax >= np.percentile(rmax, 40)])
    Y, X = np.mgrid[:h, :w]
    clipped = m & (np.hypot(Y - cy, X - cx) <= CLIP * R)
    if source[key] == "example":
        pass
    elif clipped.sum() >= 0.85 * m.sum():  # a large cut means the centre/radius estimate failed: skip the clip
        m = clipped
    else:
        notes[key] = "radius clip skipped"
    if source[key] == "model":
        # radial cuts are background open to the outside: remove every dark pixel connected to the image border
        # (the notch closing above can bridge the narrow inner tip of a cut)
        g = ndimage.gaussian_filter(img0.astype(float), 1)
        bgl, nb = ndimage.label(g <= max(BG, 0.4 * np.median(g[m])))  # relative: cut gaps can glow
        edge = np.unique(np.concatenate([bgl[0], bgl[-1], bgl[:, 0], bgl[:, -1]]))
        m &= ~np.isin(bgl, edge[edge > 0])
        m = ndimage.binary_opening(m, iterations=1)
    L, n = ndimage.label(m)
    m = L == (np.argmax(ndimage.sum(m, L, range(1, n + 1))) + 1)
    c = approximate_polygon(max(find_contours(np.pad(m, 1).astype(float), 0.5), key=len) - 1, tolerance=1.0)
    poly = [[float(x), float(y)] for y, x in c[:-1]]
    pm = Image.new("L", (w, h), 0); ImageDraw.Draw(pm).polygon([tuple(p) for p in poly], fill=1)
    masks[i, :h, :w] = np.array(pm)
    polys[key] = poly
    if i % 50 == 0:
        print(i, key, len(poly), "points, resample", round(f, 2), flush=True)
OUTN = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("out=")), "auto")
np.save(W / f"{OUTN}_masks_x4.npy", masks)
json.dump({"polygons": polys, "notes": notes, "source": source, "scale_to_full": 16}, open(W / f"{OUTN}_polygons_x4.json", "w"))
print(len(polys), "polygons; notes:", notes)
