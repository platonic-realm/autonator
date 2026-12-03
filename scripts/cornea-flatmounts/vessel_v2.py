"""Vessels v2, fewer false positives: retrain with more background tiles (p_labelled 0.3) and longer; predict with
threshold THR; keep vessels only inside the cornea polygon dilated by 4% of its size (the user's labels cover the
cornea); drop components < MINC px (half scale). Held-out: Dice, precision, recall, centre-line F1, before and
after the cornea restriction. Then all C0001 images: masks (RGBA like ground_trues) + overlays.
vessel_v2.py <out dir>"""
import json, sys
from pathlib import Path
import numpy as np, tifffile
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.morphology import skeletonize
from autonator import finetune
from autonator_lab import paths
Image.MAX_IMAGE_PIXELS = None
D = paths.CORNEA_DATA; W = D / "work"
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); F = 2; THR = 0.6; MINC = 150
idx = json.load(open(W / "index.json"))["eyes"]; auto = json.load(open(W / "auto_polygons_x4.json")); m16 = json.load(open(W / "stack_x4.json"))
eye_of = {}
for k, e in idx.items():
    for rel in e["channels"].values():
        eye_of[Path(rel).stem] = k


def cornea_mask(stem, shape):
    k = eye_of.get(stem)
    if k is None or k not in auto["polygons"]:
        return None
    h16, w16 = m16["shapes"][k]; fy, fx = shape[0] / h16, shape[1] / w16
    im = Image.new("L", (shape[1], shape[0]), 0)
    ImageDraw.Draw(im).polygon([((x + .5) * fx, (y + .5) * fy) for x, y in auto["polygons"][k]], fill=1)
    m = np.array(im) > 0
    r = max(3, int(0.04 * np.sqrt(m.sum())))
    return ndimage.binary_dilation(m, iterations=r)


def gray(p):
    a = tifffile.imread(p) if p.suffix == ".tif" else np.array(Image.open(p))
    a = (a[..., :3].max(-1) if a.ndim == 3 else a).astype(np.float32)
    a = a[: a.shape[0] // F * F, : a.shape[1] // F * F].reshape(a.shape[0] // F, F, a.shape[1] // F, F).mean((1, 3))
    lo, hi = np.percentile(a, [0.5, 99.8]); return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)


def label(p):
    g = np.array(Image.open(p)); g = (g[..., 0] if g.ndim == 3 else g) > 127
    return g[: g.shape[0] // F * F, : g.shape[1] // F * F].reshape(g.shape[0] // F, F, g.shape[1] // F, F).mean((1, 3)) >= 0.5


def clean(pr, stem):
    cm = cornea_mask(stem, pr.shape)
    if cm is not None:
        pr = pr & cm
    lab, k = ndimage.label(pr)
    if k:
        sz = ndimage.sum(pr, lab, range(1, k + 1)); pr = np.isin(lab, [i + 1 for i, v in enumerate(sz) if v >= MINC])
    return pr


def scores(pr, g):
    tp = (pr & g).sum(); p = tp / max(pr.sum(), 1); r = tp / max(g.sum(), 1)
    sp, sg = skeletonize(pr), skeletonize(g)
    cp = (sp & (ndimage.distance_transform_edt(~sg) <= 2)).sum() / max(sp.sum(), 1)
    cr = (sg & (ndimage.distance_transform_edt(~sp) <= 2)).sum() / max(sg.sum(), 1)
    return [2 * p * r / max(p + r, 1e-9), p, r, 2 * cp * cr / max(cp + cr, 1e-9), cp, cr]


pairs = sorted({(q.parent.parent.name, q.name) for q in (D / "Dataset").glob("*/ground_trues/*.png") if (q.parent.parent / "images" / q.name).exists()})
hold = [x for x in pairs if x[0] == "val"][:5]
items = []
for s, n in pairs:
    if (s, n) in hold:
        continue
    im = gray(D / "Dataset" / s / "images" / n); g = label(D / "Dataset" / s / "ground_trues" / n)
    items.append((im[None], g[None].astype(np.int64), np.ones_like(g)[None]))
net, rec = finetune.train(items, 2, kind="unet", d=0, steps=12000, batch=6, p_labelled=0.3,
                          log=lambda s_, r: print(s_, r["loss"][-1], flush=True))
finetune.save(net, out / "vessel_unet_v2.pt", {"held_out": hold})
old, _ = finetune.load(paths.VESSEL_V1_MODEL)
res = {}
for s, n in hold:
    im = gray(D / "Dataset" / s / "images" / n); g = label(D / "Dataset" / s / "ground_trues" / n); stem = Path(n).stem
    po = finetune.predict(old, im[None], 0)[1]; pn = finetune.predict(net, im[None], 0)[1]
    for name, pr in (("v1 raw", po >= 0.5), ("v1 + cornea + specks", clean(po >= 0.5, stem)),
                     ("v2 raw", pn >= THR), ("v2 + cornea + specks", clean(pn >= THR, stem))):
        res.setdefault(name, []).append(scores(pr, g))
for k, v in res.items():
    print(k, "Dice %.3f prec %.3f rec %.3f | centre-line F1 %.3f prec %.3f rec %.3f" % tuple(np.mean(v, 0)), flush=True)
json.dump({k: np.mean(v, 0).tolist() for k, v in res.items()}, open(out / "eval.json", "w"), indent=1)
# apply to all
srcs = sorted((D / "Mathilde-Flatmounts").rglob("*_C0001*.tif")) + sorted((D / "Dataset").glob("*/images/*.png"))
seen = set(); f18 = ImageFont.truetype("DejaVuSans.ttf", 18)
for p in srcs:
    if p.stem in seen:
        continue
    seen.add(p.stem)
    s = gray(p); pr = clean(finetune.predict(net, s[None], 0)[1] >= THR, p.stem)
    H, Wd = (tifffile.imread(p) if p.suffix == ".tif" else np.array(Image.open(p))).shape[:2]
    full = np.zeros((H, Wd), bool); full[: H // F * F, : Wd // F * F] = np.kron(pr, np.ones((F, F), bool))
    rel = p.relative_to(D); folder = out / "masks" / rel.parts[0]; folder.mkdir(parents=True, exist_ok=True)
    rgba = np.zeros((H, Wd, 4), np.uint8); rgba[full] = 255; rgba[..., 3] = 255
    Image.fromarray(rgba).save(folder / (p.stem + ".png"))
    q = s[::2, ::2]; mm = pr[::2, ::2]; rgb = np.repeat(q[..., None], 3, -1)
    rgb[mm] = (rgb[mm] * 0.45 + np.array((255, 0, 255)) * 0.55).astype(np.uint8)
    im = Image.fromarray(rgb); im.thumbnail((1400, 1400)); c = Image.new("RGB", (im.width, im.height + 34), "white"); c.paste(im, (0, 34))
    d = ImageDraw.Draw(c); d.text((8, 7), p.stem, fill="black", font=f18); x = 16 + d.textlength(p.stem, font=f18)
    d.rectangle([x, 9, x + 20, 25], fill=(255, 0, 255), outline="black"); d.text((x + 26, 7), "blood vessels (automatic, v2)", fill="black", font=f18)
    (out / "overlays").mkdir(exist_ok=True); c.save(out / "overlays" / (p.stem + ".png"))
print(len(seen), "images done", flush=True)
