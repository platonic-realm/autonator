"""Remove black background pockets from cornea polygons: dark regions (same level as the background, judged per
eye) that touch the outline from inside, whether or not they connect to the image border (air bubbles in the
cut notches often cut them off). Changed eyes are re-smoothed (cut edges kept) and rendered before/after.
Optional replacement polygons (full-resolution coordinates) per eye come first.
cornea_trim_dark.py <in polygons name> <out polygons name> <render dir> [eye=replacement.json ...]"""
import json, sys
from pathlib import Path
import numpy as np, zarr
from PIL import Image, ImageDraw
from scipy import ndimage
from autonator_lab import paths
sys.path.insert(0, str(Path(__file__).parent))
_src = (Path(__file__).parent / "cornea_naive_region.py").read_text()
exec(_src[_src.index("def smooth_polygon"):_src.index("planes = list(range")])
W = paths.CORNEA_WORK
F = json.load(open(W / f"{sys.argv[1]}_polygons_x4.json")); out_name, rd = sys.argv[2], Path(sys.argv[3]); rd.mkdir(parents=True, exist_ok=True)
for a in sys.argv[4:]:
    eye, f = a.split("=", 1); F["polygons"][eye] = [[x / F["scale_to_full"], y / F["scale_to_full"]] for x, y in json.load(open(f))]
    F["source"][eye] = "checked"
m2 = json.load(open(W / "stack_x2.json")); st = zarr.open_array(str(W / "stack_x2.zarr"), mode="r")
changed = []
for i, k in enumerate(m2["planes"]):
    if k not in F["polygons"] or F["source"].get(k) == "example":
        continue
    h, w = m2["shapes"][k]
    im = Image.new("L", (w, h), 0); P0 = [(x * 2, y * 2) for x, y in F["polygons"][k]]; ImageDraw.Draw(im).polygon(P0, fill=1)
    m = np.array(im) > 0
    full = np.asarray(st[i]).astype(np.float32)[:h, :w]; lo, hi = np.percentile(full, [0.5, 99.5])
    g1 = ndimage.gaussian_filter(np.clip((full - lo) / max(hi - lo, 1e-6) * 255, 0, 255), 1)
    loose = g1 <= max(4, 0.35 * np.median(g1[m]))
    bgl, _ = ndimage.label(loose); e = np.unique(np.concatenate([bgl[0], bgl[-1], bgl[:, 0], bgl[:, -1]]))
    bc = np.isin(bgl, e[e > 0]) & ~m  # true outside background
    if bc.sum() < 100:
        continue
    bgv = np.median(g1[bc]); sd = 1.4826 * np.median(np.abs(g1[bc] - bgv))
    dark = g1 <= bgv + 3 * max(sd, 0.5)  # as dark as the background itself, not merely dark cornea
    L, n = ndimage.label(dark & m)
    edge = m & ~ndimage.binary_erosion(m, iterations=2)
    touch = np.unique(L[edge & (L > 0)])
    sizes = ndimage.sum(dark & m, L, touch) if len(touch) else []
    rem = np.isin(L, [t for t, s_ in zip(touch, sizes) if 20 <= s_ <= 0.03 * m.sum()])  # pockets are small
    frac = rem.sum() / max(m.sum(), 1)
    if frac < 0.002:
        continue
    mm = ndimage.binary_opening(m & ~rem, iterations=1)
    Ln, nn = ndimage.label(mm); mm = ndimage.binary_fill_holes(Ln == (np.argmax(ndimage.sum(mm, Ln, range(1, nn + 1))) + 1))
    outside = np.isin(bgl, e[e > 0]) | rem
    P, _ = smooth_polygon(mm, outside)
    F["polygons"][k] = [[x / 2, y / 2] for x, y in P]; changed.append((k, round(float(frac), 4)))
    rgb = np.repeat(np.clip(g1, 0, 255).astype(np.uint8)[..., None], 3, -1); o = Image.fromarray(rgb); d = ImageDraw.Draw(o)
    d.line(P0 + [P0[0]], fill=(255, 0, 0), width=2); d.line([tuple(p) for p in P] + [tuple(P[0])], fill=(0, 255, 255), width=2)
    o.thumbnail((900, 900)); o.save(rd / f"{k}.jpg", quality=85)
F.setdefault("notes", {})["trim_dark"] = "black pockets touching the outline removed (cornea_trim_dark.py)"
json.dump(F, open(W / f"{out_name}_polygons_x4.json", "w"))
print(len(changed), "eyes changed"); [print(c) for c in sorted(changed, key=lambda c: -c[1])]
