"""Overview sheet of automatic cornea polygons (cyan) on random eyes. cornea_overview.py <out jpg> <n> <seed> [folder filter]"""
import json, sys
import numpy as np, zarr
from PIL import Image, ImageDraw
from autonator_lab import paths
W = paths.CORNEA_WORK
meta = json.load(open(W / "stack_x4.json")); st = zarr.open_array(str(W / "stack_x4.zarr"), mode="r")
auto = json.load(open(W / "auto_polygons_x4.json"))["polygons"]
flt = sys.argv[4] if len(sys.argv) > 4 else ""
if flt.startswith("planes="):
    keys = [meta["planes"][int(v)] for v in flt[7:].split(",")]; pick = list(range(len(keys)))
else:
    keys = [k for k in meta["planes"] if flt in k]
    rng = np.random.default_rng(int(sys.argv[3])); pick = sorted(rng.choice(len(keys), size=min(int(sys.argv[2]), len(keys)), replace=False))
tiles = []
for j in pick:
    k = keys[j]; i = meta["planes"].index(k); h, w = meta["shapes"][k]
    t = Image.fromarray(np.asarray(st[i, :h, :w])).convert("RGB"); d = ImageDraw.Draw(t)
    p = [tuple(q) for q in auto.get(k, [])]
    if p:
        d.line(p + [p[0]], fill=(0, 220, 255), width=3)
    d.text((3, 3), f"{i}", fill=(255, 80, 80), font_size=40); t.thumbnail((300, 300)); tiles.append(t)
cols = 8; sheet = Image.new("RGB", (cols * 305, ((len(tiles) + cols - 1) // cols) * 305), "black")
for n, t in enumerate(tiles):
    sheet.paste(t, ((n % cols) * 305, (n // cols) * 305))
sheet.save(sys.argv[1], quality=85)
