"""Review sheets of all model-made cornea polygons: 32 eyes per sheet (8 x 4), plane number in large type.
cornea_sheets.py <out dir>"""
import json, sys
from pathlib import Path
import numpy as np, zarr
from PIL import Image, ImageDraw
from autonator_lab import paths
W = paths.CORNEA_WORK
meta = json.load(open(W / "stack_x4.json")); st = zarr.open_array(str(W / "stack_x4.zarr"), mode="r")
auto = json.load(open(W / (__import__("os").environ.get("CORNEA_POLY", "auto") + "_polygons_x4.json")))
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
keys = [k for k in meta["planes"] if auto["source"].get(k) == "model"]
for s in range(0, len(keys), 32):
    sheet = Image.new("RGB", (8 * 250, 4 * 250), "black")
    for n, k in enumerate(keys[s:s + 32]):
        i = meta["planes"].index(k); h, w = meta["shapes"][k]
        full = np.asarray(st[i]).astype(np.float32); lo, hi = np.percentile(full, [0.5, 99.5])
        img = np.clip((full[:h, :w] - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        t = Image.fromarray(img).convert("RGB"); d = ImageDraw.Draw(t)
        p = [tuple(q) for q in auto["polygons"][k]]
        d.line(p + [p[0]], fill=(0, 220, 255), width=max(2, w // 150))
        t.thumbnail((245, 245)); d = ImageDraw.Draw(t); d.text((3, 3), str(i), fill=(255, 60, 60), font_size=28)
        sheet.paste(t, ((n % 8) * 250, (n // 8) * 250))
    sheet.save(out / f"sheet_{s // 32:02d}.jpg", quality=85)
print(len(keys), "eyes")
