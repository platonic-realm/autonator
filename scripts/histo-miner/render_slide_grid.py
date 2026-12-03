"""Slide thumbnails with a percent grid, for the agent to place SAM prompts.
render_slide_grid.py <out dir> [mask dir or -] [slides or -] [prompts json]
With a mask dir (<name>.npz holding 'objects': int label map), the objects are outlined and numbered;
with a prompts json, the boxes (dashed) and points (positive green, negative red) are drawn too."""
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.segmentation import find_boundaries
from skimage.transform import resize
from autonator_lab.histo_miner import data, tumseg

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
mdir = Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "-" else None
only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 and sys.argv[3] != "-" else None
prompts = {p["slide"]: p for p in json.load(open(sys.argv[4]))} if len(sys.argv) > 4 else {}
font = ImageFont.truetype("DejaVuSans.ttf", 12); bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
M = 34  # margin for axis labels
for name, path in data.slides():
    if only and name not in only:
        continue
    img = tumseg.load(path); H, W = img.shape[:2]
    f = 1500 / max(H, W); h, w = round(H * f), round(W * f)
    s = np.array(Image.fromarray(img).resize((w, h), Image.LANCZOS))
    objs = None
    if mdir is not None and (mdir / f"{name}.npz").exists():
        objs = resize(np.load(mdir / f"{name}.npz")["objects"], (h, w), order=0, preserve_range=True).astype(int)
        b = find_boundaries(objs, mode="inner"); b = b | np.roll(b, 1, 0) | np.roll(b, 1, 1)
        s[b] = (0, 160, 0)
    canvas = Image.new("RGB", (w + 2 * M, h + 2 * M), "white"); canvas.paste(Image.fromarray(s), (M, M))
    d = ImageDraw.Draw(canvas, "RGBA")
    for p in range(0, 101, 5):
        x = M + p / 100 * w; y = M + p / 100 * h
        major = p % 10 == 0
        col = (0, 0, 0, 90) if major else (0, 0, 0, 40)
        d.line([(x, M), (x, M + h)], fill=col, width=1); d.line([(M, y), (M + w, y)], fill=col, width=1)
        if major:
            d.text((x - 8, 4), str(p), fill="black", font=font); d.text((x - 8, M + h + 6), str(p), fill="black", font=font)
            d.text((2, y - 7), str(p), fill="black", font=font); d.text((M + w + 4, y - 7), str(p), fill="black", font=font)
    if objs is not None:
        for i in range(1, objs.max() + 1):
            if not (objs == i).any():
                continue
            cy, cx = ndimage.center_of_mass(objs == i)
            d.rectangle([M + cx - 4, M + cy - 9, M + cx + 22, M + cy + 9], fill=(255, 255, 255, 210))
            d.text((M + cx - 2, M + cy - 9), str(i), fill=(0, 120, 0), font=bold)
    for o in prompts.get(name, {}).get("objects", []) if prompts.get(name, {}).get("tumour_present", False) else []:
        x0, y0, x1, y1 = o["box"]
        d.rectangle([M + x0 / 100 * w, M + y0 / 100 * h, M + x1 / 100 * w, M + y1 / 100 * h], outline=(0, 90, 255, 200), width=1)
        for pts, col in ((o.get("pos", []), (0, 170, 0, 255)), (o.get("neg", []), (220, 0, 0, 255))):
            for x, y in pts:
                X, Y = M + x / 100 * w, M + y / 100 * h
                d.ellipse([X - 5, Y - 5, X + 5, Y + 5], fill=col, outline=(255, 255, 255, 255))
    canvas.save(out / f"{name}.jpg", quality=88)
print("ok")
