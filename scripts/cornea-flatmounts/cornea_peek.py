"""Overview of the cornea examples: each image downsampled, contrast-stretched, with the example polygon (yellow).
cornea_peek.py <data dir> <out dir>"""
import json
import sys
from pathlib import Path
import numpy as np
import tifffile
from PIL import Image, ImageDraw

d, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
ex = d / "example_fur_Arash"
tiles = []
for j in sorted((ex / "annotation").glob("*.json"))[:12]:
    a = json.load(open(j))
    im = tifffile.imread(ex / (j.stem + ".tif"))
    print(j.stem, im.shape, im.dtype, a["imageHeight"], a["imageWidth"], [s["label"] for s in a["shapes"]], flush=True)
    g = im if im.ndim == 2 else (im[..., :3].mean(-1) if im.shape[-1] <= 4 else im.max(0))
    g = g.astype(np.float32)
    lo, hi = np.percentile(g, [1, 99.5])
    g = np.clip((g - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    f = 600 / max(g.shape)
    pil = Image.fromarray(g).resize((int(g.shape[1] * f), int(g.shape[0] * f))).convert("RGB")
    dr = ImageDraw.Draw(pil)
    for s in a["shapes"]:
        pts = [(x * f, y * f) for x, y in s["points"]]
        dr.line(pts + [pts[0]], fill=(255, 220, 0), width=2)
    dr.text((4, 4), j.stem[:40], fill=(255, 80, 80))
    tiles.append(pil)
W = 4 * 610; H = 3 * 610
sheet = Image.new("RGB", (W, H), "black")
for k, t in enumerate(tiles):
    sheet.paste(t, ((k % 4) * 610, (k // 4) * 610))
sheet.save(out / "examples.jpg", quality=85)
