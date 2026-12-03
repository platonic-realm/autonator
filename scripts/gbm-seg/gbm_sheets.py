"""Review sheets for the GBM slices: 2 x 2 panels at half resolution (1024 each): nephrin, collagen IV, WGA (each
grey, contrast-stretched) and the RGB composite with the current GBM outline (yellow); plane number and a 100-px grid
(labels in full-resolution pixels). gbm_sheets.py <work dir> <labels npy> <out dir> [planes]"""
import json, sys
from pathlib import Path
import numpy as np, zarr
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
W = Path(sys.argv[1]); lab = np.load(sys.argv[2], mmap_mode="r"); out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
img = zarr.open_array(str(W / "slices.zarr"), mode="r"); idx = json.load(open(W / "index.json"))
planes = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else range(len(idx))
F = ImageFont.truetype("DejaVuSans-Bold.ttf", 28); f = ImageFont.truetype("DejaVuSans.ttf", 14)
def st(c):
    lo, hi = np.percentile(c, [1, 99.7]); return np.clip((c.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
names = ["nephrin (podocyte slit diaphragm)", "collagen IV (basement membrane)", "WGA (glycocalyx)", "composite + GBM (yellow)"]
for i in planes:
    pl = np.asarray(img[i]); ch = [st(pl[c]) for c in range(3)]
    rgb = np.stack(ch, -1); m = np.asarray(lab[i]) > 0
    b = ndimage.binary_dilation(m & ~ndimage.binary_erosion(m), iterations=1); comp = rgb.copy(); comp[b] = (255, 255, 0)
    panels = [np.repeat(c[..., None], 3, -1) for c in ch] + [comp]
    sheet = Image.new("RGB", (2 * 1024 + 10, 2 * 1024 + 50), "white")
    for k, p_ in enumerate(panels):
        t = Image.fromarray(p_).resize((1024, 1024), Image.BILINEAR); d = ImageDraw.Draw(t)
        for v in range(0, 2048, 200):
            d.line([(v / 2, 0), (v / 2, 1024)], fill=(90, 90, 0)); d.line([(0, v / 2), (1024, v / 2)], fill=(90, 90, 0))
            d.text((v / 2 + 2, 2), str(v), fill=(255, 255, 0), font=f); d.text((2, v / 2 + 2), str(v), fill=(255, 255, 0), font=f)
        d.text((8, 990), names[k], fill=(255, 255, 255), font=f)
        sheet.paste(t, ((k % 2) * 1034, 50 + (k // 2) * 1034))
    ImageDraw.Draw(sheet).text((8, 8), f"plane {i}  {Path(idx[i]['file']).name[:70]}  z={idx[i]['z']}", fill="black", font=F)
    sheet.save(out / f"gbm_{i:03d}.jpg", quality=88)
print(len(list(planes)))
