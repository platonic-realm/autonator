"""All user examples at a readable size, 2 eyes per sheet: left the eye, right the eye with the example outline.
cornea_examples_large.py <out dir>"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.segmentation import find_boundaries
from autonator_lab import paths
W = paths.CORNEA_WORK; out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
m16 = json.load(open(W / "stack_x4.json")); F = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
keys = [m16["planes"][i] for i in m16["with_example"]]
def pair(k):
    img = np.array(Image.open(W / "images" / f"{k}.png")); ex = sorted((W / "examples").glob(f"{k}__*.png"))
    pick = next((e for e in ex if "__poly_" in e.name), ex[0])
    m = np.array(Image.open(pick).resize((img.shape[1], img.shape[0]), Image.NEAREST)) > 127
    rgb = np.repeat(img[..., None], 3, -1); ov = rgb.copy(); ov[ndimage.binary_dilation(find_boundaries(m), iterations=4)] = (255, 220, 0)
    a, b = Image.fromarray(rgb), Image.fromarray(ov); a.thumbnail((620, 620)); b.thumbnail((620, 620))
    c = Image.new("RGB", (1260, 660), "white"); c.paste(a, (0, 34)); c.paste(b, (630, 34))
    ImageDraw.Draw(c).text((6, 4), f"{m16['planes'].index(k)} {k[:60]}", fill="black", font=F); return c
for s in range(0, len(keys), 2):
    sh = Image.new("RGB", (2540, 660), "white")
    for j, k in enumerate(keys[s:s + 2]):
        sh.paste(pair(k), (j * 1280, 0))
    sh.save(out / f"ex_{s // 2:02d}.jpg", quality=85)
print(len(keys))
