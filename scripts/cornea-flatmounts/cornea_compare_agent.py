"""Side-by-side review of agent-drawn eyes: left the current (agent) polygon, right the model-only polygon, both on the
eye at 1/4 scale, 2 eyes per sheet. cornea_compare_agent.py <out dir>"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from autonator_lab import paths
W = paths.CORNEA_WORK; out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
cur = json.load(open(W / "auto_polygons_x4.json")); mod = json.load(open(W / "modelonly_polygons_x4.json"))
user = np.load(W / "stack_x4_examples.npy", mmap_mode="r"); m16 = json.load(open(W / "stack_x4.json"))
F = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
keys = [k for k, v in cur["source"].items() if v == "example" and not (np.asarray(user[m16["planes"].index(k)]) == 1).any()]
print(len(keys), "agent-drawn eyes", flush=True)
def panel(k, poly, title):
    img = np.array(Image.open(W / "images" / f"{k}.png")); h16, w16 = m16["shapes"][k]; f = img.shape[0] / h16
    im = Image.fromarray(img).convert("RGB"); d = ImageDraw.Draw(im)
    pts = [((x + .5) * f, (y + .5) * f) for x, y in poly]; d.line(pts + [pts[0]], fill=(0, 220, 255), width=6)
    im.thumbnail((620, 620)); c = Image.new("RGB", (630, 660), "white"); c.paste(im, (0, 34)); ImageDraw.Draw(c).text((6, 4), title, fill="black", font=F)
    return c
for s in range(0, len(keys), 2):
    sheet = Image.new("RGB", (4 * 640, 670), "white")
    for j, k in enumerate(keys[s:s + 2]):
        i = m16["planes"].index(k)
        sheet.paste(panel(k, cur["polygons"][k], f"{i} A: agent"), (j * 1280, 0))
        sheet.paste(panel(k, mod["polygons"][k], f"{i} M: model"), (j * 1280 + 640, 0))
    sheet.save(out / f"cmp_{s // 2:02d}.jpg", quality=85)
json.dump(keys, open(out / "keys.json", "w"))
