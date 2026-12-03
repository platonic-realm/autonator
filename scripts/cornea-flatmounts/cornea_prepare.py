"""Prepare the cornea data for the server: one image per eye (channels of one eye combined: each channel
contrast-stretched, then the maximum), downsampled by 4, as PNG; and the example cornea masks at the same scale
(LabelMe polygons from example_fur_Arash, and the masks in Dataset/*/cornea). Writes work/index.json.
cornea_prepare.py <data dir>"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw

D = Path(sys.argv[1]); W = D / "work"
for sub in ("images", "examples"):
    (W / sub).mkdir(parents=True, exist_ok=True)
F = 4
Image.MAX_IMAGE_PIXELS = None


def eye_of(name):  # "<eye>_C000k" or "<eye>Ly.vsi"
    m = re.match(r"(.+)_C000(\d)(-\d+)?$", name)
    return (m.group(1) + (m.group(3) or ""), int(m.group(2))) if m else (name, 1)


def stretch(a):
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, [1, 99.7])
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)


groups = defaultdict(dict)
for p in sorted((D / "Mathilde-Flatmounts").rglob("*.tif")) + sorted((D / "Mathilde-Naive-Flatmount-Corneas").glob("*.tif")):
    eye, ch = eye_of(p.stem.replace(".vsi", ""))
    groups[(p.parent.name, eye)][ch] = p
# eyes that appear only in the nnU-Net Dataset (PNG images with cornea masks)
known = {e for _, e in groups}
for p in sorted((D / "Dataset").glob("*/images/*.png")):
    eye, ch = eye_of(p.stem)
    if eye not in known:
        groups[("Dataset", eye)][ch] = p
index = {}
for (folder, eye), chans in sorted(groups.items()):
    arrs = [tifffile.imread(p) if p.suffix == ".tif" else np.array(Image.open(p)) for p in chans.values()]
    shapes = {a.shape[:2] for a in arrs}
    if len(shapes) > 1:
        print("channel shapes differ", folder, eye, shapes, flush=True)
    # RGB(A) PNGs: the alpha channel is constant, keep only the colour channels
    a = np.max([stretch(x if x.ndim == 2 else x[..., :3].max(-1)) for x in arrs if x.shape[:2] == arrs[0].shape[:2]], 0)
    H, Wd = a.shape
    small = np.array(Image.fromarray((a * 255).astype(np.uint8)).resize((Wd // F, H // F), Image.LANCZOS))
    key = f"{folder}__{eye}".replace("&", "and").replace(" ", "_")
    Image.fromarray(small).save(W / "images" / f"{key}.png")
    index[key] = {"folder": folder, "eye": eye, "channels": {str(k): str(v.relative_to(D)) for k, v in chans.items()},
                  "full_shape": [H, Wd], "scale": F}
print(len(index), "eyes", flush=True)
# examples: LabelMe polygons
ex = []
for j in sorted((D / "example_fur_Arash" / "annotation").glob("*.json")):
    a = json.load(open(j))
    eye, ch = eye_of(j.stem)
    key = next((k for k, v in index.items() if v["eye"] == eye), None)
    if key is None:
        print("example without image", j.stem, flush=True); continue
    H, Wd = index[key]["full_shape"]
    m = Image.new("L", (Wd // F, H // F), 0)
    for s in a["shapes"]:
        ImageDraw.Draw(m).polygon([(x / F, y / F) for x, y in s["points"]], fill=255)
    m.save(W / "examples" / f"{key}__poly_C{ch}.png")
    ex.append({"key": key, "source": "labelme", "file": j.name, "channel": ch, "n_points": len(a["shapes"][0]["points"])})
# examples: Dataset masks (full resolution PNG, names like the C0001 images)
for p in sorted((D / "Dataset").glob("*/cornea/*.png")):
    eye, ch = eye_of(p.stem)
    key = next((k for k, v in index.items() if v["eye"] == eye), None)
    if key is None:
        print("dataset mask without image", p.stem, flush=True); continue
    if any(e["key"] == key and e["source"] == "dataset" for e in ex):
        continue
    m = np.array(Image.open(p).convert("L")) > 127
    H, Wd = index[key]["full_shape"]
    if m.shape != (H, Wd):
        print("mask shape differs", p.stem, m.shape, (H, Wd), flush=True)
    Image.fromarray((m * 255).astype(np.uint8)).resize((Wd // F, H // F), Image.NEAREST).save(W / "examples" / f"{key}__mask_{p.parent.parent.name}.png")
    ex.append({"key": key, "source": "dataset", "file": str(p.relative_to(D)), "channel": ch})
json.dump({"eyes": index, "examples": ex}, open(W / "index.json", "w"), indent=1)
print(len(ex), "examples on", len({e["key"] for e in ex}), "eyes", flush=True)
