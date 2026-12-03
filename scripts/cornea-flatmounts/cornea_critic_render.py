"""Blind critic set for the cornea: n eyes with the user's example polygons and n eyes with automatic polygons
(not example eyes), each rendered as raw | outline (same colour for both), shuffled, no names. Writes
<out>/itemNN.jpg and <out>_key.json. cornea_critic_render.py <out dir> <n> <seed>"""
import json, random, sys
from pathlib import Path
import numpy as np, zarr
from PIL import Image
from scipy import ndimage
from skimage.segmentation import find_boundaries
from autonator_lab import paths
W = paths.CORNEA_WORK
meta = json.load(open(W / "stack_x4.json")); st = zarr.open_array(str(W / "stack_x4.zarr"), mode="r")
user = np.load(W / "stack_x4_examples.npy", mmap_mode="r")      # the user's examples only
auto = np.load(W / "auto_masks_x4.npy", mmap_mode="r")
allex = np.load(W / "stack_x4_examples_v3.npy", mmap_mode="r")  # user's + agent's examples (excluded from auto set)
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); n = int(sys.argv[2]); rng = random.Random(int(sys.argv[3]))
ue = [i for i in meta["with_example"]]
ae = [i for i in range(len(meta["planes"])) if not (np.asarray(allex[i]) == 1).any()]
items = [("user", i) for i in rng.sample(ue, n)] + [("auto", i) for i in rng.sample(ae, n)]
rng.shuffle(items)
key = {}
for k, (who, i) in enumerate(items, 1):
    h, w = meta["shapes"][meta["planes"][i]]
    full = np.asarray(st[i]).astype(np.float32); lo, hi = np.percentile(full, [0.5, 99.5])
    img = np.clip((full[:h, :w] - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    m = (np.asarray(user[i]) if who == "user" else np.asarray(auto[i]))[:h, :w] > 0
    rgb = np.repeat(img[..., None], 3, -1); ov = rgb.copy()
    ov[ndimage.binary_dilation(find_boundaries(m), iterations=2)] = (255, 0, 255)
    pair = np.concatenate([rgb, np.full((h, 12, 3), 255, np.uint8), ov], 1)
    im = Image.fromarray(pair); im = im.resize((im.width * 2, im.height * 2)) if im.height < 400 else im
    im.save(out / f"item{k:02d}.jpg", quality=90)
    key[k] = [who, meta["planes"][i]]
json.dump(key, open(str(out) + "_key.json", "w"), indent=0)
print(len(items), "items")
