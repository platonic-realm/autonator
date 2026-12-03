"""Stack the per-eye cornea images (work/images, 1/4 scale) into one zarr volume for the server: plane k = eye k,
each image placed at the top-left of a common canvas (zero padding); the example masks into a label stack
(1 = cornea, 0 = background, 255 = no example for this eye). Writes work/stack.zarr (image), work/stack_examples.npy
and work/stack.json (plane -> eye key, image size). cornea_stack.py <data dir> [extra downsampling]"""
import json
import sys
from pathlib import Path
import numpy as np
import zarr
from PIL import Image

W = Path(sys.argv[1]) / "work"
EXTRA = int(sys.argv[2]) if len(sys.argv) > 2 else 1  # extra downsampling on top of the 1/4 images
SUF = f"_x{EXTRA}" if EXTRA > 1 else ""
idx = json.load(open(W / "index.json"))
keys = sorted(idx["eyes"])
def load(path, nearest=False):
    im = Image.open(path)
    if EXTRA > 1:
        im = im.resize((max(1, im.width // EXTRA), max(1, im.height // EXTRA)), Image.NEAREST if nearest else Image.LANCZOS)
    return np.array(im)


ims = {k: load(W / "images" / f"{k}.png") for k in keys}
H = max(a.shape[0] for a in ims.values()); Wd = max(a.shape[1] for a in ims.values())
z = zarr.open_array(str(W / f"stack{SUF}.zarr"), mode="w", shape=(len(keys), H, Wd), dtype="uint8", chunks=(1, 512, 512))
lab = np.full((len(keys), H, Wd), 0, np.uint8)
has = set()
for i, k in enumerate(keys):
    a = ims[k]; z[i, :a.shape[0], :a.shape[1]] = a
    ex = sorted((W / "examples").glob(f"{k}__*.png"))
    if ex:  # several examples of one eye (channels, sources): use the first labelme polygon, else the dataset mask
        pick = next((e for e in ex if "__poly_" in e.name), ex[0])  # user examples only (examples/ holds no agent labels)
        m = load(pick, nearest=True) > 127
        lab[i, :m.shape[0], :m.shape[1]] = m
        has.add(i)
np.save(W / f"stack{SUF}_examples.npy", lab)
json.dump({"planes": keys, "shapes": {k: list(ims[k].shape) for k in keys}, "with_example": sorted(has),
           "canvas": [H, Wd]}, open(W / f"stack{SUF}.json", "w"), indent=0)
print(len(keys), "planes", (H, Wd), len(has), "with examples")
