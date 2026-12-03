"""Show examples of the stack with their masks (yellow outline), by source. cornea_show_examples.py <out jpg>"""
import json, sys
import numpy as np, zarr
from PIL import Image
from scipy import ndimage
from skimage.segmentation import find_boundaries
from autonator_lab import paths
W = paths.CORNEA_WORK
meta = json.load(open(W / "stack_x4.json")); st = zarr.open_array(str(W / "stack_x4.zarr"), mode="r")
lab = np.load(W / "stack_x4_examples.npy", mmap_mode="r")
idx = json.load(open(W / "index.json"))
src = {}
for e in idx["examples"]:
    src.setdefault(e["key"], set()).add(e["source"])
tiles = []
for i in meta["with_example"]:
    k = meta["planes"][i]; h, w = meta["shapes"][k]
    img = np.asarray(st[i, :h, :w]); g = np.asarray(lab[i, :h, :w]) == 1
    rgb = np.repeat(img[..., None], 3, -1); rgb[ndimage.binary_dilation(find_boundaries(g), iterations=2)] = (255, 220, 0)
    t = Image.fromarray(rgb); t.thumbnail((300, 300))
    from PIL import ImageDraw; ImageDraw.Draw(t).text((3, 3), f"{i} {'/'.join(sorted(src.get(k, [])))} {meta['planes'][i].split('__')[0][:10]}", fill=(255, 60, 60))
    tiles.append(t)
cols = 8; sheet = Image.new("RGB", (cols * 305, ((len(tiles) + cols - 1) // cols) * 305), "black")
for n, t in enumerate(tiles):
    sheet.paste(t, ((n % cols) * 305, (n // cols) * 305))
sheet.save(sys.argv[1], quality=85)
