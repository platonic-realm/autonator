"""Rasterise 1/16-scale polygons (<name>_polygons_x4.json) into a 1/8-scale label stack, skipping planes given.
cornea_polys_to_x2.py <name> <out npy> <skip planes comma-separated>"""
import json, sys
import numpy as np
from PIL import Image, ImageDraw
from autonator_lab import paths
W = paths.CORNEA_WORK
m2 = json.load(open(W / "stack_x2.json")); P = json.load(open(W / f"{sys.argv[1]}_polygons_x4.json"))["polygons"]
skip = {int(v) for v in sys.argv[3].split(",") if v}
H, Wd = m2["canvas"]; out = np.zeros((len(m2["planes"]), H, Wd), np.uint8)
for i, k in enumerate(m2["planes"]):
    if i in skip or k not in P:
        continue
    im = Image.new("L", (Wd, H), 0); ImageDraw.Draw(im).polygon([(x * 2 + .5, y * 2 + .5) for x, y in P[k]], fill=1)
    out[i] = np.array(im)
np.save(sys.argv[2], out); print("planes", int((out.reshape(len(out), -1).max(1) > 0).sum()))
