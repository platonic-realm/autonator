"""Rasterise the naive polygons (1/8 scale, polygons_x2.json) into a 1/8 label stack (naive planes only) for import
into the cornea8 task. cornea_naive_load.py <polygons json> <out npy>"""
import json, sys
import numpy as np
from PIL import Image, ImageDraw
from autonator_lab import paths
W = paths.CORNEA_WORK
m2 = json.load(open(W / "stack_x2.json")); P = json.load(open(sys.argv[1]))
H, Wd = m2["canvas"]; out = np.zeros((len(m2["planes"]), H, Wd), np.uint8)
for i, k in enumerate(m2["planes"]):
    if k in P:
        im = Image.new("L", (Wd, H), 0); ImageDraw.Draw(im).polygon([tuple(p) for p in P[k]], fill=1); out[i] = np.array(im)
np.save(sys.argv[2], out); print(len(P), "naive eyes")
