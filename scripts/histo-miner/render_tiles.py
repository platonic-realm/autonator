"""Render NucSeg-format annotation tiles with class-coloured outlines: render_tiles.py <tile dir> <out png> <tile,tile,...>"""
import sys
from pathlib import Path
import numpy as np
from skimage.segmentation import find_boundaries
from autonator_lab.histo_miner import data, viz
from autonator_lab.histo_miner.nuclei import COLORS

d, out, names = Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(",")
P = {p.name: p for p in data.patches()}; tiles, titles = [], []
for n in names:
    p = P[n]; im = p.image(); inst = np.load(d / p.split / "InstanceMaps" / f"{n}.npy"); cm = np.load(d / p.split / "ClassMaps" / f"{n}.npy")
    o = im.copy(); b = find_boundaries(inst, mode="inner")
    for c, col in COLORS.items(): o[b & (cm == c)] = col
    tiles += [im, o]; titles += [f"{n} {p.magnification}", f"n={inst.max()}"]
viz.sheet(tiles, titles, cols=4, scale=2).save(out)
