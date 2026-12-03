"""Render tiles with class-coloured outlines for agent QA: render_nuclei.py <labels dir> <out dir> <n tiles> <seed> [key]
labels dir holds <slide>_<region>.npz with 'lab' (region label map) and 'cls' (class per label id, index = id)."""
import sys
from pathlib import Path
import numpy as np
from autonator_lab.histo_miner import regions, viz
from autonator_lab.histo_miner.nuclei import COLORS, cut_tiles

src, out, n, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
key = sys.argv[5] if len(sys.argv) > 5 else "lab"
out.mkdir(parents=True, exist_ok=True)
regs = regions.all_regions()
items = []
for (s, r), reg in sorted(regs.items()):
    z = np.load(src / f"{s}_{r}.npz")
    lab, cls = z[key], z["cls"]
    for p, inst, cm in cut_tiles(lab, {i: int(cls[i]) for i in range(1, len(cls))}, reg["layout"], reg["patches"]):
        items.append((p, inst, cm))
rng = np.random.default_rng(seed)
names = sys.argv[6].split(",") if len(sys.argv) > 6 else None
if names:
    pick = [i for i, it in enumerate(items) if it[0].name in names]
else:
    pick = rng.choice(len(items), min(n, len(items)), replace=False)
for sheet_i in range(0, len(pick), 8):
    tiles, titles = [], []
    for j in pick[sheet_i:sheet_i + 8]:
        p, inst, cm = items[j]
        im = p.image()
        # outline coloured by class: build label=class map on boundaries
        from skimage.segmentation import find_boundaries
        o = im.copy(); b = find_boundaries(inst, mode="inner")
        for c, col in COLORS.items():
            o[b & (cm == c)] = col
        tiles += [im, o]; titles += [f"{p.name} {p.magnification}", f"n={inst.max()}"]
    viz.sheet(tiles, titles, cols=4, scale=2).save(out / f"sheet_{sheet_i // 8:02d}.png")
