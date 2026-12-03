"""Sheet of slides with the final tumour mask outlined: render_tumour_final.py <mask dir> <out png> <slide,slide,...>"""
import sys
from pathlib import Path
import numpy as np
from skimage.segmentation import find_boundaries
from skimage.transform import resize
from autonator_lab.histo_miner import data, tumseg, viz

mdir, out, names = Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(",")
paths = dict(data.slides()); tiles, titles = [], []
for n in names:
    img = tumseg.load(paths[n]); m = np.load(mdir / f"{n}.npy")
    f = 700 / max(img.shape[:2]); sh = (round(img.shape[0] * f), round(img.shape[1] * f))
    s = resize(img, sh, order=1, preserve_range=True).astype(np.uint8); ms = resize(m, sh, order=0) > 0
    b = find_boundaries(ms, mode="inner"); b = b | np.roll(b, 1, 0) | np.roll(b, 1, 1)
    s[b] = (0, 200, 0)
    canvas = np.full((700, 700, 3), 255, np.uint8); canvas[:sh[0], :sh[1]] = s
    tiles.append(canvas); titles.append(f"{n} tumour {m.mean()*100:.1f}% of image")
viz.sheet(tiles, titles, cols=3).save(out)
