"""Which Cellpose setting finds the blurred nuclei: checks given points in frames. track_cp_variants.py <raw>"""
import sys
from pathlib import Path
import numpy as np, tifffile
from skimage.transform import resize
sys.argv += []; raw = Path(sys.argv[1])
import track_cellpose as TC
cases = [("001", 150, [(255, 775)]), ("007", 80, [(700, 785), (770, 380), (955, 450), (890, 480)])]
for name, gamma, cp, half in [("base", .5, -1.5, False), ("cp-3", .5, -3, False), ("half", .5, -1.5, True), ("half cp-3", .5, -3, True)]:
    TC.GAMMA, TC.CELLPROB = gamma, cp
    for v, f, pts in cases:
        img = tifffile.imread(raw / v / "images" / f"{f:03d}.tif")
        if half:
            sm = resize(img, (512, 512, 3), preserve_range=True, anti_aliasing=True).astype(np.float32)
            L = TC.segment([sm])[0]; L = np.kron(L, np.ones((2, 2), np.uint16))
        else:
            L = TC.segment([img])[0]
        print(name, v, f, "objects", len(np.unique(L)) - 1, "hits", [int(L[y, x] > 0) for y, x in pts], flush=True)
