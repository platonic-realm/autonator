"""How consistently is the cornea drawn? IoU between two example polygons of the same eye (drawn separately on
different channels), and between a polygon and the Dataset mask of the same eye. cornea_human_iou.py <data dir>"""
import itertools, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
W = Path(sys.argv[1]) / "work"
by = defaultdict(list)
for p in sorted((W / "examples").glob("*.png")):
    by[p.name.split("__")[0] + "__" + p.name.split("__")[1]].append(p)
res = []
for k, ps in by.items():
    for a, b in itertools.combinations(ps, 2):
        x, y = np.array(Image.open(a)) > 127, np.array(Image.open(b)) > 127
        if x.shape != y.shape:
            continue
        res.append((k, a.name.split("__")[-1], b.name.split("__")[-1], (x & y).sum() / max((x | y).sum(), 1)))
for r in res:
    print(r[0][:50], r[1], "vs", r[2], "IoU %.3f" % r[3])
print("pairs", len(res), "mean IoU %.3f" % np.mean([r[3] for r in res]) if res else "")
