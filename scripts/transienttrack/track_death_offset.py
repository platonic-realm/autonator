"""For each human death, the nearest of my deaths in space (<= 60 px, any time): frame difference (mine - human).
track_death_offset.py <linked> <human dir> <video>..."""
import sys
from pathlib import Path
import numpy as np
sys.argv_ = sys.argv; sys.path.insert(0, str(Path(__file__).parent))
import importlib.util
spec = importlib.util.spec_from_file_location("tc", str(Path(__file__).parent / "track_compare.py"))
src = open(spec.origin).read().split("def match")[0]
g = {}; exec(src.replace("lk, hd = Path(sys.argv[1]), Path(sys.argv[2])", "lk, hd = Path(sys.argv[1]), Path(sys.argv[2])"), g)
for v in sys.argv[3:]:
    (_, mx), (_, hx) = g["events_mine"](v), g["events_human"](v)
    diffs = []
    for h in hx:
        c = [(m[0] - h[0], np.hypot(m[1] - h[1], m[2] - h[2])) for m in mx]
        c = [x for x in c if x[1] <= 60]
        diffs.append(min(c, key=lambda x: abs(x[0]))[0] if c else None)
    found = [d for d in diffs if d is not None]
    print(v, "human deaths", len(hx), "with mine nearby", len(found), "frame diff median", np.median(found) if found else None, "all:", sorted(found))
