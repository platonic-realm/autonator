"""Human divisions: is there a candidate (any decision) within 4 frames and 60 px? track_cand_cover.py <linked> <human dir> <decisions dir> <video>..."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
lk, hd, dd = map(Path, sys.argv[1:4]); tot = {"human": 0, "no_cand": 0, "rejected": 0, "accepted": 0}
for v in sys.argv[4:]:
    c = json.load(open(lk / v / "division_candidates.json")); dec = json.load(open(dd / f"{v}_divisions.json"))
    h = pd.read_pickle(hd / f"{v}.pkl"); dv = h.dropna(subset=["time_of_division"]); dv = dv[dv.time_step == dv.time_of_division]
    miss = []
    for a in dv.itertuples():
        x, y = a.cx * 1024, a.cy * 1024; tot["human"] += 1
        near = [k for k in c if abs(k["mother_end"] - a.time_step) <= 4 and np.hypot(k["pos"][0] - x, k["pos"][1] - y) <= 60]
        if not near:
            tot["no_cand"] += 1; miss.append((int(a.time_step), int(x), int(y)))
        elif any(dec.get(k["key"]) for k in near):
            tot["accepted"] += 1
        else:
            tot["rejected"] += 1
    print(v, "no candidate:", miss[:6], flush=True)
print(tot)
