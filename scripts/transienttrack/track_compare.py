"""Events (divisions, deaths) of my tracks vs the human ones in frames 49-234: matched if within 3 frames and 40 px.
Lists unmatched events of both sides for checking by eye. track_compare.py <linked dir> <human ann dir> <video>..."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
lk, hd = Path(sys.argv[1]), Path(sys.argv[2])
import os; TOL_F, TOL_D = int(os.environ.get("TOL_F", 3)), float(os.environ.get("TOL_D", 40))
def events_mine(v):
    r = pd.DataFrame(json.load(open(lk / v / "annotation_rows.json"))); r["x"] = r.centroid.str[0] * 1024; r["y"] = r.centroid.str[1] * 1024
    dv = r.dropna(subset=["time_of_division"]); dv = dv[dv.time_step == dv.time_of_division]
    de = r.dropna(subset=["time_of_death"]).sort_values("time_step")
    de = de[de.time_step <= de.time_of_death].groupby("cell_id").tail(1)  # last living position at the death
    return [(int(a.time_step), a.x, a.y, a.cell_id) for a in dv.itertuples()], [(int(a.time_of_death), a.x, a.y, a.cell_id) for a in de.itertuples()]
def events_human(v):
    h = pd.read_pickle(hd / f"{v}.pkl"); h["x"] = h.cx * 1024; h["y"] = h.cy * 1024
    dv = h.dropna(subset=["time_of_division"]); dv = dv[dv.time_step == dv.time_of_division]
    de = h.dropna(subset=["time_of_death"]).sort_values("time_step").groupby("cell_id").head(1)
    return [(int(a.time_step), a.x, a.y, a.cell_id) for a in dv.itertuples()], [(int(a.time_of_death), a.x, a.y, a.cell_id) for a in de.itertuples()]
def match(A, B):
    used, m = set(), []
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            if j not in used and abs(a[0] - b[0]) <= TOL_F and np.hypot(a[1] - b[1], a[2] - b[2]) <= TOL_D:
                used.add(j); m.append((i, j)); break
    return m
for v in sys.argv[3:]:
    (md, mx), (hd_, hx) = events_mine(v), events_human(v)
    md = [e for e in md if e[0] >= 49]; mx = [e for e in mx if e[0] >= 49]
    for name, A, B in (("divisions", md, hd_), ("deaths", mx, hx)):
        mm = match(A, B); ia = {i for i, _ in mm}; ib = {j for _, j in mm}
        print(v, name, "mine", len(A), "human", len(B), "both", len(mm))
        print("   only mine:", [(e[0], int(e[1]), int(e[2]), e[3]) for i, e in enumerate(A) if i not in ia])
        print("   only human:", [(e[0], int(e[1]), int(e[2]), e[3]) for j, e in enumerate(B) if j not in ib])
