"""Identity audit against the human centroid tracks (frames 49-234): per human track, my cell id under its centroid
in every frame. Counts: miss (no nucleus of mine there), switch (my id changes between consecutive frames, not at a
human division), merge (one of my ids under two human cells in the same frame). Lists events for eye checks.
track_identity.py <delivery dir> <human dir> <video>..."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, tifffile
dl, hd = Path(sys.argv[1]), Path(sys.argv[2]); T = {"obs": 0, "miss": 0, "switch": 0, "merge": 0}
for v in sys.argv[3:]:
    h = pd.read_pickle(hd / f"{v}.pkl"); h["X"] = (h.cx * 1024).astype(int).clip(0, 1023); h["Y"] = (h.cy * 1024).astype(int).clip(0, 1023)
    mine = {}
    for f, g in h.groupby("time_step"):
        M = tifffile.imread(dl / v / "ctc_files" / f"man_track{f:03d}.tif"); ids = M[g.Y, g.X]
        for c, i in zip(g.cell_id, ids):
            mine[(c, f)] = int(i)
        nz = ids[ids > 0]; u, n = np.unique(nz, return_counts=True)
        T["merge"] += int((n > 1).sum())
    ev = {"miss": [], "switch": []}
    for c, g in h.sort_values("time_step").groupby("cell_id"):
        prev = None
        for f in g.time_step:
            m = mine[(c, f)]; T["obs"] += 1
            if m == 0:
                T["miss"] += 1; ev["miss"].append((int(f), int(g[g.time_step == f].X.iloc[0]), int(g[g.time_step == f].Y.iloc[0])))
            elif prev not in (None, 0) and m != prev:
                T["switch"] += 1; ev["switch"].append((int(f), int(g[g.time_step == f].X.iloc[0]), int(g[g.time_step == f].Y.iloc[0]), prev, m))
            prev = m
    print(v, "miss", len(ev["miss"]), "switch", len(ev["switch"]), "switch examples", ev["switch"][:8], flush=True)
    json.dump(ev, open(dl / v / "identity_audit.json", "w"))
print(T, "miss rate %.3f, switches per 1000 obs %.1f" % (T["miss"] / T["obs"], 1000 * T["switch"] / T["obs"]))
