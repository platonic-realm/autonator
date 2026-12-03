"""Sanity statistics of the whole-volume membrane annotation: per mitochondrion (ME2 object), the fraction of its
voxels labelled membrane, compared with the same fraction for the expert-labelled mitochondria. Flags objects
far outside the expert range (empty or flooded). em_annotation_stats.py <task dir> <out json>"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import zarr
from autonator_lab import paths

T = Path(sys.argv[1])
z = zarr.open_group(str(T / "labels.zarr"), mode="r")
sem, inst = z["semantic"], z["instances"]
bb = {int(k): v for k, v in json.loads((T / "bboxes.json").read_text()).items()}
VOL0 = np.array([1380, 772, 1312])
expert = {}
for f in glob.glob(str(paths.MITO_EM_EXPERT_LABELS / "mito*_martim*.npz")):
    d = np.load(f); lab = d["labels"]; s = d["s0_start"] - VOL0
    box = tuple(slice(int(a), int(a + n)) for a, n in zip(s, lab.shape))
    ins = np.asarray(inst[box])
    mem = np.isin(lab, [1, 3])
    ids, cnt = np.unique(ins[mem], return_counts=True)
    ids, cnt = ids[ids > 0], cnt[ids > 0]
    if len(ids):
        oid = int(ids[np.argmax(cnt)])
        om = ins == oid
        expert[f.split("/")[-1].split("_")[0]] = {"object": oid, "membrane_fraction": float((mem & om).sum() / om.sum())}
rows = {}
for oid, (b0, b1) in sorted(bb.items()):
    box = tuple(slice(a, b) for a, b in zip(b0, b1))
    om = np.asarray(inst[box]) == oid
    mem = np.asarray(sem[box]) == 1
    rows[oid] = {"voxels": int(om.sum()), "membrane_fraction": float((mem & om).sum() / max(om.sum(), 1)),
                 "touches_edge": bool(any(a <= 4 for a in b0) or any(b >= n - 4 for b, n in zip(b1, sem.shape)))}
ef = [v["membrane_fraction"] for v in expert.values()]
lo, hi = min(ef) * 0.6, max(ef) * 1.4
flag = {k: v for k, v in rows.items() if not lo <= v["membrane_fraction"] <= hi}
mf = np.array([v["membrane_fraction"] for v in rows.values()])
print("expert membrane fraction per mitochondrion:", {k: round(v["membrane_fraction"], 3) for k, v in expert.items()})
print(f"annotation: {len(rows)} objects; membrane fraction median {np.median(mf):.3f}, 5-95% {np.percentile(mf, 5):.3f}-{np.percentile(mf, 95):.3f}")
print(f"outside 0.6x-1.4x the expert range ({lo:.3f}-{hi:.3f}): {len(flag)}:",
      {k: (round(v['membrane_fraction'], 3), v['voxels'], 'edge' if v['touches_edge'] else '') for k, v in flag.items()})
# the same object's prediction vs expert where both exist (in-sample for the final models)
json.dump({"expert": expert, "objects": rows, "flagged": list(flag)}, open(sys.argv[2], "w"))
