"""Turn the agent's per-sheet labels into NucSeg-format annotations (no model involved).
apply_nucleus_labels.py <labels json> <numbering json> <models dir> <out dir>
X removes the outline; objects never shown (under 4 px) are dropped; granulocyte (G) outlines closer than 1.2 um are merged (lobes of one nucleus, merged
area <= 60 um^2; only with --merge-lobes, the run-2 rule). --ws <workspace> adds the objects the agent added. Writes <out>/<split>/InstanceMaps|ClassMaps/<tile>.npy."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import ndimage
from autonator_lab.histo_miner import regions
from autonator_lab.histo_miner.nuclei import cut_tiles

labs = json.load(open(sys.argv[1]))["labels"]; num = json.load(open(sys.argv[2]))
mdir, out = Path(sys.argv[3]), Path(sys.argv[4])
HM = {"G": 1, "L": 2, "P": 3, "S": 4, "T": 5}
MPP = {"40x": 0.23, "20x": 0.46}
per_tile = defaultdict(dict)  # tile -> {region label id: letter}
for sheet, letters in labs.items():
    for i, l in zip(num[sheet]["ids"], letters):
        per_tile[num[sheet].get("tile") or num[sheet]["window"]][i] = l
stats = defaultdict(int)
for (s, r), reg in sorted(regions.all_regions().items()):
    if not any(p.name in per_tile for p in reg["patches"].values()):
        continue
    lab = np.load(mdir / f"{s}_{r}.npz")["lab"].copy()
    mpp = MPP[next(iter(reg["patches"].values())).magnification]
    cls = {}
    for k, p in reg["patches"].items():
        rr, cc = reg["layout"]["pos"][k]
        sub = lab[rr * 256:(rr + 1) * 256, cc * 256:(cc + 1) * 256]
        for i, l in per_tile[p.name].items():
            if l == "X":
                sub[sub == i] = 0; stats["removed_X"] += 1   # removes the part inside this tile only
            else:
                cls.setdefault(i, HM[l])  # a nucleus cut by a tile border may be labelled twice; first label wins
    if "--ws" in sys.argv:  # objects the agent added by pointing (toolkit add), with their class
        wsd = Path(sys.argv[sys.argv.index("--ws") + 1]) / "added"
        if (wsd / f"{s}_{r}.npy").exists():
            amap = np.load(wsd / f"{s}_{r}.npy"); meta = json.load(open(wsd / f"{s}_{r}.json"))
            base = int(lab.max())
            for k, v in meta.items():
                m = (amap == int(k)) & (lab == 0)
                if v["class"] == "X" or not m.any():
                    continue
                lab[m] = base + int(k); cls[base + int(k)] = HM[v["class"]]; stats["added"] += 1
    g_ids = [n for n, v in cls.items() if v == 1]
    if g_ids and "--merge-lobes" in sys.argv:  # run 2 rule; off by default since run 3 (it merged neighbouring cells)
        gmask = np.isin(lab, g_ids)
        comp, nc = ndimage.label(ndimage.binary_dilation(gmask, iterations=max(1, round(0.6 / mpp))))
        for k in range(1, nc + 1):
            ids = [n for n in np.unique(lab[(comp == k) & gmask]) if n]
            if len(ids) < 2 or sum((lab == n).sum() for n in ids) * mpp * mpp > 60:
                continue
            m = np.isin(lab, ids)
            lab[ndimage.binary_closing(m, iterations=max(1, round(0.6 / mpp))) & ((lab == 0) | m)] = ids[0]
            for n in ids[1:]:
                cls.pop(n, None)
            stats["merged_lobes"] += len(ids) - 1
    unseen = np.setdiff1d(np.unique(lab), [0, *cls.keys()])  # tiny objects never shown on a sheet
    stats["dropped_unseen"] += len(unseen); lab[np.isin(lab, unseen)] = 0
    for p, inst, cm in cut_tiles(lab, cls, reg["layout"], reg["patches"]):
        if p.name not in per_tile:
            continue
        d = out / p.split
        (d / "InstanceMaps").mkdir(parents=True, exist_ok=True); (d / "ClassMaps").mkdir(parents=True, exist_ok=True)
        unl = sum(1 for i in np.unique(inst) if i and not cm[inst == i].any())
        stats["unlabelled_nuclei"] += unl
        np.save(d / "InstanceMaps" / f"{p.name}.npy", inst); np.save(d / "ClassMaps" / f"{p.name}.npy", cm)
        stats["tiles"] += 1; stats["nuclei"] += int(inst.max())
print(dict(stats))
