"""Run CellViT-SAM-H and Cellpose-SAM on every NucSeg region mosaic and fuse the instances. No ground truth is read.

Fusion: all CellViT nuclei, plus Cellpose-SAM nuclei that overlap no CellViT nucleus by more than 20% of their
own area. Output: runs/nuclei/models/<slide>_<region>.npz with instance label maps at native resolution.
"""
import sys, time
from pathlib import Path

import numpy as np
from skimage.transform import resize

from autonator_lab.histo_miner import regions, segment
from autonator_lab.histo_miner.cellvit_run import CellViT, to_native


def fuse(cv_lab: np.ndarray, cp_lab: np.ndarray, min_area: int) -> tuple[np.ndarray, np.ndarray]:
    lab = cv_lab.copy()
    n = lab.max()
    source = [0] * n  # 0 = CellViT, 1 = Cellpose-SAM
    for i in range(1, cp_lab.max() + 1):
        m = cp_lab == i
        a = m.sum()
        if a < min_area or (lab[m] > 0).sum() > 0.2 * a:
            continue
        n += 1
        lab[m & (lab == 0)] = n
        source.append(1)
    return lab, np.array(source, np.uint8)


out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
cv = CellViT()
regs = regions.all_regions()
for (s, r), reg in sorted(regs.items()):
    f = out / f"{s}_{r}.npz"
    if f.exists():
        continue
    t0 = time.time()
    m = regions.mosaic(reg)
    mag = next(iter(reg["patches"].values())).magnification
    scale = 2.0 if mag == "20x" else 1.0
    big = m if scale == 1 else resize(m, (m.shape[0] * 2, m.shape[1] * 2), order=3, preserve_range=True).clip(0, 255).astype(np.uint8)
    cv_lab = cv.region(big)
    cp_lab = segment.cellpose_sam(big)
    lab, source = fuse(cv_lab, cp_lab, min_area=60)  # 60 px at 0.25 um/px = 3.75 um^2
    rec = {"lab": to_native(lab, m.shape[:2]), "cellvit": to_native(cv_lab, m.shape[:2]), "cpsam": to_native(cp_lab, m.shape[:2]),
           "source": source, "scale": scale}
    np.savez_compressed(f, **rec)
    print(f"{s}_{r} mag={mag} size={m.shape[:2]} cellvit={cv_lab.max()} cpsam={cp_lab.max()} fused={lab.max()} added={int(source.sum())} {time.time()-t0:.0f}s", flush=True)
