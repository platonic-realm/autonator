"""Nucleus annotation state: region-level instances + classes, cut back into NucSeg tiles."""
from __future__ import annotations


import numpy as np

CLASSES = ["background", "granulocyte", "lymphocyte", "plasma", "stromal", "tumor"]  # Histo-Miner index order
COLORS = {1: (255, 140, 0), 2: (0, 90, 255), 3: (200, 0, 200), 4: (0, 200, 0), 5: (255, 0, 0)}




def cut_tiles(region_lab: np.ndarray, region_cls: dict[int, int], layout: dict, patches: dict, tile=256):
    """Yield (patch, inst_map, class_map) per tile; instance ids relabelled 1..n inside each tile."""
    for k, p in patches.items():
        r, c = layout["pos"][k]
        sub = region_lab[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile]
        ids = [i for i in np.unique(sub) if i]
        inst = np.zeros_like(sub, dtype=np.int32)
        cls = np.zeros_like(sub, dtype=np.uint8)
        for n, i in enumerate(ids, 1):
            m = sub == i
            inst[m] = n
            cls[m] = region_cls.get(int(i), 0)
        yield p, inst, cls
