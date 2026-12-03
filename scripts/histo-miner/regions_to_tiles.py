"""Cut region-level annotations (<s>_<r>.npz with lab, cls) into NucSeg-format tiles: regions_to_tiles.py <in dir> <out dir>"""
import sys
from pathlib import Path
import numpy as np
from autonator_lab.histo_miner import regions
from autonator_lab.histo_miner.nuclei import cut_tiles

src, out = Path(sys.argv[1]), Path(sys.argv[2])
for (s, r), reg in sorted(regions.all_regions().items()):
    z = np.load(src / f"{s}_{r}.npz"); cls = z["cls"]
    for p, inst, cm in cut_tiles(z["lab"], {i: int(cls[i]) for i in range(1, len(cls))}, reg["layout"], reg["patches"]):
        d = out / p.split
        (d / "InstanceMaps").mkdir(parents=True, exist_ok=True); (d / "ClassMaps").mkdir(parents=True, exist_ok=True)
        np.save(d / "InstanceMaps" / f"{p.name}.npy", inst); np.save(d / "ClassMaps" / f"{p.name}.npy", cm)
print("ok")
