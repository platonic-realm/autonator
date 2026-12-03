"""Histo-Miner adapter: write NucSeg regions into a toolkit workspace (see autonator_lab.histo_miner.toolkit).
hm_workspace.py <models dir> <workspace>
images/<s>_<r>.png region mosaics; labels/<s>_<r>.npy nucleus outlines (run 2 instances); meta.json (mpp);
windows.json one window per NucSeg tile (name = tile name, split recorded)."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from autonator_lab.histo_miner import regions

mdir, ws = Path(sys.argv[1]), Path(sys.argv[2])
for d in ("images", "labels"):
    (ws / d).mkdir(parents=True, exist_ok=True)
MPP = {"40x": 0.23, "20x": 0.46}
meta, windows = {}, []
for (s, r), reg in sorted(regions.all_regions().items()):
    name = f"{s}_{r}"
    Image.fromarray(regions.mosaic(reg)).save(ws / "images" / f"{name}.png")
    np.save(ws / "labels" / f"{name}.npy", np.load(mdir / f"{name}.npz")["lab"])
    mag = next(iter(reg["patches"].values())).magnification
    meta[name] = {"mpp": MPP[mag], "magnification": mag}
    for k, p in sorted(reg["patches"].items()):
        rr, cc = reg["layout"]["pos"][k]
        windows.append({"name": p.name, "image": name, "y0": rr * 256, "x0": cc * 256, "size": 256,
                        "title": f"{p.name} ({mag})", "split": p.split})
(ws / "meta.json").write_text(json.dumps(meta, indent=0))
(ws / "windows.json").write_text(json.dumps(windows))
print(len(meta), "images,", len(windows), "windows")
