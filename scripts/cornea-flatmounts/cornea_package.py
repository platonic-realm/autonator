"""Package the agent's cornea and vessel annotations per sample, as the dataset author asked:
<out>/<folder>/<XXXX>/XXXX_Cornea.png (overlay), XXXX_Cornea.json (LabelMe; XXXX_Cornea_<channel>.json when the
eye has several channel images), XXXX_Vessels.png (overlay) and XXXX_Vessels_mask.png (RGBA mask like the dataset's
ground_trues), the vessel files only where a blood-vessel channel (C0001) exists. Only the agent's own eyes.
cornea_package.py <polygons json> <index json> <cornea png dir> <labelme dir> <vessel dir> <out dir>"""
import json, shutil, sys
from pathlib import Path
polys, idx, cpng, lm, ves, out = sys.argv[1:7]
F = json.load(open(polys)); I = json.load(open(idx))["eyes"]; out = Path(out); n = nv = 0
for key, e in I.items():
    if key not in F["polygons"] or F["source"].get(key) == "example":
        continue
    x = e["eye"]; d = out / e["folder"] / x; d.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(cpng) / f"{key}.png", d / f"{x}_Cornea.png")
    stems = [Path(r).stem for r in e["channels"].values()]
    for s in stems:
        src = Path(lm) / e["folder"] / f"{s}.json"
        if src.exists():
            suffix = "" if len(stems) == 1 else "_" + s.replace(x, "").strip("_-")
            shutil.copy(src, d / f"{x}_Cornea{suffix}.json")
    for s in stems:
        if "C0001" not in s:
            continue
        ov = next(Path(ves, "overlays").rglob(f"{s}.png"), None); mk = next(Path(ves, "masks").rglob(f"{s}.png"), None)
        if ov and mk:
            shutil.copy(ov, d / f"{x}_Vessels.png"); shutil.copy(mk, d / f"{x}_Vessels_mask.png"); nv += 1
    n += 1
print(n, "samples,", nv, "with vessels")
