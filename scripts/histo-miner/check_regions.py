"""Infer region layouts, save them, and render small mosaics for visual checking."""
import json, sys
from pathlib import Path
from PIL import Image
from autonator_lab.histo_miner import regions

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
regs = regions.all_regions()
summary = {}
for (s, r), reg in sorted(regs.items()):
    lay = reg["layout"]
    summary[f"{s}_{r}"] = {k: lay[k] for k in ("rows", "cols", "order", "score", "inner")} | {"pos": {str(k): v for k, v in lay["pos"].items()}}
    print(s, r, len(reg["patches"]), lay["rows"], "x", lay["cols"], lay["order"], f"edge={lay['score']:.1f} inner={lay['inner']:.1f}")
json.dump(summary, open(out / "layouts.json", "w"))
# render the 8 largest regions
big = sorted(regs.items(), key=lambda kv: -len(kv[1]["patches"]))[:8]
for (s, r), reg in big:
    m = Image.fromarray(regions.mosaic(reg)); m.thumbnail((1400, 1400)); m.save(out / f"mosaic_{s}_{r}.jpg", quality=85)
