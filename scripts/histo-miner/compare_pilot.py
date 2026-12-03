"""Score run 2 and run 3 on the same tiles (the pilot): compare_pilot.py <out json> <name>=<pred dir> ... [--split Val]"""
import json, sys
from pathlib import Path
from autonator_lab.histo_miner import data, evaluate as ev

out = Path(sys.argv[1]); split = "Val"
specs = [a for a in sys.argv[2:] if "=" in a]
patches = [p for p in data.patches() if p.split == split]
res = {}
for s in specs:
    name, d = s.split("=", 1)
    have = [p for p in patches if (Path(d) / p.split / "ClassMaps" / f"{p.name}.npy").exists()]
    assert len(have) == len(patches), (name, len(have), len(patches))
    res[name] = ev.score_nuclei(Path(d), patches)
    print(name, {k: round(v, 3) for k, v in res[name].items() if isinstance(v, float)}, flush=True)
json.dump(res, open(out, "w"), indent=1)
