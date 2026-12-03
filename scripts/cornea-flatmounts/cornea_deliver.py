"""Write one LabelMe JSON per image (every channel of an eye gets that eye's polygon), in the format of the
examples, coordinates in full-resolution pixels. cornea_deliver.py <out dir>"""
import json
import sys
from pathlib import Path
from autonator_lab import paths

W = paths.CORNEA_WORK
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
idx = json.load(open(W / "index.json"))["eyes"]
meta = json.load(open(W / "stack_x4.json"))
auto = json.load(open(W / (__import__("os").environ.get("CORNEA_POLY", "auto") + "_polygons_x4.json")))
n, missing = 0, []
for key, poly in auto["polygons"].items():
    e = idx[key]; H, Wd = e["full_shape"]; h, w = meta["shapes"][key]
    fy, fx = H / h, Wd / w
    pts = [[round((x + 0.5) * fx - 0.5, 2), round((y + 0.5) * fy - 0.5, 2)] for x, y in poly]
    for ch, rel in e["channels"].items():
        name = Path(rel).name
        doc = {"version": "7.11.1", "flags": {}, "shapes": [{"label": "cornea", "points": pts, "group_id": None,
               "description": "autonator (" + auto.get("source", {}).get(key, "model") + ")", "shape_type": "polygon", "flags": {}, "mask": None}],
               "imagePath": name, "imageData": None, "imageHeight": H, "imageWidth": Wd}
        d = out / e["folder"]; d.mkdir(exist_ok=True)
        (d / (Path(name).stem + ".json")).write_text(json.dumps(doc, indent=2))
        n += 1
missing = sorted(set(idx) - set(auto["polygons"]))
print(n, "json files;", len(missing), "eyes without polygon:", missing)
src = auto.get("source", {})
print("eyes from examples/agent labels:", sum(v == "example" for v in src.values()), "from model:", sum(v == "model" for v in src.values()))
