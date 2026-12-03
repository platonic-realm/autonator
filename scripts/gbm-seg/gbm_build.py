"""Representative slices for the manual GBM pass: for each of the 62 unlabelled volumes, slices at 1/4, 1/2 and 3/4 of
the depth; image stack (planes x 3 stains x 2048 x 2048, zarr), draft labels from the biology rule, index json.
gbm_build.py <out dir>"""
import glob, json, sys
from pathlib import Path
import numpy as np, tifffile, zarr
from autonator_lab import paths
sys.argv_saved = sys.argv; out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
src = Path(__file__).with_name("gbm_rule.py").read_text()
exec(src[src.index("def stretch"):src.index("def dice")])
fs = sorted(glob.glob(str(paths.GBM_UNLABELLED / "*.tif")))
idx = []
for f in fs:
    with tifffile.TiffFile(f) as t:
        n = t.series[0].shape[0]
    for z in (n // 4, n // 2, (3 * n) // 4):
        idx.append({"file": f, "z": int(z), "nz": int(n)})
P = len(idx)
img = zarr.open_array(str(out / "slices.zarr"), mode="w", shape=(P, 3, 2048, 2048), dtype="uint8", chunks=(1, 1, 512, 512))
lab = np.zeros((P, 2048, 2048), np.uint8)
cur = None
for i, e in enumerate(idx):
    if cur != e["file"]:
        a = tifffile.imread(e["file"]); cur = e["file"]
    pl = a[e["z"], :3]
    img[i] = pl
    lab[i] = gbm_slice(pl[0], pl[1], pl[2])
    if i % 20 == 0:
        print(i, Path(e["file"]).name[:50], e["z"], flush=True)
np.save(out / "draft_labels.npy", lab)
json.dump(idx, open(out / "index.json", "w"), indent=0)
print(P, "planes")
