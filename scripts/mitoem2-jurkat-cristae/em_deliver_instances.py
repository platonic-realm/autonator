"""Per-mitochondrion files from the membrane instance volume: labels = 1 only on this mitochondrion's own
membranes (neighbours, even touching ones, are 0), 2 = ignore (expert files); s0_start as received. Expert
mitochondria: their expert file is copied. Also renders a touching pair (x-z plane) with one colour per id.
em_deliver_instances.py <task dir> <instances zarr> <stats json> <out dir>"""
import csv, glob, json, shutil, sys
from pathlib import Path
import numpy as np, zarr
from PIL import Image
from autonator_lab import paths
T, out = Path(sys.argv[1]), Path(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
mi = zarr.open_array(sys.argv[2], mode="r"); sem = zarr.open_group(str(T / "labels.zarr"), mode="r")["semantic"]
bb = {int(k): v for k, v in json.loads((T / "bboxes.json").read_text()).items()}
expert = {v["object"]: k for k, v in json.load(open(sys.argv[3]))["expert"].items()}
V0 = np.array([1380, 772, 1312]); rows = []
for oid, (b0, b1) in sorted(bb.items()):
    if oid in expert:
        e = glob.glob(str(paths.MITO_EM_EXPERT_LABELS / f"{expert[oid]}_martim*.npz"))[0]
        name = f"me2obj{oid}_expert_{Path(e).name}"; shutil.copy(e, out / name)
        rows.append([oid, "martimcarvalho (expert, copied)", Path(e).name, name]); continue
    box = tuple(slice(max(0, a - 8), min(n, b + 8)) for a, b, n in zip(b0, b1, mi.shape))
    m = np.asarray(mi[box]) == oid
    if not m.any():  # dropped (mostly outside the block)
        rows.append([oid, "not segmented: mostly outside the block", "", ""]); continue
    lab = m.astype(np.uint8)
    lab[(np.asarray(sem[box]) == 2) & ~m] = 0
    name = f"me2obj{oid}_autonator.npz"
    np.savez_compressed(out / name, labels=lab, s0_start=(np.array([s.start for s in box]) + V0).astype(np.int64))
    rows.append([oid, "autonator (instance: this mitochondrion's membranes only)", "", name])
with open(out / "annotations.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["me2_object", "annotator", "source_file", "file"]); w.writerows(rows)
print(sum(1 for r in rows if r[3]), "files;", sum(1 for r in rows if not r[3]), "not segmented"); sys.exit(0)
# render a touching pair in an x-z plane (constant y)
a, b = 11, 12
(b0, b1), (c0, c1) = bb[a], bb[b]
lo = np.minimum(b0, c0); hi = np.maximum(b1, c1); y = (lo[1] + hi[1]) // 2
box = (slice(lo[0], hi[0]), y, slice(lo[2], hi[2]))
em = zarr.open_array(str(paths.MITO_EM_VOLUME), mode="r")
img = np.asarray(em[box]).astype(np.float32); p1, p2 = np.percentile(img, [0.5, 99.5])
img = np.clip((img - p1) / (p2 - p1) * 255, 0, 255).astype(np.uint8)
ins = np.asarray(mi[box]); s = np.asarray(sem[box]) == 1
rgb = np.repeat(img[..., None], 3, -1); o1, o2 = rgb.copy(), rgb.copy()
o1[s] = (255, 0, 255)
cols = {a: (255, 140, 0), b: (0, 200, 255)}
for k in np.unique(ins):
    if k:
        o2[ins == k] = cols.get(int(k), (120, 255, 120))
sep = np.full((img.shape[0], 10, 3), 255, np.uint8)
Image.fromarray(np.concatenate([rgb, sep, o1, sep, o2], 1)).save(out.parent / "touching_pair_xz.png")
print("pair", a, b, "plane y", y, box)
