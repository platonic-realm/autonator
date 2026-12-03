"""Keep only the largest 3D connected piece of every MitoEM 2.0 object in the task's instance layer (detached pieces
such as vesicles are removed); removed pieces are saved per object for undo; bboxes updated.
em_clean_objects.py <task dir>"""
import json, sys
from pathlib import Path
import numpy as np, zarr
from scipy import ndimage
T = Path(sys.argv[1]); inst = zarr.open_group(str(T / "labels.zarr"), mode="a")["instances"]
bb = {int(k): v for k, v in json.loads((T / "bboxes.json").read_text()).items()}
bk = T / "removed_pieces"; bk.mkdir(exist_ok=True)
st = np.ones((3, 3, 3)); total = 0
for oid, (b0, b1) in sorted(bb.items()):
    box = tuple(slice(a, b) for a, b in zip(b0, b1))
    sub = np.asarray(inst[box]); m = sub == oid
    lab, n = ndimage.label(m, st)
    if n <= 1:
        continue
    sz = ndimage.sum(m, lab, range(1, n + 1)); keep = int(np.argmax(sz)) + 1
    rm = m & (lab != keep)
    np.savez_compressed(bk / f"obj{oid}.npz", mask=rm, start=np.array(b0))
    sub[rm] = 0; inst[box] = sub; total += int(rm.sum())
    w = np.argwhere(lab == keep); bb[oid] = [(w.min(0) + b0).tolist(), (w.max(0) + 1 + np.array(b0)).tolist()]
    print(oid, "pieces", n, "removed voxels", int(rm.sum()), "of", int(m.sum()), flush=True)
(T / "bboxes.json").write_text(json.dumps(bb))
print("removed", total, "voxels")
