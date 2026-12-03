"""Membranes as instances: every membrane voxel gets the id of the mitochondrion it belongs to (the ME2 object
it lies in; voxels within a few px of two objects go to the nearer one), so touching mitochondria get separate,
non-connected segmentations. Also reports how many ME2 objects touch each other.
em_instances.py <task dir> <out zarr>"""
import json, sys
from pathlib import Path
import numpy as np, zarr
from scipy import ndimage
T = Path(sys.argv[1])
z = zarr.open_group(str(T / "labels.zarr"), mode="r"); sem, inst = z["semantic"], z["instances"]
bb = {int(k): v for k, v in json.loads((T / "bboxes.json").read_text()).items()}
out = zarr.open_array(sys.argv[2], mode="w", shape=sem.shape, dtype="uint32", chunks=(128, 128, 128), fill_value=0)
touch = set(); R = int(sys.argv[3]) if len(sys.argv) > 3 else 16
for oid, (b0, b1) in sorted(bb.items()):
    box = tuple(slice(max(0, a - R), min(n, b + R)) for a, b, n in zip(b0, b1, sem.shape))
    ins = np.asarray(inst[box]); mem = np.asarray(sem[box]) == 1
    # nearest object for every voxel in the box (distance transform on the instance map)
    d, idx = ndimage.distance_transform_edt(ins == 0, return_indices=True)
    near = ins[tuple(idx)]
    mine = mem & (near == oid) & (d <= R)
    # a membrane piece (connected in its x-z plane) mostly nearest to this object goes to it as a whole, so an
    # outer membrane next to a neighbour's blocky mask is not split off to the neighbour
    for y in range(mem.shape[1]):
        lab, n = ndimage.label(mem[:, y] & (d[:, y] <= R), np.ones((3, 3)))
        if not n:
            continue
        tot = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
        own = ndimage.sum(near[:, y] == oid, lab, range(1, n + 1))
        keep = [k + 1 for k in range(n) if own[k] >= 0.6 * tot[k]]
        if keep:
            mine[:, y] |= np.isin(lab, keep)
    cur = np.asarray(out[box]); cur[mine] = oid; out[box] = cur
    # touching neighbours: other ids within 2 voxels of this object
    dil = ndimage.binary_dilation(ins == oid, iterations=2)
    for o in np.unique(ins[dil]):
        if o and o != oid:
            touch.add(tuple(sorted((oid, int(o)))))
print(len(bb), "objects;", len(touch), "touching pairs:", sorted(touch)[:40])
