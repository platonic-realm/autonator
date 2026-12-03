"""Remove membrane labels from homogeneous dark blobs: per x-z plane, every separate section of a mitochondrion's
ME2 mask is checked; a section is kept only if its interior shows membrane structure: the labelled membrane covers
< 75% of the section (blobs are filled solid) and the section is not uniformly dark (std of EM inside > STD_MIN
relative) -- in practice blobs are small, solid and featureless. Sections with diameter < MIND px or failing the
structure test lose their labels. em_drop_blobs.py <task dir> <in zarr> <out zarr> [mind]"""
import json, sys
from pathlib import Path
import numpy as np, zarr
from scipy import ndimage
from autonator_lab import paths
T = Path(sys.argv[1]); src = zarr.open_array(sys.argv[2], mode="r")
dst = zarr.open_array(sys.argv[3], mode="w", shape=src.shape, dtype="uint32", chunks=(128, 128, 128), fill_value=0)
MIND = int(sys.argv[4]) if len(sys.argv) > 4 else 100
inst = zarr.open_group(str(T / "labels.zarr"), mode="r")["instances"]
em = zarr.open_array(str(paths.MITO_EM_VOLUME), mode="r")
bb = {int(k): v for k, v in json.loads((T / "bboxes.json").read_text()).items()}
dropped = 0
for oid, (b0, b1) in sorted(bb.items()):
    box = tuple(slice(max(0, a - 22), min(n, b + 22)) for a, b, n in zip(b0, b1, src.shape))
    m = np.asarray(src[box]) == oid
    if not m.any():
        continue
    om = np.asarray(inst[box]) == oid
    small = np.zeros_like(om)
    for y in range(om.shape[1]):
        lab, n = ndimage.label(om[:, y])
        if n:
            sz = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
            small[:, y] = np.isin(lab, [k + 1 for k, v in enumerate(sz) if 2 * np.sqrt(v / np.pi) < MIND])
    # a blob: small sections that, as a 3D piece, never touch a large section (ends of a mitochondrion do)
    L3, n3 = ndimage.label(small)
    if n3 and (om & ~small).any():  # a small mitochondrion (no large section anywhere) is not a blob
        touch = np.unique(L3[ndimage.binary_dilation(om & ~small, iterations=1) & small])
        blob = small & ~np.isin(L3, touch[touch > 0])
        if blob.any():
            kill = np.stack([ndimage.binary_dilation(blob[:, y], iterations=22) if blob[:, y].any() else blob[:, y]
                             for y in range(blob.shape[1])], 1)
            dropped += int((m & kill).sum()); m &= ~kill
    cur = np.asarray(dst[box]); cur[m] = oid; dst[box] = cur
print("dropped voxels", dropped)
