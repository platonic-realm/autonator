"""Read the MitoEM 2.0 test01 labels (NIfTI, 16 nm), find their orientation and offset in the Janelia (z, y, x)
EM block by matching them to the expert cristae boxes, and save them as data/em/me2_test01_zyx.npy.
em_me2_labels.py"""
import glob
import gzip
import itertools
import numpy as np
from scipy import ndimage
from autonator_lab import paths

P = str(paths.MITO_DATA) + "/"
raw = gzip.open(P + "me2-jurkat_test01.nii.gz").read()
dim = np.frombuffer(raw[40:56], np.int16)
dt = int(np.frombuffer(raw[70:72], np.int16)[0])
off = int(np.frombuffer(raw[108:112], np.float32)[0])
dtype = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64, 256: np.int8, 512: np.uint16, 768: np.uint32}[dt]
shape = tuple(int(d) for d in dim[1:1 + dim[0]])
a = np.frombuffer(raw[off:off + int(np.prod(shape)) * np.dtype(dtype).itemsize], dtype).reshape(shape, order="F")
print("nifti shape (x-fastest axes)", shape, dtype, "values", np.unique(a)[:10], "n values", len(np.unique(a)))
inst = a.astype(np.int32)
if len(np.unique(inst)) <= 3:  # semantic: make instances from the mitochondria class
    inst, n = ndimage.label(a == 1)
    print("semantic labels; connected components of class 1:", n)

# expert membranes (Janelia zyx, s0) downsampled to 16 nm, to test orientations and offsets
VOL0 = np.array([1380, 772, 1312])
pts = []
for f in glob.glob(str(paths.MITO_EM_EXPERT_LABELS / "mito*_martim*.npz")):
    z = np.load(f); m = np.isin(z["labels"], [1, 3]); s = z["s0_start"] - VOL0
    idx = np.argwhere(m)[::200] + s
    pts.append(idx // 4)
pts = np.concatenate(pts)
best = None
for perm in [(1, 2, 0)]:
    for flips in [(False, False, False)]:
        b = np.transpose(inst > 0, perm)
        for ax, fl in enumerate(flips):
            if fl:
                b = b[(slice(None),) * ax + (slice(None, None, -1),)]
        for d in itertools.product(range(-10, 11), repeat=3):
            q = pts + np.array(d)
            ok = np.all((q >= 0) & (q < b.shape), 1)
            if ok.mean() < 0.9:
                continue
            hit = ndimage.binary_dilation(b, iterations=1)[tuple(q[ok].T)].mean() if False else b[tuple(q[ok].T)].mean()
            if best is None or hit > best[0]:
                best = (hit, perm, flips, d, b.shape)
print("best match: fraction of expert membrane points inside ME2 mitochondria", best)
hit, perm, flips, d, shp = best
b = np.transpose(inst, perm)
for ax, fl in enumerate(flips):
    if fl:
        b = b[(slice(None),) * ax + (slice(None, None, -1),)]
np.save(P + "me2_test01_zyx.npy", np.ascontiguousarray(b))
open(P + "me2_test01_zyx.txt", "w").write(f"permutation {perm} flips {flips} offset (16 nm voxels, add to s0//4 coords) {d} shape {shp} match {hit:.3f}\n")
print("saved", b.shape, "instances", len(np.unique(b)) - 1)
