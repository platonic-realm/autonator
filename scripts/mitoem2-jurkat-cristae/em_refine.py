"""Refine the membrane instances. (1) Drop mitochondria that lie mostly outside the block: an object cut by a block
face whose extent inside, perpendicular to that face, is less than half of its width on the face (a roughly
round/elongated mitochondrion is then mostly outside). (2) Fewer disconnections: per x-z plane (the drawing plane)
close gaps of up to 2*r px inside the object, then remove 3D components smaller than min_voxels.
Reports components per plane before/after and renders before/after for a few objects.
em_refine.py <task dir> <in zarr> <out zarr> <render dir> [r] [min_voxels]"""
import json, sys
from pathlib import Path
import numpy as np, zarr
from PIL import Image
from scipy import ndimage
from autonator_lab import paths
T = Path(sys.argv[1]); src = zarr.open_array(sys.argv[2], mode="r")
dst = zarr.open_array(sys.argv[3], mode="w", shape=src.shape, dtype="uint32", chunks=(128, 128, 128), fill_value=0)
rend = Path(sys.argv[4]); rend.mkdir(parents=True, exist_ok=True)
R = int(sys.argv[5]) if len(sys.argv) > 5 else 2; MINV = int(sys.argv[6]) if len(sys.argv) > 6 else 2000
MIND = int(sys.argv[7]) if len(sys.argv) > 7 else 70
inst = zarr.open_group(str(T / "labels.zarr"), mode="r")["instances"]
bb = {int(k): v for k, v in json.loads((T / "bboxes.json").read_text()).items()}
disk = np.hypot(*np.mgrid[-R:R + 1, -R:R + 1]) <= R
dropped, before, after, shown = [], [], [], 0
for oid, (b0, b1) in sorted(bb.items()):
    # (1) mostly outside?
    om_box = tuple(slice(a, b) for a, b in zip(b0, b1))
    om = np.asarray(inst[om_box]) == oid
    out_reason = None
    for ax in range(3):
        for side, at_edge in ((0, b0[ax] <= 4), (1, b1[ax] >= src.shape[ax] - 4)):
            if not at_edge:
                continue
            face = np.take(om, 0 if side == 0 else om.shape[ax] - 1, axis=ax)
            if face.sum() < 50:
                continue
            width = 2 * np.sqrt(face.sum() / np.pi)
            depth = om.shape[ax]
            if depth < 0.5 * width:
                out_reason = f"axis {'zyx'[ax]} {'start' if side == 0 else 'end'}: inside depth {depth} < half width {width:.0f}"
    if out_reason:
        dropped.append((oid, out_reason)); continue
    # (2) close gaps per x-z plane (constant y), within the object region
    box = tuple(slice(max(0, a - 8), min(n, b + 8)) for a, b, n in zip(b0, b1, src.shape))
    m = np.asarray(src[box]) == oid
    region = ndimage.binary_dilation(np.asarray(inst[box]) == oid, iterations=22)
    # (3) no labels in small sections of the object (dark blobs, grazing cuts): per x-z plane, sections of the
    # object narrower than MIND px (equivalent diameter) get no membranes
    om3 = np.asarray(inst[box]) == oid
    small = np.zeros_like(m)
    for y in range(m.shape[1]):
        lab2, n2 = ndimage.label(om3[:, y])
        for k in range(1, n2 + 1):
            sec = lab2 == k
            if 2 * np.sqrt(sec.sum() / np.pi) < MIND:
                small[:, y] |= ndimage.binary_dilation(sec, iterations=24)
    m &= ~small
    comp_b = [ndimage.label(m[:, y])[1] for y in range(m.shape[1]) if m[:, y].any()]
    c = m.copy()
    for y in range(m.shape[1]):
        if m[:, y].any():
            c[:, y] = (ndimage.binary_closing(np.pad(m[:, y], R + 1), structure=disk)[R + 1:-(R + 1), R + 1:-(R + 1)] & region[:, y]) | m[:, y]
    lab, n = ndimage.label(c)
    if n:
        sz = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
        c = np.isin(lab, [k + 1 for k, s in enumerate(sz) if s >= MINV])
    comp_a = [ndimage.label(c[:, y])[1] for y in range(c.shape[1]) if c[:, y].any()]
    before.append(np.mean(comp_b) if comp_b else 0); after.append(np.mean(comp_a) if comp_a else 0)
    cur = np.asarray(dst[box]); cur[c] = oid; dst[box] = cur
    if shown < 4 and m.sum() > 200000:
        y = m.shape[1] // 2
        em = zarr.open_array(str(paths.MITO_EM_VOLUME), mode="r")
        img = np.asarray(em[box[0], box[1].start + y, box[2]]).astype(np.float32)
        p1, p2 = np.percentile(img, [0.5, 99.5]); img = np.clip((img - p1) / (p2 - p1) * 255, 0, 255).astype(np.uint8)
        rgb = np.repeat(img[..., None], 3, -1); o1, o2 = rgb.copy(), rgb.copy()
        o1[m[:, y]] = (255, 0, 255); o2[c[:, y]] = (255, 0, 255)
        sep = np.full((img.shape[0], 8, 3), 255, np.uint8)
        Image.fromarray(np.concatenate([rgb, sep, o1, sep, o2], 1)).save(rend / f"obj{oid}_y{box[1].start + y}.png")
        shown += 1
print("dropped (mostly outside the block):", len(dropped))
for d in dropped:
    print("  ", d)
print("mean components per x-z plane per object: before %.2f after %.2f" % (np.mean(before), np.mean(after)))
json.dump({"dropped": dropped}, open(rend / "dropped.json", "w"))
