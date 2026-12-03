"""GBM in 3D: capillary lumens are linked through z into tubes, one decision per tube (the eye-reviewed slices decide
their tubes; other tubes take the majority of the automatic layer-order calls), walls drawn per slice, then the
GBM made continuous along z (single-slice gaps filled, single-slice specks removed).
gbm_3d.py <work dir> <choices.json> <out dir> <first volume> <last volume>"""
import json, sys
from pathlib import Path
import numpy as np, tifffile
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import gbm_lumens as GL

work, out = Path(sys.argv[1]), Path(sys.argv[3])
choices = json.load(open(sys.argv[2]))
calls_all = {}
for f in Path(sys.argv[2]).parent.glob("calls_*.json"):
    calls_all.update(json.load(open(f)))
idx = json.load(open(work / "index.json"))
files = sorted({e["file"] for e in idx})
for d in ("full_tif", "label_tif", "png"):
    (out / d).mkdir(parents=True, exist_ok=True)
F = ImageFont.truetype("DejaVuSans.ttf", 26)


def link(L0, L1, min_frac=0.5):
    """Pairs (a, b) of lumens in consecutive slices that are the same capillary: overlap >= min_frac of the smaller."""
    m = (L0 > 0) & (L1 > 0)
    if not m.any():
        return []
    pairs, cnt = np.unique(np.stack([L0[m], L1[m]]), axis=1, return_counts=True)
    s0 = np.bincount(L0.ravel()); s1 = np.bincount(L1.ravel())
    return [(int(a), int(b)) for (a, b), c in zip(pairs.T, cnt) if c >= min_frac * min(s0[a], s1[b])]


def overlay(rgb, m, title):
    rgb = rgb.astype(np.float32).copy()
    rgb[m] = 0.45 * rgb[m] + 0.55 * np.array([255, 255, 0]); rgb[m & ~ndimage.binary_erosion(m)] = (255, 255, 0)
    im = Image.fromarray(rgb.astype(np.uint8)).resize((1280, 1280), Image.LANCZOS)
    canvas = Image.new("RGB", (1280, 1360), "white"); canvas.paste(im, (0, 80)); d = ImageDraw.Draw(canvas)
    d.text((10, 6), title, fill="black", font=F); x = 10
    for col, name in [((255, 0, 0), "nephrin"), ((0, 255, 0), "collagen IV"), ((0, 0, 255), "WGA"), ((255, 255, 0), "GBM (agent annotation)")]:
        d.rectangle([x, 44, x + 28, 72], fill=col); d.text((x + 36, 44), name, fill="black", font=F); x += 36 + int(d.textlength(name, font=F)) + 30
    return canvas


for f in files[int(sys.argv[4]):int(sys.argv[5])]:
    with tifffile.TiffFile(f) as t:
        a = t.asarray(); res = t.pages[0].resolution
    Z = a.shape[0]
    reviewed = {e["z"]: str(i) for i, e in enumerate(idx) if e["file"] == f}
    Ls, calls, chans = [], [], []
    for z in range(Z):
        n, c, w = GL.channels(a[z]); chans.append((n, c, w))
        L = GL.candidates(n, c, w).astype(np.int32)
        cl = {k: v[0] for k, v in GL.classify(L, n, c, w).items()}
        if z in reviewed:  # the eye-reviewed decisions; added points become extra lumens decided "yes"
            ch = choices.get(reviewed[z], {})
            cl = {k: ((v or k in ch.get("also", [])) and k not in ch.get("not", [])) for k, v in cl.items()}
            for p in ch.get("add", []):
                m = GL.grow_from(p, n, c, w) & (L == 0)
                if m.sum() > 300:
                    k = int(L.max()) + 1; L[m] = k; cl[k] = True
        Ls.append(L); calls.append(cl)
    # tubes: union-find over (z, id) linked by overlap with the next slice
    parent = {}
    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for z in range(Z):
        for k in calls[z]:
            find((z, k))
    for z in range(Z - 1):
        for a_, b_ in link(Ls[z], Ls[z + 1]):
            parent[find((z, a_))] = find((z + 1, b_))
    votes, fixed = {}, {}
    for z in range(Z):
        for k, v in calls[z].items():
            r = find((z, k))
            if z in reviewed:
                fixed.setdefault(r, []).append(v)
            votes.setdefault(r, []).append(v)
    decide = {r: (np.mean(fixed[r]) >= 0.5 if r in fixed else np.mean(v) > 0.5) for r, v in votes.items()}
    lab = np.zeros((Z,) + a.shape[2:], bool)
    for z in range(Z):
        ids = [k for k in calls[z] if decide[find((z, k))]]
        m = np.isin(Ls[z], ids)
        if m.any():
            lab[z] = GL.walls(m, *chans[z])
    # continuity along z: fill a voxel missing in one slice when both neighbours have it (2 px tolerance in-plane)
    near = np.stack([ndimage.binary_dilation(s, iterations=2) for s in lab])
    fill = np.zeros_like(lab); fill[1:-1] = near[:-2] & near[2:] & ~lab[1:-1]
    wall_zone = np.stack([ndimage.binary_dilation(s, iterations=6) for s in lab])
    lab |= fill & (np.roll(wall_zone, 1, 0) | np.roll(wall_zone, -1, 0))
    # specks without support in either neighbouring slice and small in-plane are dropped
    L3, k3 = ndimage.label(lab, structure=np.ones((3, 3, 3)))
    if k3:
        zext = ndimage.find_objects(L3); sz = ndimage.sum(lab, L3, range(1, k3 + 1))
        bad = [i + 1 for i, (sl, s_) in enumerate(zip(zext, sz)) if sl[0].stop - sl[0].start == 1 and s_ < 1500]
        lab &= ~np.isin(L3, bad)
    # short breaks along a wall within a slice (where neighbouring capillary walls meet): closed in the plane
    from skimage.morphology import disk
    for z in range(Z):
        if lab[z].any():
            lab[z] |= ndimage.binary_closing(lab[z], structure=disk(7))
    lab = lab.astype(np.uint8) * 255
    stem = Path(f).stem.replace(" ", "_")
    tifffile.imwrite(out / "full_tif" / f"{stem}_gbm.tif", np.concatenate([a, lab[:, None]], 1), imagej=True, compression="zlib",
                     resolution=res, metadata={"axes": "ZCYX", "spacing": 0.3, "unit": "micron", "mode": "composite"})
    tifffile.imwrite(out / "label_tif" / f"{stem}_gbm_label.tif", lab, imagej=True, compression="zlib", resolution=res,
                     metadata={"axes": "ZYX", "spacing": 0.3, "unit": "micron"})
    for z in reviewed:
        n, c, w = chans[z]
        overlay(np.stack([n, c, w], -1) * 255, lab[z] > 0, f"{Path(f).name[:70]}  z={z}").save(out / "png" / f"{stem}_z{z:02d}.png", optimize=True)
    # one orthogonal (x-z) section through the middle, to see the continuity along z
    y = a.shape[2] // 2
    xz = np.stack([np.stack([chans[z][i][y] for i in range(3)], -1) for z in range(Z)]) * 255
    xz = np.repeat(xz, 6, 0); mz = np.repeat(lab[:, y] > 0, 6, 0)
    o = xz.copy(); o[mz] = 0.45 * o[mz] + 0.55 * np.array([255, 255, 0])
    Image.fromarray(np.concatenate([xz, np.full((8,) + xz.shape[1:], 255), o], 0).astype(np.uint8)).save(out / "png" / f"{stem}_xz_y{y}.png", optimize=True)
    n_t = len(set(find(x) for x in parent)); print(Path(f).name[:60], Z, "slices", n_t, "tubes", int((lab > 0).sum()), "px", flush=True)
