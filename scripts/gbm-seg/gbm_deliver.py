"""GBM delivery: every slice of the 62 unlabelled volumes. The representative slices (3 per volume) carry the
eye-reviewed labels; the other slices get the same method with the automatic lumen calls only.
Writes (a) full TIFFs like ds_train (Z x 4 x H x W uint8: nephrin, collagen IV, WGA, GBM 0/255) on Lyn,
(b) label-only TIFFs (Z x H x W, 0/255, compressed) and PNG overlays of the reviewed slices for the workstation copy.
gbm_deliver.py <work dir> <reviewed labels npy> <out dir> [first volume] [last volume]"""
import json, sys
from pathlib import Path
import numpy as np, tifffile
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import gbm_lumens as GL

work, out = Path(sys.argv[1]), Path(sys.argv[3])
rev = np.load(sys.argv[2], mmap_mode="r")
idx = json.load(open(work / "index.json"))
first = int(sys.argv[4]) if len(sys.argv) > 4 else 0
for d in ("full_tif", "label_tif", "png"):
    (out / d).mkdir(parents=True, exist_ok=True)
files = sorted({e["file"] for e in idx})
F = ImageFont.truetype("DejaVuSans.ttf", 26)


def auto(pl):
    n, c, w = GL.channels(pl); L = GL.candidates(n, c, w)
    ids = [k for k, v in GL.classify(L, n, c, w).items() if v[0]]
    m = np.isin(L, ids)
    return GL.walls(m, n, c, w) if m.any() else np.zeros(L.shape, bool)


def overlay(pl, m, title):
    n, c, w = GL.channels(pl)
    rgb = (np.stack([n, c, w], -1) * 255).astype(np.float32)
    rgb[m] = 0.45 * rgb[m] + 0.55 * np.array([255, 255, 0])
    e = m & ~ndimage.binary_erosion(m); rgb[e] = (255, 255, 0)
    im = Image.fromarray(rgb.astype(np.uint8)).resize((1280, 1280), Image.LANCZOS)
    canvas = Image.new("RGB", (1280, 1280 + 80), "white"); canvas.paste(im, (0, 80)); d = ImageDraw.Draw(canvas)
    d.text((10, 6), title, fill="black", font=F)
    x = 10
    for col, name in [((255, 0, 0), "nephrin"), ((0, 255, 0), "collagen IV"), ((0, 0, 255), "WGA"), ((255, 255, 0), "GBM (agent annotation)")]:
        d.rectangle([x, 44, x + 28, 72], fill=col); d.text((x + 36, 44), name, fill="black", font=F); x += 36 + int(d.textlength(name, font=F)) + 30
    return canvas


last = int(sys.argv[5]) if len(sys.argv) > 5 else len(files)
for f in files[first:last]:
    with tifffile.TiffFile(f) as t:
        a = t.asarray(); res = t.pages[0].resolution  # Z x 3 x H x W; pixels per micron
    lab = np.zeros((a.shape[0],) + a.shape[2:], np.uint8)
    reviewed = {e["z"]: i for i, e in enumerate(idx) if e["file"] == f}
    for z in range(a.shape[0]):
        m = (np.asarray(rev[reviewed[z]]) > 0) if z in reviewed else auto(a[z])
        lab[z] = m * 255
        if z in reviewed:
            name = Path(f).stem.replace(" ", "_")
            overlay(a[z], m, f"{Path(f).name[:70]}  z={z}").save(out / "png" / f"{name}_z{z:02d}.png", optimize=True)
    stem = Path(f).stem.replace(" ", "_")
    full = np.concatenate([a, lab[:, None]], 1)
    tifffile.imwrite(out / "full_tif" / f"{stem}_gbm.tif", full, imagej=True, compression="zlib", resolution=res,
                     metadata={"axes": "ZCYX", "spacing": 0.3, "unit": "micron", "mode": "composite"})
    tifffile.imwrite(out / "label_tif" / f"{stem}_gbm_label.tif", lab, imagej=True, compression="zlib", resolution=res,
                     metadata={"axes": "ZYX", "spacing": 0.3, "unit": "micron"})
    print(Path(f).name[:60], a.shape[0], "slices", sorted(reviewed), flush=True)
