"""Filmstrips at given places for checking disputes: my outlines (white, red = dead) and the human centroids
(yellow, magenta = dead), every other frame from f-6 to f+8. track_dispute.py <raw> <linked> <human dir> <out> <video> f,x,y,tag ..."""
import json, sys
from pathlib import Path
import numpy as np, tifffile, pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage
raw, lk, hd, out, v = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]; out.mkdir(parents=True, exist_ok=True)
h = pd.read_pickle(hd / f"{v}.pkl"); r = pd.DataFrame(json.load(open(lk / v / "annotation_rows.json")))
for spec in sys.argv[6:]:
    f, x, y, tag = spec.split(","); f, x, y = int(f), int(x), int(y); R = 80; tiles = []
    for t in range(f - 6, f + 9, 2):
        if not 1 <= t <= 234:
            continue
        im = tifffile.imread(raw / v / "images" / f"{t:03d}.tif").astype(np.float32)
        rgb = np.stack([np.clip((im[..., c] - np.percentile(im[..., c], 1)) / (np.percentile(im[..., c], 99.8) - np.percentile(im[..., c], 1)), 0, 1) for c in range(3)], -1)
        rgb = (rgb ** 0.7 * 255).astype(np.uint8); M = tifffile.imread(lk / v / "ctc_files" / f"man_track{t:03d}.tif")
        dead = set(r[(r.time_step == t) & (r.category_id == 2)].cell_id)
        e = (M > 0) & (ndimage.grey_erosion(M, 3) != M); rgb[e] = (255, 255, 255)
        for c in dead:
            m = M == c; rgb[m & ~ndimage.binary_erosion(m)] = (255, 0, 0)
        y0, x0 = int(np.clip(y - R, 0, 1024 - 2 * R)), int(np.clip(x - R, 0, 1024 - 2 * R))
        tl = Image.fromarray(rgb[y0:y0 + 2 * R, x0:x0 + 2 * R]).resize((320, 320), Image.NEAREST); d = ImageDraw.Draw(tl)
        for a in h[h.time_step == t].itertuples():
            X, Y = (a.cx * 1024 - x0) * 2, (a.cy * 1024 - y0) * 2
            if 0 <= X < 320 and 0 <= Y < 320:
                d.ellipse([X - 5, Y - 5, X + 5, Y + 5], fill=(255, 0, 255) if a.category_id == 2 else (255, 255, 0))
        d.text((4, 4), f"f{t}", fill=(255, 255, 255)); tiles.append(tl)
    W = Image.new("RGB", (len(tiles) * 324, 344), "white")
    for i, t in enumerate(tiles):
        W.paste(t, (i * 324, 24))
    ImageDraw.Draw(W).text((4, 4), f"video {v} {tag} around f{f} ({x},{y}): mine white/red=dead outline; human dot yellow/magenta=dead", fill=(0, 0, 0))
    W.save(out / f"disp_{v}_{tag}_f{f}.jpg", quality=85)
