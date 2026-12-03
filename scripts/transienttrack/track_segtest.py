"""Segment a few frames and render them with human centroids, with recall per frame. track_segtest.py <raw> <ann dir> <out> <video> <frame>..."""
import sys
from pathlib import Path
import numpy as np, tifffile, pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).parent))
import track_segment as TS
raw, ann_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True); v = sys.argv[4]
ann = pd.read_pickle(ann_dir / f"{v}.pkl")
for f in map(int, sys.argv[5:]):
    img = tifffile.imread(raw / v / "images" / f"{f:03d}.tif"); L = TS.segment(img)
    g = ann[ann.time_step == f]; ys = (g.cy * 1024).astype(int).clip(0, 1023); xs = (g.cx * 1024).astype(int).clip(0, 1023)
    hit = L[ys, xs]; print(v, f, "human", len(g), "found", int((hit > 0).sum()), "objects", int(L.max() and len(np.unique(L)) - 1), flush=True)
    x = img.astype(np.float32)
    rgb = np.stack([np.clip((x[..., c] - np.percentile(x[..., c], 1)) / (np.percentile(x[..., c], 99.8) - np.percentile(x[..., c], 1)), 0, 1) for c in range(3)], -1)
    rgb = (rgb ** 0.7 * 255).astype(np.uint8); e = (L > 0) & (ndimage.grey_erosion(L, 3) != L); rgb[e] = 255
    im = Image.fromarray(rgb); d = ImageDraw.Draw(im)
    for X, Y, h in zip(xs, ys, hit):
        d.ellipse([X - 4, Y - 4, X + 4, Y + 4], fill=(255, 255, 0) if h else (255, 0, 0))
    d.text((5, 5), f"video {v} frame {f}: white = my nuclei; human centroid yellow = inside mine, red = missed", fill=(255, 255, 255))
    im.save(out / f"t_{v}_f{f:03d}.jpg", quality=88)
