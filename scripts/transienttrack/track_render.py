"""Render frames with segmentation outlines and human centroids. track_render.py <raw dir> <seg dir> <ann dir> <out dir> <video> <frame>..."""
import sys
from pathlib import Path
import numpy as np, tifffile, pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage
raw, seg, ann_dir, out = map(Path, sys.argv[1:5]); out.mkdir(parents=True, exist_ok=True); v = sys.argv[5]
lab = np.load(seg / f"{v}.npz")["labels"]; ann = pd.read_pickle(ann_dir / f"{v}.pkl") if (ann_dir / f"{v}.pkl").exists() else None
for f in map(int, sys.argv[6:]):
    img = tifffile.imread(raw / v / "images" / f"{f:03d}.tif").astype(np.float32)
    rgb = np.stack([np.clip((img[..., c] - np.percentile(img[..., c], 1)) / (np.percentile(img[..., c], 99.8) - np.percentile(img[..., c], 1)), 0, 1) for c in range(3)], -1)
    rgb = (rgb ** 0.7 * 255).astype(np.uint8)
    L = lab[f - 1]; e = (L > 0) & (ndimage.grey_erosion(L, 3) != L); rgb[e] = (255, 255, 255)
    im = Image.fromarray(rgb); d = ImageDraw.Draw(im)
    if ann is not None:
        for _, r in ann[ann.time_step == f].iterrows():
            x, y = r.cx * 1024, r.cy * 1024; d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(255, 0, 255) if r.category_id == 2 else (255, 255, 0))
    d.text((5, 5), f"video {v} frame {f}: white = my nuclei, yellow dot = human centroid (magenta = dead)", fill=(255, 255, 255))
    im.save(out / f"seg_{v}_f{f:03d}.jpg", quality=88)
