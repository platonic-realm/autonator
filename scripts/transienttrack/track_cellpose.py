"""Nuclei with Cellpose-SAM (all three nuclear reporters as the three input channels, each percentile-normalised).
  track_cellpose.py test <raw> <ann dir> <out> <video> <frame>...   segment and render frames with human centroids
  track_cellpose.py run  <raw> <out> <video>...                      all frames -> <out>/<video>.npz (frame 1 first)"""
import sys
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage
from cellpose import models

model = models.CellposeModel(gpu=True)


GAMMA, CELLPROB = 0.5, -1.5  # dim newborn daughters (Geminin drops at mitosis) must stay visible


def prep(img):
    x = img.astype(np.float32); out = np.empty_like(x)
    for c in range(3):
        lo, hi = np.percentile(x[..., c], [1, 99.9]); out[..., c] = np.clip((x[..., c] - lo) / max(hi - lo, 1), 0, 1) ** GAMMA
    return out


def segment_two_scales(imgs):
    """Full-resolution outlines, plus objects found only at half resolution (blurred, out-of-focus nuclei, which
    Cellpose misses at full size); those are upsampled and smoothed, and added where they overlap no full-res object."""
    from skimage.transform import resize
    full = segment(imgs)
    half = segment([resize(i, (i.shape[0] // 2, i.shape[1] // 2, i.shape[2]), preserve_range=True, anti_aliasing=True).astype(np.float32) for i in imgs])
    out = []
    for F_, Hh in zip(full, half):
        F_ = F_.copy(); nxt = int(F_.max()) + 1; occ = F_ > 0
        for o in np.unique(Hh):
            if o == 0:
                continue
            m = resize((Hh == o).astype(np.float32), F_.shape, order=1) > 0.5
            m = ndimage.gaussian_filter(m.astype(np.float32), 2) > 0.5
            if m.sum() < 300 or (m & occ).sum() > 0.2 * m.sum():
                continue
            m &= ~occ; F_[m] = nxt; nxt += 1; occ |= m
        out.append(F_)
    return out


def segment(imgs, diameter=None):
    masks, _, _ = model.eval([prep(i) for i in imgs], batch_size=16, diameter=diameter, channel_axis=-1,
                             cellprob_threshold=CELLPROB)
    return [m.astype(np.uint16) for m in masks]


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "test":
        import pandas as pd
        from PIL import Image, ImageDraw
        raw, ann_dir, out, v = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]; out.mkdir(parents=True, exist_ok=True)
        ann = pd.read_pickle(ann_dir / f"{v}.pkl"); frames = list(map(int, sys.argv[6:]))
        imgs = [tifffile.imread(raw / v / "images" / f"{f:03d}.tif") for f in frames]
        for f, img, L in zip(frames, imgs, segment(imgs)):
            g = ann[ann.time_step == f]; ys = (g.cy * 1024).astype(int).clip(0, 1023); xs = (g.cx * 1024).astype(int).clip(0, 1023)
            hit = L[ys, xs]; print(v, f, "human", len(g), "found", int((hit > 0).sum()), "objects", len(np.unique(L)) - 1, flush=True)
            rgb = (prep(img) ** 0.7 * 255).astype(np.uint8); e = (L > 0) & (ndimage.grey_erosion(L, 3) != L); rgb[e] = 255
            im = Image.fromarray(rgb); d = ImageDraw.Draw(im)
            for X, Y, h in zip(xs, ys, hit):
                d.ellipse([X - 4, Y - 4, X + 4, Y + 4], fill=(255, 255, 0) if h else (255, 0, 0))
            d.text((5, 5), f"video {v} frame {f}: white = Cellpose nuclei; human centroid yellow = inside, red = missed", fill=(255, 255, 255))
            im.save(out / f"cp_{v}_f{f:03d}.jpg", quality=88)
    else:
        raw, out = Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
        for v in sys.argv[4:]:
            files = sorted((raw / v / "images").glob("*.tif")); labs = []
            for i in range(0, len(files), 32):
                labs += segment_two_scales([tifffile.imread(f) for f in files[i:i + 32]])
            np.savez_compressed(out / f"{v}.npz", labels=np.stack(labs)); print(v, len(labs), "frames", flush=True)
