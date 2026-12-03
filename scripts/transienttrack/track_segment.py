"""Nuclei in every frame of a TransientTrack video: all three nuclear reporters, background removed per channel and
scaled by noise, the strongest channel per pixel thresholded, touching nuclei split by a watershed on the smoothed
signal. Writes <out>/<video>.npz (labels: frames x 1024 x 1024 uint16, frame 1 first) and scores against the human
centroids (frames 49-234).  track_segment.py <raw dir> <annotations pickle dir> <out dir> <video>..."""
import sys
from pathlib import Path
import numpy as np, tifffile, pandas as pd
from scipy import ndimage
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from skimage.morphology import remove_small_objects

if __name__ == "__main__":
    raw, ann_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)


def signal(img):
    """Per pixel: the strongest channel above its own background, in noise units."""
    s = []
    for c in range(img.shape[-1]):
        x = img[..., c].astype(np.float32)
        bg = ndimage.uniform_filter(ndimage.grey_opening(x[::2, ::2], size=51), 31)  # ~100 px rolling ball
        bg = ndimage.zoom(bg, 2, order=1)[:x.shape[0], :x.shape[1]]
        d = ndimage.gaussian_filter(x - bg, 2)  # smooth first: the noise floor, not single pixels, sets the bar
        sig = 1.4826 * np.median(np.abs(d - np.median(d)))
        s.append(d / max(sig, 1e-3))
    return np.max(s, 0)


def segment(img, thr=4.0, min_size=250):
    s = signal(img)
    fg = ndimage.binary_opening(s > thr, iterations=2)
    fg = ndimage.binary_fill_holes(remove_small_objects(fg, min_size))
    smooth = ndimage.gaussian_filter(s, 5)
    dist = ndimage.distance_transform_edt(fg)
    score = dist / max(dist.max(), 1) + smooth / max(smooth.max(), 1)
    peaks = peak_local_max(score, min_distance=14, labels=ndimage.label(fg)[0], exclude_border=False)
    markers = np.zeros(fg.shape, np.int32); markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    lab = watershed(-score, markers, mask=fg)
    return refine(lab, s, thr, min_size)


def refine(lab, s, thr, min_size, frac=0.3, min_peak=8.0):
    """Each object trimmed to its own brightness (the nucleus, not its dim halo): pixels above frac of the object's
    95th-percentile signal. Fragments of one apoptotic nucleus are joined by a small closing. Faint objects
    (peak below min_peak noise units) are dropped; faint ones must be compact like a nucleus."""
    out = np.zeros(lab.shape, np.uint16); k = 0
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        sl = tuple(slice(max(0, a.start - 8), a.stop + 8) for a in sl)
        reg = lab[sl] == i; v = s[sl]
        p95 = np.percentile(v[reg], 95)
        if p95 < min_peak:
            continue
        from skimage.filters import threshold_otsu
        win = tuple(slice(max(0, a.start - 12), a.stop + 12) for a in sl)  # nucleus against its own surroundings
        t_local = threshold_otsu(s[win]) if s[win].size > 50 else thr
        m = reg & (v > max(thr, frac * p95, t_local))
        m = ndimage.binary_closing(m, iterations=4) & reg
        m = ndimage.binary_fill_holes(ndimage.binary_opening(m, iterations=1))
        if m.sum() < min_size:
            continue
        if p95 < 15:  # faint: keep only compact, nucleus-like shapes (background patches are ragged)
            from skimage.measure import regionprops
            r = regionprops(m.astype(np.uint8))[0]
            if r.solidity < 0.85 or r.eccentricity > 0.95:
                continue
        k += 1; o = out[sl]; o[m & (o == 0)] = k
    return out


def score_video(lab, ann):
    rows = []
    for f, g in ann.groupby("time_step"):
        L = lab[f - 1]
        ys = np.clip((g.cy * 1024).astype(int), 0, 1023); xs = np.clip((g.cx * 1024).astype(int), 0, 1023)
        hit = L[ys, xs]
        ids, cnt = np.unique(hit[hit > 0], return_counts=True)
        n_obj = len(np.unique(L)) - 1
        rows.append(dict(frame=f, human=len(g), found=int((hit > 0).sum()), merged=int((cnt > 1).sum()), objects=n_obj,
                         unmatched=n_obj - len(ids)))
    return pd.DataFrame(rows)


def main():
  for v in sys.argv[4:]:
      files = sorted((raw / v / "images").glob("*.tif"))
      lab = np.stack([segment(tifffile.imread(f)) for f in files])
      np.savez_compressed(out / f"{v}.npz", labels=lab)
      ann = pd.read_pickle(ann_dir / f"{v}.pkl") if (ann_dir / f"{v}.pkl").exists() else None
      if ann is not None:
          r = score_video(lab, ann); r.to_csv(out / f"{v}_score.csv", index=False)
          t = r.sum()
          print(v, "recall %.3f" % (t.found / t.human), "merged %.3f" % (t.merged / t.human), "objects/human %.2f" % (t.objects / t.human),
                "unmatched/objects %.3f" % (t.unmatched / t.objects), flush=True)



if __name__ == "__main__":
    main()
