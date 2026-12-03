"""Recover nuclei Cellpose missed (mostly blurred, out-of-focus ones): in the noise-scaled signal of the three
reporters (track_segment.signal), compact bright blobs of nucleus size not covered by any Cellpose object are added,
each outlined at its own Otsu threshold. Also trims Cellpose objects that include a dim halo to their bright core
when the halo is more than 40% of the object.
track_recover.py <raw> <cp dir> <out dir> <video>..."""
import sys
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage
from skimage.filters import threshold_otsu
from skimage.measure import regionprops
sys.path.insert(0, str(Path(__file__).parent))
from track_segment import signal

raw, cp, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
for v in sys.argv[4:]:
    labs = np.load(cp / f"{v}.npz")["labels"]; added = trimmed = 0
    for t in range(len(labs)):
        img = tifffile.imread(raw / v / "images" / f"{t + 1:03d}.tif"); s = signal(img); L = labs[t]
        # trim halos
        for r in regionprops(L, intensity_image=s):
            if r.area < 600:
                continue
            sl = r.slice; m = L[sl] == r.label; vals = s[sl][m]
            if vals.size < 50 or vals.max() - vals.min() < 1:
                continue
            core = m & (s[sl] > threshold_otsu(vals))
            core = ndimage.binary_fill_holes(ndimage.binary_opening(core, iterations=2))
            if core.sum() > 400 and core.sum() < 0.6 * m.sum():
                lc, n = ndimage.label(core)
                if n:
                    core = lc == (np.argmax(ndimage.sum(core, lc, range(1, n + 1))) + 1)
                    sub = L[sl]; sub[m & ~core] = 0; trimmed += 1
        # recover missed nuclei
        free = ~ndimage.binary_dilation(L > 0, iterations=6)
        cand = (s > 8) & free
        cand = ndimage.binary_opening(cand, iterations=3)
        lc, n = ndimage.label(cand); nxt = int(L.max()) + 1
        for r in regionprops(lc, intensity_image=s):
            if not 700 <= r.area <= 12000 or r.solidity < 0.88 or r.eccentricity > 0.95:
                continue
            sl = tuple(slice(max(0, a.start - 15), a.stop + 15) for a in r.slice)
            win = s[sl]; thr = threshold_otsu(win)
            m = ndimage.binary_fill_holes(win > max(thr, 6)) & ~ndimage.binary_dilation(L[sl] > 0, iterations=3)
            lm, k = ndimage.label(m)
            if not k:
                continue
            m = lm == (np.argmax(ndimage.sum(m, lm, range(1, k + 1))) + 1)
            if m.sum() < 700:
                continue
            sub = L[sl]; sub[m] = nxt; nxt += 1; added += 1
    np.savez_compressed(out / f"{v}.npz", labels=labs)
    print(v, "added", added, "trimmed", trimmed, flush=True)
