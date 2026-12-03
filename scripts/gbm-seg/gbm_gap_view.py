"""Gaps along capillary walls: for one slice, wall pixels at the edge of each lumen (the lumens the GBM was drawn
for, recovered as dark regions enclosed by the label) that have no GBM within 10 px, drawn in red over the label.
gbm_gap_view.py <label tif> <image tif> <z> <out jpg> [y0 x0 size]"""
import sys
import numpy as np, tifffile
from PIL import Image
from scipy import ndimage
lab = tifffile.imread(sys.argv[1])[int(sys.argv[3])] > 0; a = tifffile.imread(sys.argv[2])[int(sys.argv[3])]
y0, x0, S = (int(v) for v in sys.argv[5:8]) if len(sys.argv) > 7 else (0, 0, 2048)
def st(c): lo, hi = np.percentile(c, [1, 99.7]); return np.clip((c.astype(np.float32) - lo) / (hi - lo), 0, 1)
rgb = (np.stack([st(a[i]) for i in range(3)], -1) * 255).astype(np.uint8)
# lumens = holes the GBM band (almost) encloses: close the band, fill, subtract
closed = ndimage.binary_closing(lab, iterations=25)
holes = ndimage.binary_fill_holes(closed) & ~ndimage.binary_dilation(lab, iterations=2)
holes = ndimage.binary_opening(holes, iterations=5)
rim = holes & ~ndimage.binary_erosion(holes, iterations=2)
gap = rim & (ndimage.distance_transform_edt(~lab) > 10)
o = rgb.copy(); o[lab & ~ndimage.binary_erosion(lab)] = (255, 255, 0); o[ndimage.binary_dilation(gap, iterations=2)] = (255, 0, 0)
Image.fromarray(o[y0:y0 + S, x0:x0 + S]).save(sys.argv[4], quality=90)
print("rim px", int(rim.sum()), "gap px", int(gap.sum()), "gap fraction %.3f" % (gap.sum() / max(rim.sum(), 1)))
