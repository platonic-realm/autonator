"""Inspect the Dataset PNG images (mode, dtype, value range)."""
import glob
import numpy as np
from PIL import Image
from autonator_lab import paths
Image.MAX_IMAGE_PIXELS = None
for p in sorted(glob.glob(str(paths.CORNEA_DATA / "Dataset/train/images/*.png")))[:4]:
    im = Image.open(p); a = np.array(im)
    print(p.split("/")[-1], im.mode, a.dtype, a.shape, a.min(), a.max(), np.percentile(a, [1, 50, 99, 99.7]))
