"""Export SAM tumour objects as final masks: export_tumour_masks.py <sam dir> <out dir>  (npy bool + png 0/255 per slide)"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
n = 0
for f in sorted(src.glob("*.npz")):
    m = np.load(f)["mask"]; n += bool(m.any())
    np.save(out / f"{f.stem}.npy", m); Image.fromarray((m * 255).astype(np.uint8)).save(out / f"{f.stem}.png")
print("slides", len(list(src.glob("*.npz"))), "with tumour", n)
