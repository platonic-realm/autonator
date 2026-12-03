"""Review sheets for naive eyes from the current cornea8 labels: 2 x 2 eyes per sheet, each ~900 px, outline cyan,
plane number in large type. cornea_naive_sheets.py <labels npy> <out dir>"""
import json, sys
from pathlib import Path
import numpy as np, zarr
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.segmentation import find_boundaries
from autonator_lab import paths
W = paths.CORNEA_WORK
m2 = json.load(open(W / "stack_x2.json")); st = zarr.open_array(str(W / "stack_x2.zarr"), mode="r")
lab = np.load(sys.argv[1], mmap_mode="r"); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
F = ImageFont.truetype("DejaVuSans-Bold.ttf", 40)
naive = [i for i, k in enumerate(m2["planes"]) if "Naive" in k]
for s in range(0, len(naive), 4):
    sheet = Image.new("RGB", (1820, 1820), "black")
    for j, i in enumerate(naive[s:s + 4]):
        h, w = m2["shapes"][m2["planes"][i]]
        full = np.asarray(st[i]).astype(np.float32); lo, hi = np.percentile(full, [0.5, 99.5])
        img = np.clip((full[:h, :w] - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        m = np.asarray(lab[i, :h, :w]) == 1
        rgb = np.repeat(img[..., None], 3, -1); rgb[ndimage.binary_dilation(find_boundaries(m), iterations=2)] = (0, 220, 255)
        t = Image.fromarray(rgb); t.thumbnail((900, 900)); ImageDraw.Draw(t).text((8, 4), str(i), fill=(255, 60, 60), font=F)
        sheet.paste(t, ((j % 2) * 910, (j // 2) * 910))
    sheet.save(out / f"naive_{s // 4:02d}.jpg", quality=85)
print(len(naive))
