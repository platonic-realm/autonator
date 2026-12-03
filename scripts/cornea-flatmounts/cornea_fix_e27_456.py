import json, numpy as np, tifffile
from PIL import Image, ImageDraw
from autonator_lab import paths
D = str(paths.CORNEA_DATA) + "/"
disp = [(222,585),(222,545),(245,430),(290,310),(380,230),(500,182),(600,172),(705,185),(755,285),(778,340),(772,410),(760,455),(640,575),(782,468),(858,470),(856,590),(880,478),(950,400),(1040,365),(1100,390),(1135,445),(1150,620),(1140,800),(1095,1015),(980,1000),(900,970),(870,935),(820,920),(792,900),(665,733),(748,885),(790,935),(795,1100),(780,1195),(705,1222),(600,1240),(450,1200),(330,1140),(240,1020),(185,880),(172,780),(180,722),(440,598),(225,605)]
W = 3848; k = W / 1400
full = [(x * k, y * k) for x, y in disp]
chs = []
for c in ("C0001", "C0002"):
    a = tifffile.imread(D + f"Mathilde-Flatmounts/E27-suture-BV-LV/E27-456_{c}.tif").astype(np.float32)
    lo, hi = np.percentile(a, [1, 99.5]); chs.append(np.clip((a - lo) / (hi - lo), 0, 1))
rgb = (np.stack([chs[0], chs[1], chs[0] * 0], -1) ** 0.7 * 255).astype(np.uint8)
im = Image.fromarray(rgb); ImageDraw.Draw(im).line(full + [full[0]], fill=(0, 255, 255), width=8)
im.resize((1400, int(1400 * rgb.shape[0] / rgb.shape[1]))).save(paths.RUNS / "e27_456_fix.jpg", quality=90)
for name, (x0, y0) in {"top": (560, 380), "bottom": (600, 700)}.items():
    c = im.crop((int(x0 * k), int(y0 * k), int((x0 + 360) * k), int((y0 + 360) * k))).resize((900, 900)); c.save(paths.RUNS / f"e27_456_fix_{name}.jpg", quality=90)
json.dump(full, open(paths.RUNS / "e27_456_fix_full.json", "w"))
