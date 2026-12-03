"""Overview PNGs of the delivered tracking annotations: chosen frames of a video, raw composite, nucleus outlines in a
colour per cell, the last 8 positions of each track as a trail, cell ids, divisions (magenta ring on daughters in
their first 3 frames) and dead cells (red outline), with a legend. track_overview.py <raw> <delivery> <out> <video> <frame>..."""
import json, sys
from pathlib import Path
import numpy as np, tifffile, pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
raw, dl, out, v = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]; out.mkdir(parents=True, exist_ok=True)
A = json.load(open(dl / "annotations.json")); vid = next(x["id"] for x in A["videos"] if x["name"] == v)
r = pd.DataFrame([a for a in A["annotations"] if a["video_id"] == vid]); r["x"] = r.centroid.str[0] * 1024; r["y"] = r.centroid.str[1] * 1024
first = r.groupby("cell_id").time_step.min()
F = ImageFont.truetype("DejaVuSans.ttf", 18); Fs = ImageFont.truetype("DejaVuSans.ttf", 11)
def col(c):
    g = np.random.default_rng(int(c)); h = g.random(3); return tuple(int(80 + 175 * x) for x in h)
for f in map(int, sys.argv[5:]):
    x = tifffile.imread(raw / v / "images" / f"{f:03d}.tif").astype(np.float32)
    rgb = (np.stack([np.clip((x[..., c] - np.percentile(x[..., c], 1)) / (np.percentile(x[..., c], 99.8) - np.percentile(x[..., c], 1)), 0, 1) for c in range(3)], -1) ** 0.6 * 200).astype(np.uint8)
    M = tifffile.imread(dl / v / "ctc_files" / f"man_track{f:03d}.tif"); g = r[r.time_step == f]
    for a in g.itertuples():
        m = M == a.cell_id; e = m & ~ndimage.binary_erosion(m, iterations=2)
        rgb[e] = (255, 40, 40) if a.category_id == 2 else col(a.cell_id)
    im = Image.fromarray(rgb); d = ImageDraw.Draw(im)
    for a in g.itertuples():
        tr = r[(r.cell_id == a.cell_id) & (r.time_step.between(f - 8, f))].sort_values("time_step")
        if len(tr) > 1:
            d.line(list(zip(tr.x, tr.y)), fill=col(a.cell_id), width=2)
        if not pd.isna(a.parent_label) and f - first[a.cell_id] < 3:
            d.ellipse([a.x - 30, a.y - 30, a.x + 30, a.y + 30], outline=(255, 0, 255), width=3)
        d.text((a.x + 8, a.y - 8), str(a.cell_id), fill=(255, 255, 255), font=Fs)
    W = Image.new("RGB", (1024, 1024 + 60), "white"); W.paste(im, (0, 60)); D = ImageDraw.Draw(W)
    D.text((8, 4), f"video {v}, frame {f} (30 min per frame): {len(g)} nuclei, {int((g.category_id == 2).sum())} dead", fill="black", font=F)
    xx = 8
    for c_, t in [((120, 200, 255), "nucleus outline + trail (one colour per cell)"), ((255, 0, 255), "new daughter (division)"), ((255, 40, 40), "dead cell")]:
        D.rectangle([xx, 34, xx + 20, 54], fill=c_); D.text((xx + 26, 34), t, fill="black", font=F); xx += 36 + int(D.textlength(t, font=F)) + 20
    W.save(out / f"tracking_{v}_f{f:03d}.png", optimize=True)
print("ok")
