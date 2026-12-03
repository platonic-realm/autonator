"""Filmstrips of every division and death in a linked video (crops around the event, frames -2..+3), outlines of the
cells involved, for checking by eye; plus counts within frames 49-234 next to the human annotation.
track_events.py <raw dir> <linked dir> <human ann dir> <out dir> <video>"""
import json, sys
from pathlib import Path
import numpy as np, tifffile, pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage
raw, lk, hd, out, v = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
out.mkdir(parents=True, exist_ok=True)
rows = pd.DataFrame(json.load(open(lk / v / "annotation_rows.json")))
tr = pd.read_csv(lk / v / "ctc_files" / "man_track.txt", sep=" ", names=["L", "B", "E", "P"])
hum = pd.read_pickle(hd / f"{v}.pkl")
w = rows[(rows.time_step >= 49)]
print(v, "mine (49-234): cells", w.cell_id.nunique(), "divisions", int(tr[(tr.P > 0) & (tr.B >= 50)].P.nunique()),
      "deaths", int(w.dropna(subset=["time_of_death"]).cell_id.nunique()))
print(v, "human: cells", hum.cell_id.nunique(), "divisions", int(hum.dropna(subset=["time_of_division"]).cell_id.nunique()),
      "deaths", int(hum.dropna(subset=["time_of_death"]).cell_id.nunique()))
cache = {}
def frame(f):
    if f not in cache:
        x = tifffile.imread(raw / v / "images" / f"{f:03d}.tif").astype(np.float32)
        rgb = np.stack([np.clip((x[..., c] - np.percentile(x[..., c], 1)) / (np.percentile(x[..., c], 99.8) - np.percentile(x[..., c], 1)), 0, 1) for c in range(3)], -1)
        cache[f] = ((rgb ** 0.7) * 255).astype(np.uint8)
    return cache[f]
def mask(f):
    return tifffile.imread(lk / v / "ctc_files" / f"man_track{f:03d}.tif")
def strip(cells, f_event, cy, cx, title, name, R=90):
    tiles = []
    for f in range(f_event - 2, f_event + 4):
        if f < 1 or f > 234:
            continue
        im = frame(f).copy(); M = mask(f)
        for c, col in cells.items():
            m = M == c; e = m & ~ndimage.binary_erosion(m); im[e] = col
        y0, x0 = int(np.clip(cy - R, 0, 1024 - 2 * R)), int(np.clip(cx - R, 0, 1024 - 2 * R))
        t = Image.fromarray(im[y0:y0 + 2 * R, x0:x0 + 2 * R]).resize((360, 360), Image.NEAREST)
        ImageDraw.Draw(t).text((4, 4), f"f{f}", fill=(255, 255, 255)); tiles.append(t)
    W = Image.new("RGB", (len(tiles) * 364, 384), "white")
    for i, t in enumerate(tiles):
        W.paste(t, (i * 364, 24))
    ImageDraw.Draw(W).text((4, 4), title, fill=(0, 0, 0)); W.save(out / name, quality=85)
for P_, g in tr[tr.P > 0].groupby("P"):
    m = tr[tr.L == P_].iloc[0]; e = int(m.E)
    r = rows[(rows.cell_id == P_) & (rows.time_step == e)].iloc[0]
    cells = {int(P_): (255, 255, 255)}; cells.update({int(d): (255, 0, 255) for d in g.L})
    strip(cells, e + 1, r.centroid[1] * 1024, r.centroid[0] * 1024,
          f"video {v}: division of {P_} -> {list(g.L)} (white = mother, magenta = daughters; first daughter frame f{e + 1})", f"div_{v}_{P_}.jpg")
for cid, g in rows.dropna(subset=["time_of_death"]).groupby("cell_id"):
    f = int(g.time_of_death.iloc[0]); r = g[g.time_step == f].iloc[0]
    strip({int(cid): (255, 0, 0)}, f, r.centroid[1] * 1024, r.centroid[0] * 1024,
          f"video {v}: death of {cid} at f{f} (red outline)", f"death_{v}_{cid}.jpg")
