"""Filmstrips of division candidates for the eye review: raw frames from 3 before the mother's last frame to 5
after the daughters appear, 240 px crop; white ring = mother at its last frame, magenta rings = proposed daughters
at their first frame. track_cand_strips.py <raw> <linked> <out> <video>..."""
import json, sys
from pathlib import Path
import numpy as np, tifffile
from PIL import Image, ImageDraw
raw, lk, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
vids = [a for a in sys.argv[4:] if not a.startswith("--decided=")]
dd = next((Path(a.split("=", 1)[1]) for a in sys.argv[4:] if a.startswith("--decided=")), None)  # skip reviewed ones
for v in vids:
    done = json.load(open(dd / f"{v}_divisions.json")) if dd and (dd / f"{v}_divisions.json").exists() else {}
    cache = {}
    def frame(f):
        if f not in cache:
            x = tifffile.imread(raw / v / "images" / f"{f:03d}.tif").astype(np.float32)
            cache[f] = (np.stack([np.clip((x[..., c] - np.percentile(x[..., c], 1)) / (np.percentile(x[..., c], 99.8) - np.percentile(x[..., c], 1)), 0, 1) for c in range(3)], -1) ** 0.6 * 255).astype(np.uint8)
            if len(cache) > 40:
                cache.pop(next(iter(cache)))
        return cache[f]
    for c in json.load(open(lk / v / "division_candidates.json")):
        if c.get("key") in done or c.get("reviewed"):
            continue
        x, y = c["pos"]; R = 120; e = c["mother_end"] + 1; fr = [f for f in range(e - 3, c["frame"] + 6) if 1 <= f <= 234][:10]
        tiles = []
        for f in fr:
            y0, x0 = int(np.clip(y - R, 0, 1024 - 2 * R)), int(np.clip(x - R, 0, 1024 - 2 * R))
            t = Image.fromarray(frame(f)[y0:y0 + 2 * R, x0:x0 + 2 * R]).resize((300, 300)); d = ImageDraw.Draw(t); k = 300 / (2 * R)
            if f == e - 1:
                d.ellipse([(x - x0) * k - 14, (y - y0) * k - 14, (x - x0) * k + 14, (y - y0) * k + 14], outline=(255, 255, 255), width=2)
            for (fd, xd, yd) in c["dpos"]:
                if fd == f:
                    d.ellipse([(xd - x0) * k - 14, (yd - y0) * k - 14, (xd - x0) * k + 14, (yd - y0) * k + 14], outline=(255, 0, 255), width=2)
            d.text((4, 4), f"f{f}", fill=(255, 255, 255)); tiles.append(t)
        W = Image.new("RGB", (len(tiles) * 304, 324), "white")
        for i, t in enumerate(tiles):
            W.paste(t, (i * 304, 24))
        ImageDraw.Draw(W).text((4, 4), f"video {v} candidate {c['id']}: white ring = mother (last frame), magenta = proposed daughters (first frame)", fill=(0, 0, 0))
        W.save(out / f"{v}_c{c['id']:03d}.jpg", quality=82)
    print(v, flush=True)
