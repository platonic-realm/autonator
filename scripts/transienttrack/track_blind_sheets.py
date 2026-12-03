"""Review sheets from division-candidate filmstrips (track_cand_strips.py output): each strip's tiles are rearranged
into 2 rows of 5 at 240 px (the crop's native size), and 3 candidates are stacked per sheet, so every tile is seen
at full resolution. track_blind_sheets.py <strips dir> <sheets dir> [per sheet]"""
import re, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

src, dst = Path(sys.argv[1]), Path(sys.argv[2]); dst.mkdir(parents=True, exist_ok=True)
per = int(sys.argv[3]) if len(sys.argv) > 3 else 3
T, H = 240, 22
F = ImageFont.truetype("DejaVuSans.ttf", 15)
files = sorted(src.glob("*_c*.jpg"))
by_video = {}
for f in files:
    by_video.setdefault(f.stem.split("_")[0], []).append(f)
for v, fs in by_video.items():
    for s in range(0, len(fs), per):
        group = fs[s:s + per]
        W = Image.new("RGB", (5 * (T + 4), per * (2 * (T + 4) + H)), "white"); D = ImageDraw.Draw(W)
        for k, f in enumerate(group):
            im = Image.open(f); n = im.width // 304; y0 = k * (2 * (T + 4) + H)
            D.text((4, y0 + 3), f"{f.stem}   white = mother last frame, magenta = daughters first frame", fill="black", font=F)
            for i in range(n):
                t = im.crop((i * 304, 24, i * 304 + 300, 324)).resize((T, T))
                W.paste(t, ((i % 5) * (T + 4), y0 + H + (i // 5) * (T + 4)))
        ids = [re.sub(r"^\d+_c", "", f.stem) for f in group]
        W.save(dst / f"{v}_s{ids[0]}-{ids[-1]}.jpg", quality=85)
print(len(files), "strips")
