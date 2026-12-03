"""Labelling sheets for NucSeg tiles: context (left) and numbered outlines (right).
Tiles with more than 60 nuclei are split into 4 quadrant sheets (nucleus assigned by centroid), enlarged x2.
render_label_sheets.py <models dir> <out dir> [tile names, comma-separated]
Writes <out>/<sheet>.jpg and <out>/numbering.json {sheet: {"tile": name, "ids": [region label id for 1, 2, ...]}}."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries
from autonator_lab.histo_miner import regions

mdir, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
font = ImageFont.truetype("DejaVuSans-Bold.ttf", 13)
MARGIN, PADR = 64, 24
numbering = {}


def sheet(name, title, pad_img, lab_full, y0, x0, size, f, ids_props):
    """pad_img: mosaic padded by MARGIN; lab_full: region label map; (y0, x0, size): window in region coords."""
    ctx = pad_img[y0:y0 + size + 2 * MARGIN, x0:x0 + size + 2 * MARGIN]
    left = Image.fromarray(ctx).resize((ctx.shape[1] * f, ctx.shape[0] * f), Image.BICUBIC)
    o = MARGIN * f
    ImageDraw.Draw(left).rectangle([o - 2, o - 2, o + size * f + 1, o + size * f + 1], outline=(255, 220, 0), width=2)
    win = pad_img[y0 + MARGIN:y0 + MARGIN + size, x0 + MARGIN:x0 + MARGIN + size]
    big = np.array(Image.fromarray(win).resize((size * f, size * f), Image.BICUBIC))
    sub = lab_full[y0:y0 + size, x0:x0 + size]
    ids = [q.label for q in ids_props]
    lb = np.kron(np.where(np.isin(sub, ids), sub, 0), np.ones((f, f), dtype=sub.dtype))
    big[find_boundaries(lb, mode="inner")] = (0, 255, 255)
    canvas = Image.new("RGBA", (size * f + 2 * PADR, size * f + 2 * PADR), (255, 255, 255, 255))
    canvas.paste(Image.fromarray(big), (PADR, PADR))
    ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0)); do = ImageDraw.Draw(ov)
    for n, q in enumerate(ids_props, 1):
        y = (q.centroid[0] - y0) * f + PADR; x = (q.centroid[1] - x0) * f + PADR
        t = str(n); w = do.textlength(t, font=font)
        do.rectangle([x - w / 2 - 2, y - 8, x + w / 2 + 2, y + 8], fill=(255, 255, 255, 150))
        do.text((x - w / 2, y - 8), t, fill=(0, 0, 0, 255), font=font)
    right = Image.alpha_composite(canvas, ov).convert("RGB")
    H = max(left.height, right.height + o - PADR) + 28
    sh = Image.new("RGB", (left.width + right.width + 12, H), "white")
    ImageDraw.Draw(sh).text((4, 4), title + f"  Left: area (yellow box) with surrounding tissue.  Right: {len(ids)} nuclei outlined and numbered 1-{len(ids)}.", fill="black", font=font)
    sh.paste(left, (0, 28)); sh.paste(right, (left.width + 12, 28 + o - PADR))
    sh.save(out / f"{name}.jpg", quality=90)


for (s, r), reg in sorted(regions.all_regions().items()):
    if only and not any(p.name in only for p in reg["patches"].values()):
        continue
    mosaic = regions.mosaic(reg); lab = np.load(mdir / f"{s}_{r}.npz")["lab"]
    pad = np.pad(mosaic, ((MARGIN, MARGIN), (MARGIN, MARGIN), (0, 0)), constant_values=255)
    for k, p in reg["patches"].items():
        if only and p.name not in only:
            continue
        rr, cc = reg["layout"]["pos"][k]
        ty, tx = rr * 256, cc * 256
        sub = lab[ty:ty + 256, tx:tx + 256]
        tile_lab = np.zeros_like(lab); tile_lab[ty:ty + 256, tx:tx + 256] = sub  # nuclei clipped to the tile
        props = [q for q in regionprops(tile_lab) if q.area >= 4]
        f = 3 if p.magnification == "40x" else 4
        if len(props) <= 60:
            props.sort(key=lambda q: (int((q.centroid[0] - ty) // 40), q.centroid[1]))
            sheet(p.name, f"{p.name} ({p.magnification}).", pad, tile_lab, ty, tx, 256, f, props)
            numbering[p.name] = {"tile": p.name, "ids": [int(q.label) for q in props]}
        else:
            for qi, (dy, dx) in enumerate(((0, 0), (0, 128), (128, 0), (128, 128))):
                qp = [q for q in props if dy <= q.centroid[0] - ty < dy + 128 and dx <= q.centroid[1] - tx < dx + 128]
                qp.sort(key=lambda q: (int((q.centroid[0] - ty - dy) // 20), q.centroid[1]))
                name = f"{p.name}_q{qi + 1}"
                sheet(name, f"{p.name} ({p.magnification}), quarter {qi + 1} of 4.", pad, tile_lab, ty + dy, tx + dx, 128, 2 * f, qp)
                numbering[name] = {"tile": p.name, "ids": [int(q.label) for q in qp]}
json.dump(numbering, open(out / "numbering.json", "w"))
print("sheets:", len(numbering), "nuclei:", sum(len(v["ids"]) for v in numbering.values()))
