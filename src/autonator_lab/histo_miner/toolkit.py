"""Dataset-agnostic annotation tools for an agent: sheets, zoom, measure, reference examples, regions (SAM 2).

A workspace is a folder:
  images/<img>.png         RGB image
  labels/<img>.npy         int instance label map (0 = background), same height and width
  meta.json                {"<img>": {"mpp": um per px}, ...}
  windows.json             optional: [{"name", "image", "y0", "x0", "size", "title"}] areas to label (sheets)
  regions/<img>__<cls>.png binary region masks written by `segment` (255 = inside)
  sheets/numbering.json    written by `sheets`: {"<sheet>": {"image", "ids": [label id of number 1, 2, ...]}}
  out/                     renders written by zoom, examples, grid
"""
from __future__ import annotations

import json
import os
import textwrap
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.color import rgb2hed
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries

FONT = "DejaVuSans.ttf"
BOLD = "DejaVuSans-Bold.ttf"


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


class Workspace:
    def __init__(self, root):
        self.root = Path(root)
        self.meta = json.loads((self.root / "meta.json").read_text())

    def image(self, name) -> np.ndarray:
        return _load_png(str(self.root / "images" / f"{name}.png"))

    def labels(self, name) -> np.ndarray:
        return _load_npy(str(self.root / "labels" / f"{name}.npy"))

    def mpp(self, name) -> float:
        return float(self.meta[name]["mpp"])

    def region_classes(self, name) -> list[str]:
        return sorted(p.stem.split("__", 1)[1] for p in (self.root / "regions").glob(f"{name}__*.png"))

    def region(self, name, cls) -> np.ndarray | None:
        p = self.root / "regions" / f"{name}__{cls}.png"
        return np.array(Image.open(p)) > 127 if p.exists() else None

    def numbering(self) -> dict:
        p = self.root / "sheets" / "numbering.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def resolve(self, sheet, numbers) -> tuple[str, list[int]]:
        """Sheet number(s) -> (image, label ids)."""
        e = self.numbering()[sheet]
        return e["image"], [e["ids"][n - 1] for n in numbers]

    def added(self, name):
        """Objects added by the agent (add): (label map or None, {id: {"sheet", "class", "point"}})."""
        p = self.root / "added" / f"{name}.npy"
        if not p.exists():
            return None, {}
        return np.load(p), {int(k): v for k, v in json.loads(p.with_suffix(".json").read_text()).items()}

    def out(self, *parts) -> Path:
        p = self.root.joinpath("out", *parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache(maxsize=8)
def _load_png(path):
    return np.array(Image.open(path).convert("RGB"))


@lru_cache(maxsize=8)
def _load_npy(path):
    return np.load(path)


# ---------------------------------------------------------------- measurements
def _pct(values, v):
    return int(round(100 * (np.asarray(values) < v).mean())) if len(values) else 50


@lru_cache(maxsize=8)
def _image_stats(ws_root, name):
    """Per-object measurements for one image, with percentiles relative to all objects of that image."""
    ws = Workspace(ws_root)
    img, lab, mpp = ws.image(name), ws.labels(name), ws.mpp(name)
    hed = rgb2hed(img)
    H, E = hed[..., 0], hed[..., 1]
    bright = img.mean(2) > 215
    r_in, r_out = max(1, round(0.5 / mpp)), max(2, round(2.5 / mpp))
    regs = {c: ws.region(name, c) for c in ws.region_classes(name)}
    dist = {}
    for c, m in regs.items():
        if m is not None:
            dist[c] = ndimage.distance_transform_edt(m) - ndimage.distance_transform_edt(~m)  # + inside
    rows = {}
    props = regionprops(lab)
    cents = np.array([p.centroid for p in props]) if props else np.zeros((0, 2))
    for p in props:
        y0, x0, y1, x1 = p.bbox
        Y0, X0 = max(0, y0 - r_out), max(0, x0 - r_out)
        Y1, X1 = min(lab.shape[0], y1 + r_out), min(lab.shape[1], x1 + r_out)
        sub = lab[Y0:Y1, X0:X1]
        m = sub == p.label
        ring = ndimage.binary_dilation(m, iterations=r_out) & ~ndimage.binary_dilation(m, iterations=r_in) & (sub == 0)
        hv = H[Y0:Y1, X0:X1][m]
        ring_tissue = ring & ~bright[Y0:Y1, X0:X1]
        cy, cx = p.centroid
        nb = int(((np.hypot(*(cents - [cy, cx]).T) * mpp) < 10).sum()) - 1
        row = dict(
            area=p.area * mpp * mpp, long=p.axis_major_length * mpp, short=p.axis_minor_length * mpp,
            solidity=p.solidity, dark=float(hv.mean()), texture=float(hv.std() / (abs(hv.mean()) + 1e-6)),
            ring_tissue=float(ring_tissue.sum() / max(1, ring.sum())),
            ring_e=float(E[Y0:Y1, X0:X1][ring_tissue].mean()) if ring_tissue.any() else 0.0,
            ring_h=float(H[Y0:Y1, X0:X1][ring_tissue].mean()) if ring_tissue.any() else 0.0,
            neighbours=nb, centroid=(cy, cx),
        )
        for c, d in dist.items():
            row[f"dist_{c}"] = float(d[int(round(cy)), int(round(cx))] * mpp)
        rows[p.label] = row
    keys = ("area", "dark", "texture", "ring_e", "ring_h")
    allv = {k: np.array([r[k] for r in rows.values()]) for k in keys}
    for r in rows.values():
        for k in keys:
            r[f"{k}_pct"] = _pct(allv[k], r[k])
    return rows


def measure(ws: Workspace, name, ids) -> dict[int, dict]:
    """Cached on disk in measure/<img>.json; recomputed when a region mask is newer than the cache."""
    cache = ws.root / "measure" / f"{name}.json"
    deps = [ws.root / "labels" / f"{name}.npy", *(ws.root / "regions").glob(f"{name}__*.png")]
    if cache.exists() and all(d.stat().st_mtime <= cache.stat().st_mtime for d in deps):
        st = {int(k): v for k, v in json.loads(cache.read_text()).items()}
    else:
        st = _image_stats(str(ws.root), name)
        cache.parent.mkdir(exist_ok=True)
        tmp = cache.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({int(k): v for k, v in st.items()}))
        os.replace(tmp, cache)  # atomic: agents may measure the same image at once
    return {i: st[i] for i in ids if i in st}


def describe(r: dict) -> str:
    # percentiles: rank among all objects of the same image
    s = (f"area {r['area']:.0f} um2 (pct {r['area_pct']}), {r['long']:.1f} x {r['short']:.1f} um, "
         f"solidity {r['solidity']:.2f}, darkness pct {r['dark_pct']}, chromatin texture pct {r['texture_pct']}, "
         f"rim: {100 * r['ring_tissue']:.0f}% tissue, eosin pct {r['ring_e_pct']}, haematoxylin pct {r['ring_h_pct']}, "
         f"{r['neighbours']} nuclei within 10 um")
    for k, v in r.items():
        if k.startswith("dist_"):
            c = k[5:]
            where = "inside" if v > 3 else "edge, inside" if v > 0 else "edge, outside" if v > -3 else "outside"
            s += f", {c}: {where} ({v:+.1f} um from border)"
    return s


# ---------------------------------------------------------------- crops
def crop(ws: Workspace, name, label_id, field_um=30.0, px_per_um=12.0, outline=True):
    img, lab, mpp = ws.image(name), ws.labels(name), ws.mpp(name)
    ys, xs = np.nonzero(lab == label_id)
    cy, cx = ys.mean(), xs.mean()
    half = field_um / mpp / 2
    y0, x0 = int(round(cy - half)), int(round(cx - half))
    n = int(round(2 * half))
    pad = n
    P = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), constant_values=255)
    L = np.pad(lab, pad)
    win = P[y0 + pad:y0 + pad + n, x0 + pad:x0 + pad + n]
    out_px = int(round(field_um * px_per_um))
    big = np.array(Image.fromarray(win).resize((out_px, out_px), Image.BICUBIC))
    if outline:
        lw = L[y0 + pad:y0 + pad + n, x0 + pad:x0 + pad + n] == label_id
        lw = np.array(Image.fromarray(lw.astype(np.uint8) * 255).resize((out_px, out_px), Image.NEAREST)) > 0
        b = find_boundaries(lw, mode="outer")
        big[b] = (0, 255, 255)
    return big


def _bar(im: Image.Image, px_per_um, um=5):
    d = ImageDraw.Draw(im)
    w = um * px_per_um
    d.rectangle([8, im.height - 14, 8 + w, im.height - 9], fill="black")
    d.text((12 + w, im.height - 22), f"{um} um", fill="black", font=font(12))


def zoom(ws: Workspace, sheet, numbers, field_um=30.0):
    """One row per number: the cell without marks, the same with its outline; measurements under the row."""
    name, ids = ws.resolve(sheet, numbers)
    ppu = 12.0
    rows = measure(ws, name, ids)
    size = int(field_um * ppu)
    H = 40 + len(ids) * (size + 70)
    W = 2 * size + 30
    sheet_im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet_im)
    d.text((6, 6), f"{sheet}: close-ups, {field_um:.0f} um field, {ppu:.0f} px/um", fill="black", font=font(14, True))
    texts = []
    for k, (n, i) in enumerate(zip(numbers, ids)):
        y = 40 + k * (size + 70)
        a = Image.fromarray(crop(ws, name, i, field_um, ppu, outline=False))
        b = Image.fromarray(crop(ws, name, i, field_um, ppu, outline=True))
        _bar(a, ppu)
        sheet_im.paste(a, (6, y)); sheet_im.paste(b, (size + 24, y))
        d.text((10, y + 4), f"#{n}", fill="black", font=font(18, True))
        t = describe(rows[i]) if i in rows else "no measurement"
        texts.append(f"#{n}: {t}")
        d.text((6, y + size + 4), "\n".join(textwrap.wrap(f"#{n}: {t}", 110)), fill="black", font=font(11))
    p = ws.out("zoom", f"{sheet}_{'-'.join(map(str, numbers))}.jpg")
    sheet_im.save(p, quality=90)
    return p, texts


def examples(ws: Workspace, spec: list[dict], title: str, out_name: str, field_um=24.0, per_row=8):
    """Reference sheet: one row per class (order of first appearance), crops with outline and a short note.
    spec: [{"sheet", "n", "class", "note"}] or [{"image", "id", "class", "note"}]."""
    ppu = 9.0
    size = int(field_um * ppu)
    classes = list(dict.fromkeys(e["class"] for e in spec))
    rows = []
    for c in classes:
        es = [e for e in spec if e["class"] == c]
        for j in range(0, len(es), per_row):
            rows.append((c, es[j:j + per_row]))
    cap = 46
    W = per_row * (size + 8) + 8
    H = 34 + len(rows) * (size + cap + 26)
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    d.text((8, 6), title, fill="black", font=font(16, True))
    for r, (c, es) in enumerate(rows):
        y = 34 + r * (size + cap + 26)
        d.text((8, y), c, fill=(0, 0, 160), font=font(15, True))
        for k, e in enumerate(es):
            if "sheet" in e:
                name, (i,) = ws.resolve(e["sheet"], [int(e["n"])])
            else:
                name, i = e["image"], int(e["id"])
            a = Image.fromarray(crop(ws, name, i, field_um, ppu, outline=True))
            x = 8 + k * (size + 8)
            im.paste(a, (x, y + 22))
            d.text((x, y + 24 + size), "\n".join(textwrap.wrap(e.get("note", ""), 34)[:3]), fill="black", font=font(10))
    p = ws.out("examples", f"{out_name}.jpg")
    im.save(p, quality=92)
    return p


# ---------------------------------------------------------------- sheets
def sheets(ws: Workspace, windows: list[dict], max_objects=60, margin=64, contour_colors=None, letters=None):
    """Render labelling sheets for windows; left: context with region borders, right: numbered outlines.
    Windows with more than max_objects objects are split into 4 quarters at double zoom.
    With letters ({sheet: "TSL..."}), renders review sheets instead: outlines coloured by class, "12P" labels,
    written to out/review/ for the sheets in letters; numbering is not changed."""
    contour_colors = contour_colors or [(0, 200, 0), (255, 0, 255), (255, 140, 0)]
    out = ws.root / "sheets" if letters is None else ws.out("review", "x").parent
    out.mkdir(parents=True, exist_ok=True)
    numbering = ws.numbering()
    written = []
    fnt = font(13, True)
    by_img = {}
    for w in windows:
        by_img.setdefault(w["image"], []).append(w)
    for name, wins in by_img.items():
        img, lab, mpp = ws.image(name), ws.labels(name), ws.mpp(name)
        pad = np.pad(img, ((margin, margin), (margin, margin), (0, 0)), constant_values=255)
        borders = []
        for k, c in enumerate(ws.region_classes(name)):
            m = ws.region(name, c)
            b = np.pad(find_boundaries(m, mode="inner"), margin)
            b = ndimage.binary_dilation(b)
            borders.append((c, b, contour_colors[k % len(contour_colors)]))
        f = max(2, int(round(3 * mpp / 0.23)))
        added = ws.added(name)[0] if letters is not None else None
        for w in wins:
            ty, tx, S = w["y0"], w["x0"], w["size"]
            tl = np.zeros_like(lab)
            tl[ty:ty + S, tx:tx + S] = lab[ty:ty + S, tx:tx + S]
            props = [q for q in regionprops(tl) if q.area >= 4]
            parts = [(w["name"], w.get("title", w["name"]), ty, tx, S, f, props)]
            if len(props) > max_objects:
                h = S // 2
                parts = []
                for qi, (dy, dx) in enumerate(((0, 0), (0, h), (h, 0), (h, h))):
                    qp = [q for q in props if dy <= q.centroid[0] - ty < dy + h and dx <= q.centroid[1] - tx < dx + h]
                    parts.append((f"{w['name']}_q{qi + 1}", f"{w.get('title', w['name'])}, quarter {qi + 1} of 4",
                                  ty + dy, tx + dx, h, 2 * f, qp))
            for sname, title, y0, x0, size, ff, qp in parts:
                band = max(8, size // 6)
                qp.sort(key=lambda q: (int((q.centroid[0] - y0) // band), q.centroid[1]))
                if letters is None:
                    _sheet(out / f"{sname}.jpg", title, pad, tl, borders, y0, x0, size, ff, qp, margin, fnt)
                    numbering[sname] = {"image": name, "window": w["name"], "ids": [int(q.label) for q in qp]}
                elif sname in letters:
                    assert [int(q.label) for q in qp] == numbering[sname]["ids"], f"numbering changed for {sname}"
                    _sheet(out / f"{sname}.jpg", title, pad, tl, borders, y0, x0, size, ff, qp, margin, fnt,
                           letters=letters[sname], added=added)
                    written.append(out / f"{sname}.jpg")
    if letters is not None:
        return written
    tmp = out / f"numbering.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(numbering))
    os.replace(tmp, out / "numbering.json")  # atomic: segment may re-render sheets in two jobs at once
    return numbering


CLASS_COLORS = {"T": (230, 0, 0), "S": (0, 170, 0), "L": (0, 80, 255), "P": (200, 0, 200), "G": (255, 140, 0),
                "X": (120, 120, 120)}


def _sheet(path, title, pad_img, lab_full, borders, y0, x0, size, f, props, M, fnt, PADR=24, letters=None, added=None):
    ctx = pad_img[y0:y0 + size + 2 * M, x0:x0 + size + 2 * M].copy()
    legend = []
    for c, b, col in borders:
        ctx[b[y0:y0 + size + 2 * M, x0:x0 + size + 2 * M]] = col
        legend.append(f"{c} border = {'green' if col == (0, 200, 0) else 'magenta' if col == (255, 0, 255) else 'orange'}")
    left = Image.fromarray(ctx).resize((ctx.shape[1] * f, ctx.shape[0] * f), Image.BICUBIC)
    o = M * f
    ImageDraw.Draw(left).rectangle([o - 2, o - 2, o + size * f + 1, o + size * f + 1], outline=(255, 220, 0), width=2)
    win = pad_img[y0 + M:y0 + M + size, x0 + M:x0 + M + size]
    big = np.array(Image.fromarray(win).resize((size * f, size * f), Image.BICUBIC))
    sub = lab_full[y0:y0 + size, x0:x0 + size]
    ids = [q.label for q in props]
    lb = np.kron(np.where(np.isin(sub, ids), sub, 0), np.ones((f, f), dtype=sub.dtype))
    if letters is None:
        big[find_boundaries(lb, mode="inner")] = (0, 255, 255)
    else:
        assert len(letters) == len(ids), (path, len(letters), len(ids))
        bd = ndimage.binary_dilation(find_boundaries(lb, mode="inner"))
        for i, l in zip(ids, letters):
            big[bd & (lb == i)] = CLASS_COLORS[l]
        if added is not None:
            ab = np.kron(added[y0:y0 + size, x0:x0 + size], np.ones((f, f), dtype=added.dtype))
            big[ndimage.binary_dilation(find_boundaries(ab, mode="inner"))] = (255, 255, 255)
    canvas = Image.new("RGBA", (size * f + 2 * PADR, size * f + 2 * PADR), (255, 255, 255, 255))
    canvas.paste(Image.fromarray(big), (PADR, PADR))
    ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    do = ImageDraw.Draw(ov)
    for n, q in enumerate(props, 1):
        y = (q.centroid[0] - y0) * f + PADR
        x = (q.centroid[1] - x0) * f + PADR
        t = str(n) if letters is None else f"{n}{letters[n - 1]}"
        col = (0, 0, 0, 255) if letters is None else CLASS_COLORS[letters[n - 1]] + (255,)
        tw = do.textlength(t, font=fnt)
        do.rectangle([x - tw / 2 - 2, y - 8, x + tw / 2 + 2, y + 8], fill=(255, 255, 255, 170))
        do.text((x - tw / 2, y - 8), t, fill=col, font=fnt)
    if True:  # percent ticks for pointing at places on the right panel (used by add)
        tf = font(10)
        for k in range(0, 101, 10):
            v = PADR + k / 100 * size * f
            do.line([(v, PADR), (v, PADR + size * f)], fill=(255, 255, 255, 70))
            do.line([(PADR, v), (PADR + size * f, v)], fill=(255, 255, 255, 70))
            do.text((v - 6, 6), str(k), fill=(0, 0, 0, 255), font=tf)
            do.text((1, v - 6), str(k), fill=(0, 0, 0, 255), font=tf)
    right = Image.alpha_composite(canvas, ov).convert("RGB")
    H = max(left.height, right.height + o - PADR) + 28
    sh = Image.new("RGB", (left.width + right.width + 12, H), "white")
    leg = ("  " + "; ".join(legend) + ".") if legend else ""
    ImageDraw.Draw(sh).text((4, 4), f"{title}.  Left: area (yellow box) with surrounding tissue.{leg}  "
                            + (f"Right: {len(ids)} nuclei outlined and numbered 1-{len(ids)}; ticks: percent of the panel." if letters is None else
                               f"Right: {len(ids)} nuclei, number + current label; colours T red, S green, L blue, "
                               f"P magenta, G orange, X grey; white = added by hand. Ticks: percent of the panel."),
                            fill="black", font=fnt)
    sh.paste(left, (0, 28))
    sh.paste(right, (left.width + 12, 28 + o - PADR))
    sh.save(path, quality=90)


# ---------------------------------------------------------------- regions
def grid(ws: Workspace, name, cls=None, prompts=None, longest=1500, tag="grid"):
    """The image with a percent grid (x, y from 0 to 100) for placing prompts; optional mask border and prompts."""
    img = ws.image(name)
    H, W = img.shape[:2]
    f = min(1.0, longest / max(H, W)) if max(H, W) > longest else longest / max(H, W) if max(H, W) < 600 else 1.0
    h, w = round(H * f), round(W * f)
    s = np.array(Image.fromarray(img).resize((w, h), Image.LANCZOS))
    if cls is not None and ws.region(name, cls) is not None:
        m = np.array(Image.fromarray(ws.region(name, cls).astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 0
        b = ndimage.binary_dilation(find_boundaries(m, mode="inner"))
        s[b] = (0, 200, 0)
    M = 34
    canvas = Image.new("RGB", (w + 2 * M, h + 2 * M), "white")
    canvas.paste(Image.fromarray(s), (M, M))
    d = ImageDraw.Draw(canvas, "RGBA")
    fn = font(12)
    for p in range(0, 101, 5):
        x, y = M + p / 100 * w, M + p / 100 * h
        col = (0, 0, 0, 90) if p % 10 == 0 else (0, 0, 0, 35)
        d.line([(x, M), (x, M + h)], fill=col)
        d.line([(M, y), (M + w, y)], fill=col)
        if p % 10 == 0:
            for xy in ((x - 8, 4), (x - 8, M + h + 6)):
                d.text(xy, str(p), fill="black", font=fn)
            for xy in ((2, y - 7), (M + w + 4, y - 7)):
                d.text(xy, str(p), fill="black", font=fn)
    for o in (prompts or {}).get("objects", []):
        x0, y0, x1, y1 = o["box"]
        d.rectangle([M + x0 / 100 * w, M + y0 / 100 * h, M + x1 / 100 * w, M + y1 / 100 * h], outline=(0, 90, 255, 220), width=2)
        for pts, col in ((o.get("pos", []), (0, 170, 0, 255)), (o.get("neg", []), (220, 0, 0, 255))):
            for x, y in pts:
                X, Y = M + x / 100 * w, M + y / 100 * h
                d.ellipse([X - 5, Y - 5, X + 5, Y + 5], fill=col, outline=(255, 255, 255, 255))
    mpp = ws.mpp(name) / f
    d.text((M, h + M + 18), f"{name}: {W}x{H} px, shown at {mpp:.2f} um/px", fill="black", font=fn)
    p = ws.out(tag, f"{name}{'__' + cls if cls else ''}.jpg")
    canvas.save(p, quality=88)
    return p


def segment(ws: Workspace, prompts: list[dict], cls: str, min_frac=0.02):
    """SAM 2.1 masks from prompts [{"image", "objects": [{"box", "pos", "neg"}]}] in percent coordinates.
    Each object is segmented on a crop around its box (20% margin); union per image -> regions/<img>__<cls>.png."""
    import torch
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    pred = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-large")
    (ws.root / "regions").mkdir(exist_ok=True)
    done = []
    for p in prompts:
        name = p["image"]
        img = ws.image(name)
        H, W = img.shape[:2]
        tissue = img.mean(2) < 220
        mask = np.zeros((H, W), bool)
        for o in p.get("objects", []):
            x0, y0, x1, y1 = [v / 100 for v in o["box"]]
            x0, x1 = sorted((x0 * W, x1 * W))
            y0, y1 = sorted((y0 * H, y1 * H))
            mx, my = 0.2 * (x1 - x0) + 20, 0.2 * (y1 - y0) + 20
            cx0, cy0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
            cx1, cy1 = int(min(W, x1 + mx)), int(min(H, y1 + my))
            if cx1 - cx0 < 8 or cy1 - cy0 < 8:
                continue
            pts = [(x / 100 * W - cx0, y / 100 * H - cy0, 1) for x, y in o.get("pos", [])] + \
                  [(x / 100 * W - cx0, y / 100 * H - cy0, 0) for x, y in o.get("neg", [])]
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                pred.set_image(img[cy0:cy1, cx0:cx1])
                m, _, _ = pred.predict(point_coords=np.array([[a, b] for a, b, _ in pts]) if pts else None,
                                       point_labels=np.array([c for *_, c in pts]) if pts else None,
                                       box=np.array([x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0]), multimask_output=False)
            mm = m[0] > 0
            cc, nc = ndimage.label(mm)
            if nc:
                sizes = ndimage.sum(np.ones_like(cc), cc, range(1, nc + 1))
                mm = np.isin(cc, [i + 1 for i, a in enumerate(sizes) if a >= min_frac * sizes.max()])
            mask[cy0:cy1, cx0:cx1] |= ndimage.binary_fill_holes(mm)
        # keep holes that are tissue-free lumens out? no: nests are solid; only drop empty background
        mask &= ndimage.binary_dilation(tissue, iterations=3)
        Image.fromarray(mask.astype(np.uint8) * 255).save(ws.root / "regions" / f"{name}__{cls}.png")
        done.append((name, float(mask.mean())))
    return done


# ---------------------------------------------------------------- adding missed objects
def add(ws: Workspace, requests: dict, max_area_um2=150.0, min_area_um2=12.0, min_free=0.6, min_solidity=0.8):
    """Outline objects the agent points at, with SAM 2.1 point prompts.
    requests: {sheet: [[x_pct, y_pct, "C"], ...]} with x, y in percent of the sheet's right panel (the window).
    Accepted objects go to added/<img>.npy (ids 1..) and added/<img>.json; returns per-point results and the
    path of a check image (crops of every accepted object)."""
    import torch
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    pred = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-large")
    num = ws.numbering()
    wins = {w["name"]: w for w in json.loads((ws.root / "windows.json").read_text())}
    (ws.root / "added").mkdir(exist_ok=True)
    results, crops = [], []
    by_img = {}
    for sheet, pts in requests.items():
        by_img.setdefault(num[sheet]["image"], []).append((sheet, pts))
    import fcntl
    for name, items in by_img.items():
        lock = open(ws.root / "added" / f"{name}.lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX)  # agents may add to the same image at once
        img, lab, mpp = ws.image(name), ws.labels(name), ws.mpp(name)
        amap, ameta = ws.added(name)
        amap = np.zeros(lab.shape, np.int32) if amap is None else amap.copy()
        half = int(round(12 / mpp))
        for sheet, pts in items:
            w = wins[num[sheet]["window"]]
            y0, x0, size = w["y0"], w["x0"], w["size"]
            if sheet.endswith(("_q1", "_q2", "_q3", "_q4")):
                q = int(sheet[-1]) - 1
                size //= 2
                y0 += (q // 2) * size
                x0 += (q % 2) * size
            for x, y, c in pts:
                py, px = int(round(y0 + y / 100 * size)), int(round(x0 + x / 100 * size))
                r = {"sheet": sheet, "point": [x, y], "class": c}
                if not (0 <= py < lab.shape[0] and 0 <= px < lab.shape[1]):
                    results.append({**r, "result": "outside the image"}); continue
                if lab[py, px] or amap[py, px]:
                    results.append({**r, "result": "already outlined there"}); continue
                cy0, cx0 = max(0, py - half), max(0, px - half)
                crop = img[cy0:py + half, cx0:px + half]
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    pred.set_image(crop)
                    ms, sc, _ = pred.predict(point_coords=np.array([[px - cx0, py - cy0]]), point_labels=np.array([1]),
                                             multimask_output=True)
                best = None
                for m, s_ in sorted(zip(ms, sc), key=lambda t: -t[1]):
                    m = m > 0
                    area = m.sum() * mpp * mpp
                    if not m[py - cy0, px - cx0] or not (min_area_um2 <= area <= max_area_um2):
                        continue
                    full = np.zeros(lab.shape, bool)
                    full[cy0:cy0 + m.shape[0], cx0:cx0 + m.shape[1]] = m
                    free = full & (lab == 0) & (amap == 0)
                    if free.sum() >= min_free * full.sum():
                        cc, _ = ndimage.label(free)
                        cand = (cc == cc[py, px]) if cc[py, px] else free
                        rp = regionprops(cand.astype(np.uint8))
                        if rp and rp[0].solidity >= min_solidity and cand.sum() * mpp * mpp >= min_area_um2:
                            best = cand
                            break
                if best is None:
                    results.append({**r, "result": "rejected: no nucleus-sized free mask at that point"}); continue
                k = int(amap.max()) + 1
                amap[best] = k
                ameta[k] = {"sheet": sheet, "class": c, "point": [x, y]}
                results.append({**r, "result": f"added #{k}, {best.sum() * mpp * mpp:.0f} um2"})
                crops.append((name, k, c, sheet, amap.copy() == k))
        np.save(ws.root / "added" / f"{name}.npy", amap)
        (ws.root / "added" / f"{name}.json").write_text(json.dumps(ameta))
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    check = None
    if crops:
        ppu, fld = 8.0, 20.0
        S = int(ppu * fld)
        cols = 8
        rows = (len(crops) + cols - 1) // cols
        im = Image.new("RGB", (cols * (S + 6) + 6, rows * (S + 22) + 6), "white")
        d = ImageDraw.Draw(im)
        for i, (name, k, c, sheet, m) in enumerate(crops):
            img, mpp = ws.image(name), ws.mpp(name)
            ys, xs = np.nonzero(m)
            cy, cx = int(ys.mean()), int(xs.mean())
            h = int(fld / mpp / 2)
            P = np.pad(img, ((h, h), (h, h), (0, 0)), constant_values=255)
            M = np.pad(m, h)
            win = P[cy:cy + 2 * h, cx:cx + 2 * h]
            big = np.array(Image.fromarray(win).resize((S, S), Image.BICUBIC))
            mw = np.array(Image.fromarray(M[cy:cy + 2 * h, cx:cx + 2 * h].astype(np.uint8) * 255).resize((S, S), Image.NEAREST)) > 0
            big[find_boundaries(mw, mode="outer")] = (255, 255, 255)
            X, Y = 6 + (i % cols) * (S + 6), 6 + (i // cols) * (S + 22)
            im.paste(Image.fromarray(big), (X, Y))
            d.text((X, Y + S + 2), f"{sheet[-14:]} +{k} {c}", fill="black", font=font(10))
        check = ws.out("added", f"check_{os.getpid()}_{len(crops)}.jpg")
        im.save(check, quality=90)
    return results, check


def remove_added(ws: Workspace, name, ids):
    import fcntl
    lock = open(ws.root / "added" / f"{name}.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    amap, meta = ws.added(name)
    for k in ids:
        amap[amap == k] = 0
        meta.pop(int(k), None)
    np.save(ws.root / "added" / f"{name}.npy", amap)
    (ws.root / "added" / f"{name}.json").write_text(json.dumps(meta))
