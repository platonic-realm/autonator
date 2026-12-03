"""GBM by choosing lumens: candidate capillary lumens are numbered on quadrant views; the annotator (by eye) lists
the ones whose wall is GBM (nephrin just outside the wall), and their walls are drawn at the lumen edge.
  gbm_lumens.py sheets <work dir> <sheet dir> [planes...]   lumens.npy + 4 quadrant sheets per plane
  gbm_lumens.py build  <work dir> <choices.json> <out npy>   labels from the choices
choices.json: {"<plane>": {"also": [ids], "not": [ids], "add": [[row, col], ...]}} corrects the automatic calls
(calls_*.json beside it); "gbm": [ids] replaces them."""
import json, sys
from pathlib import Path
import numpy as np, zarr
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.filters import threshold_otsu
from skimage.measure import label as cclabel, regionprops

src = Path(__file__).with_name("gbm_rule.py").read_text()
exec(src[src.index("def stretch"):src.index("def gbm_slice")])
exec(src[src.index("def inside_bowman"):src.index("def annotate")])


def channels(pl):
    return stretch(pl[0]), stretch(pl[1]), stretch(pl[2])


def darkness(n, c, w):
    return ndimage.gaussian_filter(np.maximum(np.maximum(c, n), 0.6 * w), 3)


def candidates(n, c, w):
    """Dark compact regions inside the tuft, numbered 1..k."""
    allm = darkness(n, c, w)
    dark = allm < np.minimum(threshold_otsu(allm), ndimage.uniform_filter(allm, 151) * 0.7)
    dark = ndimage.binary_opening(dark, iterations=3)
    inside = glomerular_tuft(ndimage.gaussian_filter(n, 3)) & inside_bowman(c)
    L = cclabel(dark); out = np.zeros(L.shape, np.uint16); k = 0
    for r in regionprops(L):
        if 600 <= r.area <= 400000 and r.solidity >= 0.6 and inside[tuple(np.round(r.centroid).astype(int))]:
            k += 1; out[L == r.label] = k
    return out


def classify(L, n, c, w):
    """Per candidate, the layer order outward from its edge (the literature order around a capillary lumen:
    collagen IV (GBM) first, nephrin just beyond). Returns {id: (is_lumen, nephrin fraction, collagen first)}."""
    cs = ndimage.gaussian_filter(c, 1.5); ns = ndimage.gaussian_filter(n, 1.5)
    chi = cs > np.maximum(ndimage.uniform_filter(cs, 41) + 0.03, np.percentile(cs, 70))
    nhi = ns > np.maximum(ndimage.uniform_filter(ns, 41) + 0.03, np.percentile(ns, 70))
    out = {}
    for r in regionprops(L):
        y0, x0, y1, x1 = r.bbox; y0, x0 = max(0, y0 - 30), max(0, x0 - 30); y1, x1 = y1 + 30, x1 + 30
        m = L[y0:y1, x0:x1] == r.label
        d = ndimage.distance_transform_edt(~m)
        band = (d > 0) & (d <= 25)
        dc = d[band & chi[y0:y1, x0:x1]]; dn = d[band & nhi[y0:y1, x0:x1]]
        rim = (d > 0) & (d <= 2)
        # nephrin within reach of the edge, all around: the fraction of the rim with nephrin within 20 px
        near_n = ndimage.distance_transform_edt(~(nhi[y0:y1, x0:x1] & band)) <= 20
        fn = float((rim & near_n).sum() / max(rim.sum(), 1))
        cf = (len(dc) > 20 and len(dn) > 20 and np.percentile(dc, 25) < np.percentile(dn, 25))
        out[r.label] = (bool(cf and fn > 0.25), round(fn, 2), bool(cf))
    return out


def grow_from(point, n, c, w):
    """A lumen the candidates missed: the dark region around a point (looser threshold)."""
    allm = darkness(n, c, w); y, x = point
    y0, y1, x0, x1 = max(0, y - 300), y + 300, max(0, x - 300), x + 300
    sub = allm[y0:y1, x0:x1]; t = 0.5 * (sub.min() + np.percentile(sub, 60))
    L, _ = ndimage.label(ndimage.binary_opening(sub < t, iterations=2))
    v = L[y - y0, x - x0]
    m = np.zeros(allm.shape, bool)
    if v:
        m[y0:y1, x0:x1] = ndimage.binary_fill_holes(L == v)
    return m


def mesangium(n, c, w):
    """Mesangial matrix: collagen IV as a dense meshwork (many bright strands per area). Brightness is judged
    within the tissue, so slices that are mostly background do not lower the bar."""
    tissue = ndimage.gaussian_filter(np.maximum(np.maximum(n, c), w), 5)
    tissue = tissue > threshold_otsu(tissue)
    cb = (ndimage.gaussian_filter(c, 1) > np.percentile(c[tissue], 75)) & tissue
    return ndimage.uniform_filter(cb.astype(np.float32), 61) >= 0.30


def walls(lum, n, c, w):
    """GBM of the chosen lumens: the membrane at the lumen edge (grown out to the collagen / WGA ridge), ~8 px
    wide, where nephrin lies outside it; the mesangial angle (dense collagen meshwork) left out."""
    mem = ndimage.gaussian_filter(np.maximum(c, 0.7 * w), 1.5)
    memb = (mem > ndimage.uniform_filter(mem, 41) + 0.02) & (mem > np.percentile(mem, 55))
    grown = lum.copy()
    for _ in range(20):
        grown |= ndimage.binary_dilation(grown) & ~memb
    # a capillary wall is smooth: smooth the lumen outline (clean shapes, no pixel-scale bumps)
    grown = ndimage.binary_fill_holes(ndimage.gaussian_filter(grown.astype(np.float32), 5) > 0.5)
    dg = ndimage.distance_transform_edt(~grown)
    g = (dg > 0) & (dg <= 8)
    g = ndimage.binary_opening(g, iterations=1)
    g &= ~mesangium(n, c, w)
    # GBM only where podocytes cover the wall: nephrin outside it, close in compact samples, further away where
    # the podocyte layer is swollen
    ns = ndimage.gaussian_filter(n, 1.5)
    nhi = ns > np.maximum(ndimage.uniform_filter(ns, 41) + 0.03, np.percentile(ns, 70))
    nout = nhi & (dg > 2) & (dg <= 50) & ~grown
    dn = ndimage.distance_transform_edt(~nout)
    # how far the nephrin line sits from the walls in this slice (podocyte layer thickness), and allow 1.6x that
    near = dn[g & (dn <= 50)]
    reach = float(np.clip(1.6 * np.median(near), 14, 45)) if near.size > 200 else 14.0
    g &= dn <= reach
    g = ndimage.binary_closing(g, iterations=3) & (dg > 0) & (dg <= 8)
    g = bridge_gaps(g, grown, dg, mesangium(n, c, w))
    from skimage.morphology import remove_small_objects
    return remove_small_objects(g, 120)


def bridge_gaps(g, grown, dg, mes=None, short=80, max_gap=200):
    """A capillary wall's GBM is continuous: along each lumen outline, gaps between two GBM stretches are filled
    along the wall - always up to `short` px, and up to max_gap px unless the gap runs mostly through mesangial
    matrix (the mesangial angle, where the capillary has no GBM)."""
    from skimage.measure import find_contours
    near = ndimage.binary_dilation(g, iterations=6)
    add = np.zeros_like(g)
    L, k = ndimage.label(grown)
    for i, sl in enumerate(ndimage.find_objects(L), 1):
        sl = tuple(slice(max(0, a.start - 2), a.stop + 2) for a in sl)
        cs = find_contours((L[sl] == i).astype(np.float32), 0.5)
        if not cs:
            continue
        pts = np.round(max(cs, key=len)).astype(int) + [sl[0].start, sl[1].start]
        pts[:, 0] = np.clip(pts[:, 0], 0, g.shape[0] - 1); pts[:, 1] = np.clip(pts[:, 1], 0, g.shape[1] - 1)
        kept = near[pts[:, 0], pts[:, 1]]
        if kept.all() or not kept.any():
            continue
        start = int(np.argmax(kept))  # walk the closed outline from a kept point
        order = np.roll(np.arange(len(pts)), -start); run = []
        for j in list(order) + [order[0]]:
            if kept[j]:
                if run and (len(run) <= short or (len(run) <= max_gap and
                            (mes is None or mes[pts[run, 0], pts[run, 1]].mean() < 0.3))):
                    add[pts[run, 0], pts[run, 1]] = True
                run = []
            else:
                run.append(j)
    if add.any():
        g = g | (ndimage.binary_dilation(add, iterations=8) & (dg > 0) & (dg <= 8))
    return g


FONT = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)


def sheets(work, out, planes):
    img = zarr.open_array(str(work / "slices.zarr"), mode="r")
    (work / "lumens").mkdir(exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    calls = {}
    for i in planes:
        n, c, w = channels(np.asarray(img[i])); L = candidates(n, c, w); np.save(work / "lumens" / f"{i:03d}.npy", L)
        rgb = (np.stack([n, c, w], -1) * 255).astype(np.uint8)
        cl = classify(L, n, c, w); calls[str(i)] = {str(k): v for k, v in cl.items()}
        edge = (L > 0) & ~ndimage.binary_erosion(L > 0, iterations=2)
        lumen_ids = [k for k, v in cl.items() if v[0]]
        ov = rgb.copy(); ov[edge] = (255, 255, 0); ov[edge & np.isin(L, lumen_ids)] = (255, 255, 255)
        for q, y0 in enumerate((0, 1024)):  # two half planes at full resolution, overlay only
            b = Image.fromarray(ov[y0:y0 + 1024]); d = ImageDraw.Draw(b)
            for r in regionprops(L[y0:y0 + 1024]):
                y, x = r.coords[len(r.coords) // 2]
                d.text((x - 10, y - 12), str(r.label), fill=(255, 255, 255) if r.label in lumen_ids else (255, 255, 0),
                       font=FONT, stroke_width=3, stroke_fill=(0, 0, 0))
            sheet = Image.new("RGB", (2048, 1024 + 34), "white"); sheet.paste(b, (0, 34))
            ImageDraw.Draw(sheet).text((6, 6), f"plane {i}, rows {y0}-{y0 + 1024}: red nephrin, green collagen IV, blue WGA; "
                                       "white = called capillary lumen (its wall becomes GBM), yellow = other dark space",
                                       fill="black", font=ImageFont.truetype("DejaVuSans.ttf", 20))
            sheet.save(out / f"p{i:03d}_{'top' if q == 0 else 'bottom'}.jpg", quality=85)
        print(i, int(L.max()), "candidates", flush=True)
    json.dump(calls, open(out / f"calls_{planes[0]:03d}_{planes[-1]:03d}.json", "w"))


def build(work, choices, out_npy):
    img = zarr.open_array(str(work / "slices.zarr"), mode="r"); lum = None
    ch = json.load(open(choices))
    calls = {}
    for f in sorted(Path(choices).parent.glob("calls_*.json")):
        calls.update(json.load(open(f)))
    lab = np.load(out_npy) if Path(out_npy).exists() else np.zeros((img.shape[0], 2048, 2048), np.uint8)
    for k, v in ch.items():
        i = int(k); n, c, w = channels(np.asarray(img[i]))
        ids = set(v["gbm"]) if "gbm" in v else {int(a) for a, b in calls.get(k, {}).items() if b[0]}
        ids = (ids | set(v.get("also", []))) - set(v.get("not", []))
        m = np.isin(np.load(work / "lumens" / f"{i:03d}.npy"), sorted(ids))
        for p in v.get("add", []):
            m |= grow_from(p, n, c, w)
        lab[i] = walls(m, n, c, w) if m.any() else 0
    np.save(out_npy, lab)
    for k in list(ch)[:int(sys.argv[5]) if len(sys.argv) > 5 else 0]:
        i = int(k); n, c, w = channels(np.asarray(img[i]))
        rgb = (np.stack([n, c, w], -1) * 255).astype(np.uint8); m = lab[i] > 0
        o = rgb.copy(); o[m & ~ndimage.binary_erosion(m)] = (255, 255, 0)
        Image.fromarray(np.concatenate([rgb, np.full((2048, 16, 3), 255, np.uint8), o], 1)).resize((2048, 1024)).save(Path(out_npy).parent / f"check_{i:03d}.jpg", quality=88)
        Image.fromarray(np.concatenate([rgb[1000:1700, 300:1000], np.full((700, 10, 3), 255, np.uint8), o[1000:1700, 300:1000]], 1)).save(Path(out_npy).parent / f"checkcrop_{i:03d}.jpg", quality=90)


if __name__ == "__main__":
    if sys.argv[1] == "sheets":
        w = Path(sys.argv[2]); ps = [int(x) for x in sys.argv[4:]] or list(range(zarr.open_array(str(w / "slices.zarr"), mode="r").shape[0]))
        sheets(w, Path(sys.argv[3]), ps)
    else:
        build(Path(sys.argv[2]), sys.argv[3], sys.argv[4])
