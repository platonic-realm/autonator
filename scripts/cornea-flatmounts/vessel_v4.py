"""Vessels v4: the v2 network, used so that it also finds dim vessels, vessels on bright haze, and a connected tree.
Changes against v3 (after the author's corrections on E27-457 / E27-458):
(1) Low intensity and (2) bright background: the network reads several renderings of the image and the probability
    maps are fused by maximum: as trained (pa), brightened by a square root (pc), local background removed (pd),
    background removed and brightened (pe). Hysteresis: seeds at T_HI, grown down to T_LO; a strongly brightened
    rendering (pf, power 0.35) is used only for this growing, never as a seed. Width is taken at T_FILL, the grown
    parts are drawn as centre lines (no low-probability halo).
(3) Connectivity: vessels grow in from the limbus. Pieces touching the limbal band are rooted. Every other piece
    looks for the cheapest path to the rooted network (cost low where the probability or a ridge filter sees a
    faint vessel); if the path costs at most BUDGET the gap is drawn, otherwise the piece is removed (pieces of at
    least BIG px get a three times larger budget; removed large pieces are counted in the log).
(4) Cornea: corrected outline scratch/cornea_fix/new/EYE.json (full-resolution pixels) when present, else
    work/final2_polygons_x4.json x scale_to_full; widened by WIDEN of its size so the limbal vessel at the border
    stays (the author's labels include it). Pieces lying only in the widening strip are dropped (bubble edges).
Air-bubble arcs are removed as in v3.
vessel_v4.py <out dir> [dev]     dev: only E27-457/E27-458 with the author's marks drawn, plus held-out scores.
Output: masks/<folder>/<stem>.png (RGBA, white = vessel, as the dataset's ground_trues), overlays/<stem>.png, log.json."""
import json, sys
from pathlib import Path
import numpy as np, tifffile
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.morphology import skeletonize
from skimage.filters import sato
from skimage.graph import MCP_Geometric
from autonator import finetune
from autonator_lab import paths
Image.MAX_IMAGE_PIXELS = None
P = paths.LAB_ROOT; D = paths.CORNEA_DATA; W = paths.CORNEA_WORK
NEW = paths.CORNEA_REDRAWN; CORR = paths.CORNEA_CORRECTIONS / "Vessel"
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); DEV = len(sys.argv) > 2 and sys.argv[2] == "dev"
F = 2                    # working scale: half resolution, as the network was trained
T_HI, T_LO = 0.55, 0.30  # hysteresis on the fused probability
T_FILL = 0.50            # vessel width: pixels at least this probable, plus the centre line of the grown parts
MINC = 120               # smallest piece kept (px, half scale) before the connectivity step
WIDEN = 0.04             # cornea widening, fraction of sqrt(area)
BAND = 0.05              # limbal band: pieces reaching within this of the (widened) border are rooted
E0 = 0.30                # evidence at which a gap pixel costs nothing
BUDGET = 14.0            # largest path cost joined (1 = one pixel without any evidence)
MEMBERS = ("pa", "pc", "pd", "pe")  # renderings fused
BIG = 1500               # pieces at least this large (px, half scale) may spend BIG_FACTOR x BUDGET on their path
BIG_FACTOR = 3
idx = json.load(open(W / "index.json"))["eyes"]; fin = json.load(open(W / "final2_polygons_x4.json"))
eye_of = {}
for k_, e_ in idx.items():
    for rel in e_["channels"].values():
        eye_of[Path(rel).stem] = k_
net, _ = finetune.load(P / "runs/vessels_v2/vessel_unet_v2.pt")


def raw(p):
    a = tifffile.imread(p) if p.suffix == ".tif" else np.array(Image.open(p))
    return (a[..., :3].max(-1) if a.ndim == 3 else a).astype(np.float32)


def gray(a):
    """Half scale, global stretch to 0..255 (float): the network's training input."""
    a = a[: a.shape[0] // F * F, : a.shape[1] // F * F].reshape(a.shape[0] // F, F, a.shape[1] // F, F).mean((1, 3))
    lo, hi = np.percentile(a, [0.5, 99.8]); return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255)


def local_norm(s):
    """Remove the local background (haze, bright limbus side) and stretch the local contrast (dim regions)."""
    bg = ndimage.gaussian_filter(ndimage.minimum_filter(ndimage.gaussian_filter(s, 1), 25), 8)
    d = np.clip(s - bg, 0, None)
    rms = np.sqrt(ndimage.gaussian_filter(d ** 2, 40))
    noise = 1.4826 * np.median(np.abs(s - ndimage.gaussian_filter(s, 1.5)))
    return np.clip(d / np.maximum(3.5 * rms, max(8 * noise, 4.0)), 0, 1) * 255, bg


def label(p):
    g = np.array(Image.open(p)); g = (g[..., 0] if g.ndim == 3 else g) > 127
    return g[: g.shape[0] // F * F, : g.shape[1] // F * F].reshape(g.shape[0] // F, F, g.shape[1] // F, F).mean((1, 3)) >= 0.5


def scores(pr, g):
    tp = (pr & g).sum(); p = tp / max(pr.sum(), 1); r = tp / max(g.sum(), 1)
    sp, sg = skeletonize(pr), skeletonize(g)
    cp = (sp & (ndimage.distance_transform_edt(~sg) <= 2)).sum() / max(sp.sum(), 1)
    cr = (sg & (ndimage.distance_transform_edt(~sp) <= 2)).sum() / max(sg.sum(), 1)
    return [2 * p * r / max(p + r, 1e-9), p, r, 2 * cp * cr / max(cp + cr, 1e-9), cp, cr]


def polygon(stem):
    """Cornea outline in full-resolution pixels, and where it came from."""
    k = eye_of.get(stem)
    if k is None:
        return None, "none"
    if (NEW / f"{k}.json").exists():
        return json.load(open(NEW / f"{k}.json")), "corrected"
    if k in fin["polygons"]:
        s = fin["scale_to_full"]; return [[x * s, y * s] for x, y in fin["polygons"][k]], "final2"
    return None, "none"


def cornea(stem, shape):
    """Widened cornea mask and limbal band at half scale (None, None without an outline)."""
    poly, src = polygon(stem)
    if poly is None:
        return None, None, None, src
    im = Image.new("L", (shape[1], shape[0]), 0)
    ImageDraw.Draw(im).polygon([(x / F, y / F) for x, y in poly], fill=1)
    m = np.array(im) > 0; size = np.sqrt(m.sum())
    dist = ndimage.distance_transform_edt(~m)
    cm = dist <= WIDEN * size
    inner = ndimage.distance_transform_edt(m)
    band = cm & (inner <= BAND * size)
    return cm, band, m, src


def arcs(pr):
    """Air-bubble edges: unbranched pieces that fit a circle (from v3)."""
    lab, k = ndimage.label(pr, np.ones((3, 3))); rm = np.zeros_like(pr)
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        c = lab[sl] == i; sk = skeletonize(c); pts = np.argwhere(sk)
        if len(pts) < 40:
            continue
        nb = ndimage.convolve(sk.astype(int), np.ones((3, 3)), mode="constant") - 1
        if (sk & (nb >= 3)).sum() > 2:
            continue
        y, x = pts[:, 0].astype(float), pts[:, 1].astype(float)
        A = np.c_[2 * x, 2 * y, np.ones(len(x))]; b = x ** 2 + y ** 2
        cx, cy, cc = np.linalg.lstsq(A, b, rcond=None)[0]; R = np.sqrt(max(cc + cx ** 2 + cy ** 2, 0))
        res = np.abs(np.hypot(x - cx, y - cy) - R).mean()
        if R > 25 and res < 0.06 * R and len(pts) > 0.4 * R:
            rm[sl] |= c
    return pr & ~rm


def predict(s):
    """Network on four renderings of the image, fused by maximum; plus a ridge map (0..1) for the gap paths.
    pa: as trained. pc: brightened (square root), for dim vessels. pd: local background removed, for vessels on
    bright haze near the limbus. pe: background removed and brightened."""
    ln, bg = local_norm(s)
    d = np.clip(s - bg, 0, None); d = np.clip(d / max(np.percentile(d, 99.8), 1e-6), 0, 1)
    run = lambda x: finetune.predict(net, np.clip(x, 0, 255).round().astype(np.uint8)[None], 0)[1]
    o = dict(pa=run(s), pc=run(np.sqrt(s / 255.0) * 255), pd=run(d * 255), pe=run(np.sqrt(d) * 255),
             pf=run((s / 255.0) ** 0.35 * 255))
    o["p"] = np.max([o[k] for k in MEMBERS], 0)
    r = sato(ln / 255.0, sigmas=(1.5, 2.5, 4), black_ridges=False)
    o["ridge"] = np.clip(r / max(np.percentile(r, 99.5), 1e-6), 0, 1); o["ln"] = ln
    return o


def connect(pr, ev, cm, band, info):
    """Join pieces to the rooted network along faint evidence, or remove them. Returns (mask, bridges)."""
    st = np.ones((3, 3)); lab, k = ndimage.label(pr, st)
    if not k:
        return pr, np.zeros_like(pr)
    ids = np.arange(1, k + 1)
    rooted = np.zeros(k + 1, bool); rooted[np.unique(lab[band & pr])] = True; rooted[0] = False
    if not rooted.any():
        return pr, np.zeros_like(pr)
    cost = 1e-3 + (1 - np.clip(ev / E0, 0, 1)) ** 2
    cost[pr] = 1e-4; cost[~cm] = np.inf
    mcp = MCP_Geometric(cost, fully_connected=True)
    cum, _ = mcp.find_costs(np.argwhere(rooted[lab]))
    cmin = ndimage.minimum(cum, lab, ids); pos = ndimage.minimum_position(cum, lab, ids)
    size = ndimage.sum(pr, lab, ids)
    keep = rooted.copy(); bridge = np.zeros_like(pr); nj = nr = nk = 0
    for i in np.argsort(cmin):
        if rooted[i + 1]:
            continue
        if cmin[i] <= BUDGET * (BIG_FACTOR if size[i] >= BIG else 1):
            keep[i + 1] = True; nj += 1
            tb = np.array(mcp.traceback(pos[i])); bridge[tb[:, 0], tb[:, 1]] = True
        else:
            nr += 1; nk += size[i] >= BIG
    bridge &= ~pr
    bridge = ndimage.binary_dilation(bridge, iterations=2) & cm & ~pr  # vessel-like width
    info.update(pieces=int(k), rooted=int(rooted.sum()), joined=nj, removed=nr, removed_big=int(nk))
    return keep[lab] | bridge, bridge


def post(pd, stem, info=None, grow=True):
    info = {} if info is None else info
    p = pd["p"]
    cm, band, core, src = cornea(stem, p.shape); info["outline"] = src
    pg = np.maximum(p, pd["pf"]) if grow else p  # strongly brightened rendering: only to grow from what is already found
    cand = pg >= T_LO
    lab, k = ndimage.label(cand, np.ones((3, 3)))
    seeds = np.zeros(k + 1, bool); seeds[np.unique(lab[p >= T_HI])] = True; seeds[0] = False
    pr = seeds[lab]
    pr = (pr & (p >= T_FILL)) | ndimage.binary_dilation(skeletonize(pr), np.ones((3, 3)))  # no low-probability halo
    if cm is not None:
        pr &= cm
    pr = arcs(pr)
    lab, k = ndimage.label(pr, np.ones((3, 3)))
    if k:
        ids = range(1, k + 1); sz = ndimage.sum(pr, lab, ids); ok = sz >= MINC
        if core is not None:  # pieces lying in the widening strip only (bubble edges, limbal debris) are not corneal vessels
            ok &= ndimage.sum(core, lab, ids) >= 0.3 * sz
        pr = np.concatenate([[False], ok])[lab]
    if cm is None:
        return pr, np.zeros_like(pr)
    ev = np.maximum(pg, 0.3 * pd["ridge"])
    return connect(pr, ev, cm, band, info)


def post_v3(pa):
    pr = pa >= 0.6; lab, k = ndimage.label(pr)
    if k:
        sz = ndimage.sum(pr, lab, range(1, k + 1)); pr = np.concatenate([[False], sz >= 150])[lab]
    return pr


f18 = ImageFont.truetype("DejaVuSans.ttf", 18)
MAG, YEL = np.array((255, 0, 255)), np.array((255, 220, 0))


def overlay(s, pr, bridge, stem, poly=None):
    q = s[::2, ::2].astype(np.uint8); rgb = np.repeat(q[..., None], 3, -1)
    mm = pr[::2, ::2]; bb = ndimage.binary_dilation(bridge)[::2, ::2]
    rgb[mm] = (rgb[mm] * 0.45 + MAG * 0.55).astype(np.uint8); rgb[bb] = (rgb[bb] * 0.3 + YEL * 0.7).astype(np.uint8)
    im = Image.fromarray(rgb)
    if poly is not None:
        pts = [(x / (2 * F), y / (2 * F)) for x, y in poly]; ImageDraw.Draw(im).line(pts + [pts[0]], fill=(0, 200, 255), width=1)
    im.thumbnail((1400, 1400)); c = Image.new("RGB", (im.width, im.height + 34), "white"); c.paste(im, (0, 34))
    d = ImageDraw.Draw(c); d.text((8, 7), stem, fill="black", font=f18); x = 16 + d.textlength(stem, font=f18)
    for col, txt in (((255, 0, 255), "blood vessels (automatic, v4)"), ((255, 220, 0), "joined gap"), ((0, 200, 255), "cornea outline")):
        if txt == "cornea outline" and poly is None:
            continue
        d.rectangle([x, 9, x + 20, 25], fill=col, outline="black"); d.text((x + 26, 7), txt, fill="black", font=f18)
        x += 40 + d.textlength(txt, font=f18)
    return c


def u8(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


if DEV:
    dev = out / "dev"; dev.mkdir(exist_ok=True); cache = out / "cache5"; cache.mkdir(exist_ok=True)
    for stem in ("E27-457_C0001", "E27-458_C0001"):
        p_ = next((D / "Mathilde-Flatmounts").rglob(stem + ".tif")); s = gray(raw(p_))
        cf = cache / (stem + ".npz")
        if cf.exists():
            pd = dict(np.load(cf)); pd = {k: v.astype(np.float32) for k, v in pd.items()}
        else:
            pd = predict(s); np.savez_compressed(cf, **{k: v.astype(np.float16) for k, v in pd.items()})
        info = {}; pr, br = post(pd, stem, info); print(stem, info, "vessel px", int(pr.sum()), "v3-like px", int(post_v3(pd["pa"]).sum()), flush=True)
        poly, _ = polygon(stem)
        c = overlay(s, pr, br, stem, poly); c.save(dev / (stem + "_v4.png"))
        a = np.array(c); m = np.array(Image.open(CORR / (stem + "_legend.png")).convert("RGB")).astype(int)
        h, w = min(a.shape[0], m.shape[0]), min(a.shape[1], m.shape[1]); a = a[:h, :w]; m = m[:h, :w]
        for col in ((255, 215, 0), (0, 200, 255), (80, 255, 80), (255, 140, 0)):
            hit = (np.abs(m - np.array(col)).sum(-1) < 60); hit[:34] = False; a[hit] = col
        Image.fromarray(a).save(dev / (stem + "_v4_marks.png"))
        # half-scale views for close inspection
        big = np.repeat(s[..., None], 3, -1); big[pr] = big[pr] * 0.5 + MAG * 0.5; big[br] = YEL
        u8(big).save(dev / (stem + "_half.jpg"), quality=88)
        g2 = np.clip((s / 255.0) ** 0.5 * 255 * 1.3, 0, 255)  # brightened, as the author suggests
        u8(g2).save(dev / (stem + "_bright.jpg"), quality=88)
        u8(pd["ln"]).save(dev / (stem + "_ln.jpg"), quality=88)
        for k in ("pa", "pc", "pd", "pe", "pf", "ridge"):
            u8(pd[k] * 255).save(dev / (stem + f"_{k}.jpg"), quality=88)
    pairs = sorted({(q.parent.parent.name, q.name) for q in (D / "Dataset").glob("*/ground_trues/*.png") if (q.parent.parent / "images" / q.name).exists()})
    hold = [x for x in pairs if x[0] == "val"][:5]; res = {}
    for sdir, n in hold:
        s = gray(raw(D / "Dataset" / sdir / "images" / n)); g = label(D / "Dataset" / sdir / "ground_trues" / n); stem = Path(n).stem
        cf = cache / (stem + ".npz")
        if cf.exists():
            pd = {k: v.astype(np.float32) for k, v in np.load(cf).items()}
        else:
            pd = predict(s); np.savez_compressed(cf, **{k: v.astype(np.float16) for k, v in pd.items()})
        info = {}; pr, br = post(pd, stem, info); print(stem, info, flush=True)
        res.setdefault("v3-like (raw 0.6)", []).append(scores(post_v3(pd["pa"]), g)); res.setdefault("v4", []).append(scores(pr, g))
        res.setdefault("v4 without pf growth", []).append(scores(post(pd, stem, grow=False)[0], g))
        if len(res["v4"]) <= 2:
            big = np.repeat(np.clip(np.sqrt(s / 255.0) * 255, 0, 255)[..., None], 3, -1) * 0.6
            big[pr & g] = (255, 255, 255); big[pr & ~g] = (255, 60, 60); big[~pr & g] = (60, 120, 255); u8(big).save(dev / ("hold_" + stem + ".jpg"), quality=88)
            u8(np.sqrt(s / 255.0) * 255).save(dev / ("hold_" + stem + "_bright.jpg"), quality=88)
        for k in pd:
            if k[0] != "p" or k == "p":
                continue
            res.setdefault(k + " raw %.2f" % T_HI, []).append(scores(pd[k] >= T_HI, g))
        res.setdefault("fused raw %.2f" % T_HI, []).append(scores(pd["p"] >= T_HI, g))
    for k, v in res.items():
        print(k, "Dice %.3f prec %.3f rec %.3f | cl F1 %.3f prec %.3f rec %.3f" % tuple(np.mean(v, 0)), flush=True)
    sys.exit()

srcs = sorted((D / "Mathilde-Flatmounts").rglob("*_C0001*.tif")) + sorted((D / "Dataset").glob("*/images/*.png"))
seen = set(); log = {}
(out / "overlays").mkdir(exist_ok=True)
for p_ in srcs:
    if p_.stem in seen:
        continue
    seen.add(p_.stem)
    a = raw(p_); H, Wd = a.shape; s = gray(a)
    info = {}; pr, br = post(predict(s), p_.stem, info); log[p_.stem] = info; print(p_.stem, info, flush=True)
    full = np.zeros((H, Wd), bool); full[: H // F * F, : Wd // F * F] = np.kron(pr, np.ones((F, F), bool))
    folder = out / "masks" / p_.relative_to(D).parts[0]; folder.mkdir(parents=True, exist_ok=True)
    rgba = np.zeros((H, Wd, 4), np.uint8); rgba[full] = 255; rgba[..., 3] = 255
    Image.fromarray(rgba).save(folder / (p_.stem + ".png"))
    overlay(s, pr, br, p_.stem, polygon(p_.stem)[0]).save(out / "overlays" / (p_.stem + ".png"))
json.dump(log, open(out / "log.json", "w"), indent=1)
print(len(seen), "images done", flush=True)
