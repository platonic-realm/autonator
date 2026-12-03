"""Quantitative GBM evaluation: our delivered labels (delivery3d_v4) against the three experts (Chris, David, Robin)
on the expert test crops, with expert-vs-expert agreement as the reference.

The expert files are 6 x 4 x 512 x 512 crops (channels 0-2 stains, channel 3 label > 0) of our 2048 x 2048 volumes.
Each expert file is placed in our volume by normalised cross-correlation of its stain channels against our raw
stains, searched around a given placement (z +-2, y/x +-12 px); an expert file is used only if its stains match ours
(mean NCC >= 0.9), otherwise the volume is reported as not located.

Metrics, 3D over the crop (6 slices): Dice, IoU; Dice after dilating both masks by 2 px in-plane; mean surface
distance and HD95 (per slice in-plane, symmetric, px); precision/recall vs the expert majority (2 of 3), strict and
within 2 px. Pooled = counts summed over the volumes.

gbm_vs_experts.py <out dir>   (writes metrics.csv, metrics.json, one PNG per volume)"""
import glob, json, sys
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage
from autonator_lab import paths

D = paths.GBM_DATA
OURS = D / "delivery3d_v4"
EXPERTS = ("Chris", "David", "Robin")
# expert key -> (our volume stem, z0, y0, x0) found with scripts/gbm_locate_expert_crops.py
PLACE = {"AUY380.Series004": ("NCW.AUY380.6D.20231120.lif_-_Series004", 3, 595, 438),
         "BDP669.Series008": ("NCW.BDP669.72h50C.20231023.lif_-_Series008", 3, 612, 1203),
         "CKM105.Series002": ("NCW.CKM105.Series002", None, None, None)}  # not found in our volume (see search)
TOL = 2
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)


def zs(a):
    a = a.astype(np.float32); return (a - a.mean()) / (a.std() + 1e-6)


def place(e, raw, z0, y0, x0, r=12, rz=2):
    """Best (ncc, z0, y0, x0) of expert stains e (Z,3,512,512) in raw (Z,3,H,W) near the given placement."""
    n, h, w = e.shape[0], e.shape[-2], e.shape[-1]
    ref = [zs(e[n // 2, c]) for c in range(3)]
    best = (-1, None, None, None)
    for dz in range(-rz, rz + 1):
        z = z0 + dz + n // 2
        if not 0 <= z < len(raw) or z0 + dz < 0 or z0 + dz + n > len(raw): continue
        win = raw[z, :, max(y0 - r, 0):y0 + r + h, max(x0 - r, 0):x0 + r + w].astype(np.float32)
        for dy in range(win.shape[1] - h + 1):
            for dx in range(win.shape[2] - w + 1):
                s = (ref[1] * zs(win[1, dy:dy + h, dx:dx + w])).mean()  # collagen IV channel
                if s > best[0]:
                    best = (s, z0 + dz, max(y0 - r, 0) + dy, max(x0 - r, 0) + dx)
    s, z, y, x = best
    full = np.mean([(zs(e[k, c]) * zs(raw[z + k, c, y:y + h, x:x + w])).mean() for k in range(n) for c in range(3)])
    return float(full), z, y, x


def dice(a, b):
    s = a.sum() + b.sum(); return float(2 * (a & b).sum() / s) if s else float("nan")


def iou(a, b):
    u = (a | b).sum(); return float((a & b).sum() / u) if u else float("nan")


def dil(m, k=TOL):
    st = np.zeros((3, 3, 3), bool); st[1] = ndimage.generate_binary_structure(2, 1)
    return ndimage.binary_dilation(m, st, iterations=k) if k else m


def surf_dists(a, b):
    """Distances (px, in-plane) from the boundary of a to the nearest pixel of b, per slice; slices where either
    is empty are skipped."""
    out = []
    for za, zb in zip(a, b):
        if not za.any() or not zb.any(): continue
        bd = za & ~ndimage.binary_erosion(za)
        out.append(ndimage.distance_transform_edt(~zb)[bd])
    return np.concatenate(out) if out else np.zeros(0)


def pair(a, b):
    da, db = surf_dists(a, b), surf_dists(b, a); d = np.concatenate([da, db])
    return {"dice": dice(a, b), "iou": iou(a, b), "dice_tol2": dice(dil(a), dil(b)),
            "msd": float(d.mean()) if d.size else float("nan"), "hd95": float(np.percentile(d, 95)) if d.size else float("nan"),
            "_counts": [int((a & b).sum()), int(a.sum()), int(b.sum()), int((a | b).sum()), int((dil(a) & dil(b)).sum()),
                        int(dil(a).sum()), int(dil(b).sum())], "_d": d}


def prec_rec(p, g):
    return {"precision": float((p & g).sum() / max(p.sum(), 1)), "recall": float((p & g).sum() / max(g.sum(), 1)),
            "precision_tol2": float((p & dil(g)).sum() / max(p.sum(), 1)), "recall_tol2": float((g & dil(p)).sum() / max(g.sum(), 1)),
            "_c": [int((p & g).sum()), int(p.sum()), int(g.sum()), int((p & dil(g)).sum()), int((g & dil(p)).sum())]}


def stretch(c):
    lo, hi = np.percentile(c, [1, 99.7]); return np.clip((c.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1)


def figure(name, rgb, masks, agree, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cols = {"ours": (1, 1, 0), "Chris": (0, 1, 0.3), "David": (1, 0.5, 0), "Robin": (0.3, 0.8, 1)}
    fig, ax = plt.subplots(1, 6, figsize=(30, 5.6))
    ax[0].imshow(rgb); ax[0].set_title(f"{name}: raw (R nephrin, G collagen IV, B WGA)")
    for i, (k, m) in enumerate(masks.items(), 1):
        o = rgb * 0.75; o[m] = 0.35 * o[m] + 0.65 * np.array(cols[k]); ax[i].imshow(np.clip(o, 0, 1)); ax[i].set_title(k)
    ax[5].imshow(agree); ax[5].set_title("ours vs majority: white both, magenta ours only, green majority only")
    for a in ax: a.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


rows, pooled, located = [], {}, {}
for key, (stem, z0, y0, x0) in PLACE.items():
    raw = tifffile.imread(OURS / f"full_tif/{stem}_gbm.tif")[:, :3]
    lab = tifffile.imread(OURS / f"label_tif/{stem}_gbm_label.tif") > 0
    ex, pl = {}, {}
    for who in EXPERTS:
        e = tifffile.imread(glob.glob(str(D / f"ds_test_labeled/ds_test_labeled/{who}/*{key}*.tif"))[0])
        if z0 is None:
            pl[who] = (float("nan"), None, None, None); continue
        pl[who] = place(e[:, :3], raw, z0, y0, x0)
        ex[who] = e[:, 3] > 0
    print(key, "placements (ncc, z0, y0, x0):", pl, flush=True)
    located[key] = {w: list(map(lambda v: v if v is None else float(v), p)) for w, p in pl.items()}
    if z0 is None or min(p[0] for p in pl.values()) < 0.9:
        print(key, "NOT LOCATED in our volume: skipped", flush=True); continue
    # common frame: Chris's placement; others shifted into it
    _, fz, fy, fx = pl["Chris"]; n, h, w = ex["Chris"].shape
    for who in EXPERTS:
        _, z, y, x = pl[who]
        if (z, y, x) != (fz, fy, fx):
            m = np.zeros_like(ex[who]); dz, dy, dx = z - fz, y - fy, x - fx
            src = ex[who][max(-dz, 0):n - max(dz, 0), max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]
            m[max(dz, 0):max(dz, 0) + src.shape[0], max(dy, 0):max(dy, 0) + src.shape[1], max(dx, 0):max(dx, 0) + src.shape[2]] = src
            ex[who] = m
    ours = lab[fz:fz + n, fy:fy + h, fx:fx + w]
    maj = (ex["Chris"].astype(int) + ex["David"] + ex["Robin"]) >= 2
    M = {"ours": ours, **ex, "majority": maj}
    pairs = [("ours", w) for w in EXPERTS] + [("Chris", "David"), ("Chris", "Robin"), ("David", "Robin")] + \
            [("ours", "majority")] + [(w, "majority") for w in EXPERTS]
    for a, b in pairs:
        r = pair(M[a], M[b]); r.update(prec_rec(M[a], M[b]))
        pc = pooled.setdefault((a, b), {"c": np.zeros(7, np.int64), "pc": np.zeros(5, np.int64), "d": []})
        pc["c"] += r.pop("_counts"); pc["pc"] += r.pop("_c"); pc["d"].append(r.pop("_d"))
        rows.append({"volume": key, "a": a, "b": b, **{k: round(v, 4) for k, v in r.items()}})
    fr = {k: round(float(v.mean()), 4) for k, v in M.items()}
    print(key, "foreground fraction", fr, flush=True)
    rows.append({"volume": key, "a": "foreground_fraction", "b": "", **fr})
    zm = n // 2
    rgb = np.stack([stretch(raw[fz + zm, c, fy:fy + h, fx:fx + w]) for c in range(3)], -1)
    ag = np.zeros((h, w, 3)); o, g = ours[zm], maj[zm]
    ag[o & g] = 1; ag[o & ~g] = (1, 0, 1); ag[~o & g] = (0, 1, 0)
    figure(key, rgb, {"ours": ours[zm], **{w: ex[w][zm] for w in EXPERTS}}, ag, out / f"gbm_vs_experts_{key}.png")

for (a, b), pc in pooled.items():
    i, sa, sb, u, ti, ta, tb = pc["c"]; tp, sp, sg, ptol, gtol = pc["pc"]; d = np.concatenate(pc["d"])
    rows.append({"volume": "pooled", "a": a, "b": b, "dice": round(2 * i / (sa + sb), 4), "iou": round(i / u, 4),
                 "dice_tol2": round(2 * ti / (ta + tb), 4), "msd": round(float(d.mean()), 4), "hd95": round(float(np.percentile(d, 95)), 4),
                 "precision": round(tp / sp, 4), "recall": round(tp / sg, 4), "precision_tol2": round(ptol / sp, 4), "recall_tol2": round(gtol / sg, 4)})
keys = ["volume", "a", "b", "dice", "iou", "dice_tol2", "msd", "hd95", "precision", "recall", "precision_tol2", "recall_tol2"]
with open(out / "metrics.csv", "w") as f:
    f.write(",".join(keys) + "\n")
    for r in rows:
        if r["a"] == "foreground_fraction": continue
        f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
json.dump({"placements": located, "rows": rows}, open(out / "metrics.json", "w"), indent=1)
for r in rows:
    print(r)
