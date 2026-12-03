"""Score frozen annotations against ground truth. evaluate_all.py <out json> nuclei:<name>=<pred dir> ... tumseg:<name>=<mask dir>"""
import json, sys
from pathlib import Path
import numpy as np
from autonator_lab.histo_miner import data, evaluate as ev

out = Path(sys.argv[1]); res = {}
patches = data.patches()
for spec in sys.argv[2:]:
    kind, rest = spec.split(":", 1); name, d = rest.split("=", 1); d = Path(d)
    name = f"{kind}:{name}"
    assert name not in res, f"duplicate result name {name}"
    if kind == "nuclei":
        res[name] = {split: ev.score_nuclei(d, [p for p in patches if p.split == split]) for split in ("Train", "Val")}
        res[name]["All"] = ev.score_nuclei(d, patches)
        print(name, {k: round(v, 3) for k, v in res[name]["All"].items() if isinstance(v, float)}, flush=True)
    elif kind == "tumseg":
        present = ev.tumour_present_csv(); rows = []
        I = U = 0; Ib = Ub = 0
        for split in ("Train", "Val"):
            for p in sorted((data.TUMSEG / split / "images").glob("*.tif")):
                g = ev.tumseg_gt(p.stem, split); vals = np.unique(g)
                gt = g > 0 if set(vals.tolist()) <= {0, 1, 255} else g == g.max()
                pr = np.load(d / f"{p.stem}.npy") > 0
                assert pr.shape == gt.shape, (p.stem, pr.shape, gt.shape)
                i = (gt & pr).sum(); u = (gt | pr).sum()
                ib = (~gt & ~pr).sum(); ub = (~gt | ~pr).sum()
                I += i; U += u; Ib += ib; Ub += ub
                rows.append({"slide": p.stem, "split": split, "gt_values": vals.tolist()[:5], "gt_tumour_px": int(gt.sum()),
                             "pred_tumour_px": int(pr.sum()), "iou": float(i / u) if u else float("nan"),
                             "dice": float(2 * i / (gt.sum() + pr.sum())) if (gt.sum() + pr.sum()) else float("nan"),
                             "csv_tumour": present.get(p.stem), "pred_any": bool(pr.any())})
        ious = [r["iou"] for r in rows if not np.isnan(r["iou"])]
        res[name] = {"pooled_tumour_iou": I / U, "pooled_background_iou": Ib / Ub, "pooled_miou": (I / U + Ib / Ub) / 2,
                     "mean_slide_iou_over_slides_with_tumour_or_pred": float(np.mean(ious)),
                     "mean_slide_dice": float(np.nanmean([r["dice"] for r in rows])),
                     "presence_accuracy_vs_csv": float(np.mean([r["pred_any"] == r["csv_tumour"] for r in rows if r["csv_tumour"] is not None])),
                     "slides": rows}
        print(name, {k: round(v, 3) for k, v in res[name].items() if isinstance(v, float)}, flush=True)
json.dump(res, open(out, "w"), indent=1)
