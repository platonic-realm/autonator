"""Scoring against Histo-Miner ground truth. The ONLY module that reads ground truth; run after the annotation is
frozen (git tag annotation-frozen-*)."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from autonator_lab.histo_miner import data

Image.MAX_IMAGE_PIXELS = None
CLASSES = ["granulocyte", "lymphocyte", "plasma", "stromal", "tumor"]  # 1..5


def gt_tile(p: data.Patch) -> tuple[np.ndarray, np.ndarray]:
    inst = np.load(data.NUCSEG / p.split / "InstanceMaps" / f"{p.name}.npy")
    cls = np.load(data.NUCSEG / p.split / "ClassMaps" / f"{p.name}.npy")
    return np.squeeze(inst).astype(np.int64), np.squeeze(cls).astype(np.int64)


def instance_class(inst: np.ndarray, cls: np.ndarray) -> dict[int, int]:
    """Majority class per instance (Histo-Miner takes the centroid value; majority is robust to that)."""
    out = {}
    ids = inst.ravel(); cs = cls.ravel()
    m = ids > 0
    if not m.any():
        return out
    pairs = np.stack([ids[m], cs[m]], 1)
    u, cnt = np.unique(pairs, axis=0, return_counts=True)
    for (i, c), n in zip(u, cnt):
        if c == 0:
            continue
        if i not in out or n > out[i][1]:
            out[i] = (c, n)
    return {i: v[0] for i, v in out.items()}


def match(gt: np.ndarray, pr: np.ndarray):
    """Unique IoU>0.5 matching. Returns list of (gt id, pred id, iou), unmatched gt ids, unmatched pred ids."""
    g_ids = [i for i in np.unique(gt) if i]; p_ids = [i for i in np.unique(pr) if i]
    if not g_ids or not p_ids:
        return [], g_ids, p_ids
    m = (gt > 0) & (pr > 0)
    pairs, inter = np.unique(np.stack([gt[m], pr[m]], 1), axis=0, return_counts=True)
    ga = dict(zip(*np.unique(gt[gt > 0], return_counts=True))); pa = dict(zip(*np.unique(pr[pr > 0], return_counts=True)))
    matched = []
    for (g, p), n in zip(pairs, inter):
        iou = n / (ga[g] + pa[p] - n)
        if iou > 0.5:
            matched.append((int(g), int(p), float(iou)))
    mg = {g for g, _, _ in matched}; mp = {p for _, p, _ in matched}
    return matched, [g for g in g_ids if g not in mg], [p for p in p_ids if p not in mp]


def pq(tp_iou: list[float], fp: int, fn: int) -> float:
    tp = len(tp_iou)
    if tp + fp + fn == 0:
        return float("nan")
    return float(sum(tp_iou) / (tp + 0.5 * fp + 0.5 * fn))


def score_nuclei(pred_dir: Path, patches: list[data.Patch]) -> dict:
    """pred_dir/<split>/InstanceMaps|ClassMaps/<name>.npy"""
    agg = {"tp": 0, "fp": 0, "fn": 0, "iou": 0.0}
    cls_agg = {c: {"iou": [], "fp": 0, "fn": 0} for c in range(1, 6)}
    per_patch_bpq, per_patch_cpq = [], {c: [] for c in range(1, 6)}
    conf = np.zeros((6, 6), int)  # gt class x pred class over matched nuclei
    for p in patches:
        gi, gc = gt_tile(p)
        pi = np.load(pred_dir / p.split / "InstanceMaps" / f"{p.name}.npy").astype(np.int64)
        pc = np.load(pred_dir / p.split / "ClassMaps" / f"{p.name}.npy").astype(np.int64)
        gcls, pcls = instance_class(gi, gc), instance_class(pi, pc)
        mt, ug, up = match(gi, pi)
        agg["tp"] += len(mt); agg["fp"] += len(up); agg["fn"] += len(ug); agg["iou"] += sum(i for _, _, i in mt)
        per_patch_bpq.append(pq([i for _, _, i in mt], len(up), len(ug)))
        for g, q, _ in mt:
            conf[gcls.get(g, 0), pcls.get(q, 0)] += 1
        for c in range(1, 6):
            tp_iou = [i for g, q, i in mt if gcls.get(g) == c and pcls.get(q) == c]
            fp = sum(1 for q in pcls if pcls[q] == c) - len(tp_iou)
            fn = sum(1 for g in gcls if gcls[g] == c) - len(tp_iou)
            cls_agg[c]["iou"] += tp_iou; cls_agg[c]["fp"] += fp; cls_agg[c]["fn"] += fn
            if fp + fn + len(tp_iou) > 0:
                per_patch_cpq[c].append(pq(tp_iou, fp, fn))
    tp, fp, fn = agg["tp"], agg["fp"], agg["fn"]
    res = {"n_patches": len(patches), "gt_nuclei": tp + fn, "pred_nuclei": tp + fp,
           "detection_f1": 2 * tp / max(2 * tp + fp + fn, 1), "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
           "bpq_dataset": agg["iou"] / max(tp + 0.5 * fp + 0.5 * fn, 1e-9), "bpq_patch_mean": float(np.nanmean(per_patch_bpq))}
    m = conf[1:, 1:]
    res["classification_accuracy_matched"] = float(np.trace(m) / max(m.sum(), 1))
    for c in range(1, 6):
        name = CLASSES[c - 1]
        res[f"pq_dataset_{name}"] = pq(cls_agg[c]["iou"], cls_agg[c]["fp"], cls_agg[c]["fn"])
        res[f"pq_patch_mean_{name}"] = float(np.nanmean(per_patch_cpq[c])) if per_patch_cpq[c] else float("nan")
        tpc = m[c - 1, c - 1]; prec = tpc / max(m[:, c - 1].sum(), 1); rec = tpc / max(m[c - 1].sum(), 1)
        res[f"f1_matched_{name}"] = float(2 * prec * rec / max(prec + rec, 1e-9))
    res["mpq_dataset"] = float(np.nanmean([res[f"pq_dataset_{n}"] for n in CLASSES]))
    res["mpq_patch_mean"] = float(np.nanmean([res[f"pq_patch_mean_{n}"] for n in CLASSES]))
    res["mean_f1_matched"] = float(np.mean([res[f"f1_matched_{n}"] for n in CLASSES]))
    res["confusion_matched_gt_rows_pred_cols"] = conf.tolist()
    return res


def tumseg_gt(name: str, split: str) -> np.ndarray:
    a = np.asarray(Image.open(data.TUMSEG / split / "annotations" / f"{name}.png"))
    if a.ndim == 3:
        a = a[..., 0]
    return a


def tumour_present_csv() -> dict[str, bool]:
    with open(data.ROOT / "raw" / "TumSeg_PatientID.csv") as f:
        return {r["WSI_sample"]: r["Tumor"].strip().lower() == "yes" for r in csv.DictReader(f, delimiter=";")}
