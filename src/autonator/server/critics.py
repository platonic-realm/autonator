"""Critic rounds: a rubric written before annotating, samples drawn by the server, scores from independent critics."""
from __future__ import annotations

import json
import time

import numpy as np

from autonator import render
from autonator.server.core import as_image, get_task, tool, view_image


def _cdir(t):
    d = t.root / "critics"
    d.mkdir(exist_ok=True)
    return d


@tool
def critic_rubric(task: str, rubric: str | None = None) -> str:
    """Set (if given) and return the rubric critics score against. Write it before annotating."""
    t = get_task(task)
    p = _cdir(t) / "rubric.md"
    if rubric is not None:
        if p.exists():
            (_cdir(t) / f"rubric_{int(time.time())}.md").write_text(p.read_text())
        p.write_text(rubric)
    return p.read_text() if p.exists() else "no rubric yet"


@tool
def critic_sample(task: str, n: int = 12, size: int = 192, within_class: str | None = None,
                  region: list[list[int]] | None = None, seed: int | None = None, views: list[str] | None = None,
                  centers: list[list[int]] | None = None) -> list:
    """Start a critic round: draw n items (labelled places and random places inside `region`, a box
    [[start, stop] per spatial axis], default the whole task; with within_class only places of that class).
    Each item is shown in the task's critic views, or `views` ("xy", "xz", "yz"; raw left, labels right). Returns the round number and the
    item images; give them to independent critics, who score each with critic_score. centers: fixed item
    centres instead of a random draw (to re-score the same places across rounds, or to calibrate critics on
    reference labels)."""
    t = get_task(task)
    rng = np.random.default_rng(seed)
    box = [slice(a, b) for a, b in region] if region else [slice(0, n_) for n_ in t.shape]
    items = []
    tries = 0
    want_lab = n - n // 3
    h = size // 2
    if centers:
        items = [{"item": k + 1, "center": [int(v) for v in c], "labelled_pick": None} for k, c in enumerate(centers)]
    while not centers and len(items) < n and tries < 200 * n:
        tries += 1
        c = [int(rng.integers(s.start, s.stop)) for s in box]
        need = len(items) < want_lab
        h = size // 2
        if need:  # a labelled place: look in a small block around c
            b = tuple(slice(max(0, x - 16), x + 16) for x in c)
            sem = np.asarray(t.semantic[b])
            ok = (sem == t.class_value(within_class)) if within_class else sem > 0
            if not ok.any():
                continue
            k = np.argwhere(ok)[len(np.argwhere(ok)) // 2]
            c = [bb.start + int(kk) for bb, kk in zip(b, k)]
        items.append({"item": len(items) + 1, "center": c, "labelled_pick": need})
    rounds = sorted(_cdir(t).glob("round_*"))
    r = len(rounds) + 1
    rd = _cdir(t) / f"round_{r:03d}"
    rd.mkdir()
    vlist = views or t.spec.critic_views
    out = [f"critic round {r}: {len(items)} items, views {vlist}"]
    for it in items:
        ims = []
        for vname in vlist if len(t.shape) == 3 else ["xy"]:
            axis = {"xy": "z", "xz": "y", "yz": "x"}[vname]
            if len(t.shape) == 3:
                ai = t.spatial.index(axis)
                rest = [j for j in range(3) if j != ai]
                reg = [it["center"][rest[0]] - h, it["center"][rest[1]] - h, it["center"][rest[0]] + h, it["center"][rest[1]] + h]
                im = view_image(t, axis, it["center"][ai], reg, "semantic", "fill", True, note=f"item {it['item']} {vname}")
            else:
                reg = [it["center"][0] - h, it["center"][1] - h, it["center"][0] + h, it["center"][1] + h]
                im = view_image(t, None, None, reg, "semantic", "fill", True, note=f"item {it['item']}")
            p = rd / f"item{it['item']:02d}_{vname}.jpg"
            p.write_bytes(render.jpeg(im))
            ims.append(as_image(im))
        it["views"] = vlist
        out += [f"item {it['item']} at {it['center']}"] + ims
    (rd / "items.json").write_text(json.dumps(items))
    return out


@tool
def critic_score(task: str, round: int, item: int, outline: float, classes: float, completeness: float,
                 reasons: str, critic: str) -> str:
    """Record one critic's scores (0-10) for one item: outline (boundaries), classes (right class), completeness
    (nothing missed or extra), with reasons and locations for every deduction. critic: the critic's name."""
    t = get_task(task)
    rd = _cdir(t) / f"round_{round:03d}"
    with open(rd / "scores.jsonl", "a") as f:
        f.write(json.dumps({"item": item, "outline": outline, "classes": classes, "completeness": completeness,
                            "reasons": reasons, "critic": critic, "time": time.time()}) + "\n")
    return "recorded"


@tool
def critic_summary(task: str, round: int | None = None) -> str:
    """Scores per round: mean, lowest item, and whether it meets the bar (mean >= 9 and no item below 7)."""
    return round_summary(task, round)


def round_summary(task: str, round: int | None = None) -> str:
    """The text of critic_summary, also shown by the web view (which must not log a tool call per page)."""
    t = get_task(task)
    out = []
    for rd in sorted(_cdir(t).glob("round_*")):
        r = int(rd.name.split("_")[1])
        if round is not None and r != round:
            continue
        p = rd / "scores.jsonl"
        if not p.exists():
            out.append(f"round {r}: no scores")
            continue
        rows = [json.loads(x) for x in p.read_text().splitlines()]
        per = {}
        for x in rows:
            per.setdefault(x["item"], []).append((x["outline"] + x["classes"] + x["completeness"]) / 3)
        items = {k: float(np.mean(v)) for k, v in per.items()}
        mean, low = float(np.mean(list(items.values()))), min(items.values())
        out.append(f"round {r}: {len(rows)} scores from {len({x['critic'] for x in rows})} critics on {len(items)} "
                   f"items; mean {mean:.2f}, lowest {low:.2f} (item {min(items, key=items.get)}); "
                   f"{'MEETS' if mean >= 9 and low >= 7 else 'below'} the bar")
    return "\n".join(out) or "no rounds"
