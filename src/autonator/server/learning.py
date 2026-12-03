"""Learning from labels in a task: a head on frozen SAM 2.1 features (train_head, predict_head) and end-to-end
models (train_model, apply_model). Training and applying run as background jobs."""
from __future__ import annotations

import json
import threading
import time
import traceback

import numpy as np
from scipy import ndimage

from autonator import models, render
from autonator.server.core import (CANDIDATES, JOBS, candidate_on_plane, candidate_view, get_task, locate_plane,
                                   new_candidate, next_job_id, tool)


def _training_tiles(t, regions, axis, class_names, ignore_class, margin, per_region, rng):
    from autonator import learn
    T = learn.TILE
    vals = [t.class_value(c) for c in class_names]
    ign = t.class_value(ignore_class) if ignore_class else None
    tiles, targets, valid = [], [], []
    for reg in regions:
        box = tuple(slice(a, b) for a, b in reg)
        sem = np.asarray(t.semantic[box])
        img = t.image(box)
        if len(t.shape) == 3:
            ai = t.spatial.index(axis)
            sem, img = np.moveaxis(sem, ai, 0), np.moveaxis(img, ai, 0)
        else:
            sem, img = sem[None], img[None]
        lo, hi = np.percentile(img, [0.5, 99.5])
        img = np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        lab = np.isin(sem, vals)
        planes = [i for i in range(len(sem)) if lab[i].sum() > 50]
        for i in rng.choice(planes, size=min(per_region, len(planes)), replace=False) if planes else []:
            pl, sm = img[i], sem[i]
            H, W = pl.shape
            if H < T or W < T:
                py, px = max(0, T - H), max(0, T - W)
                pl = np.pad(pl, ((0, py), (0, px)), mode="reflect")
                sm = np.pad(sm, ((0, py), (0, px)), constant_values=ign if ign is not None else 65535)
                H, W = pl.shape
            ys, xs = np.nonzero(np.isin(sm, vals))
            c = rng.integers(len(ys))
            y0, x0 = int(np.clip(ys[c] - T // 2, 0, H - T)), int(np.clip(xs[c] - T // 2, 0, W - T))
            s_ = sm[y0:y0 + T, x0:x0 + T]
            tgt = np.zeros(s_.shape, np.int64)
            for k, v in enumerate(vals, 1):
                tgt[s_ == v] = k
            ok = np.ones(s_.shape, bool) if margin is None else ndimage.binary_dilation(
                ndimage.binary_fill_holes(ndimage.binary_closing(tgt > 0, iterations=3)), iterations=margin)
            ok &= s_ != 65535
            if ign is not None:
                ok &= s_ != ign
            tiles.append(pl[y0:y0 + T, x0:x0 + T])
            targets.append(tgt)
            valid.append(ok)
    return np.stack(tiles), np.stack(targets), np.stack(valid)


@tool
def train_head(task: str, name: str, class_names: list[str], regions: list[list[list[int]]], axis: str | None = None,
               ignore_class: str | None = None, margin: int | None = 15, tiles_per_region: int = 25,
               steps: int = 1500) -> str:
    """Fine-tune: train a per-pixel head on frozen SAM 2.1 features from labels already in the task (e.g. the
    user's examples brought in with import_labels, or the agent's accepted labels). regions: boxes
    [[start, stop] per spatial axis] holding the labels; axis: the planes to learn from (for 3D, the plane the
    labels were drawn in). Loss only within `margin` pixels of labelled structures (None: everywhere), so
    unlabelled objects in an example box are not learned as background; ignore_class is excluded. Runs in the
    background; poll job_status. Then use predict_head."""
    t = get_task(task)
    for c in class_names:
        t.class_value(c)
    jid = next_job_id()
    JOBS[jid] = {"task": task, "name": name, "state": "preparing", "log": [], "started": time.time()}

    def run():
        from autonator import learn
        try:
            rng = np.random.default_rng(0)
            X, Y, V = _training_tiles(t, regions, axis, class_names, ignore_class, margin, tiles_per_region, rng)
            JOBS[jid].update(state="training", tiles=len(X))
            head, rec = learn.train(X, Y, V, len(class_names) + 1, steps=steps,
                                    log=lambda s_, r: JOBS[jid]["log"].append(
                                        f"step {s_}: train {r['train_loss'][-1][1]:.3f}"
                                        + (f", val {r['val_loss'][-1][1]:.3f}" if r["val_loss"] else "")))
            d = t.root / "models"
            d.mkdir(exist_ok=True)
            learn.save(head, d / f"{name}.pt", {"classes": class_names, "axis": axis, "regions": regions,
                                                 "margin": margin, "record": rec})
            JOBS[jid].update(state="done", record={k: v for k, v in rec.items() if k != "train_loss"})
        except Exception as e:
            JOBS[jid].update(state="failed", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])

    threading.Thread(target=run, daemon=True).start()
    return f"training job {jid} started (model {name!r}); poll job_status({jid})"


@tool
def job_status(job: int) -> str:
    """State and progress of a background job (training)."""
    j = JOBS[job]
    return json.dumps({k: (v[-8:] if k == "log" else v) for k, v in j.items() if k != "trace"}, default=str, indent=1)


@tool
def list_models(task: str) -> str:
    """Trained heads of a task, with their classes and training record."""
    from autonator import learn
    t = get_task(task)
    out = []
    for p in sorted((t.root / "models").glob("*.pt")) if (t.root / "models").exists() else []:
        _, meta = learn.load(p)
        r = meta["record"]
        out.append(f"{p.stem}: classes {meta['classes']}, axis {meta['axis']}, {r['tiles']} tiles, "
                   f"final val loss {r['val_loss'][-1][1] if r['val_loss'] else 'n/a'}")
    return "\n".join(out) or "no models"


@tool
def train_model(task: str, name: str, class_names: list[str], regions: list[list[list[int]]], axis: str | None = None,
                kind: str = "unet", ignore_class: str | None = None, margin: int | None = 15, context: int = 2,
                steps: int = 4000, exclude_unlabelled_objects: bool = False, p_labelled: float = 0.85) -> str:
    """Fine-tune end to end on labels in the task (for structures frozen SAM features cannot resolve, such as
    thin membranes): kind "sam_lora" (SAM 2.1 encoder with LoRA adapters + a full-resolution head) or "unet"
    (small 2.5D U-Net from scratch). Uses every labelled plane along axis inside the regions, with the plane
    and `context` neighbours on each side as input. Loss only within margin pixels of labelled structures
    (None: everywhere); ignore_class excluded. exclude_unlabelled_objects: also leave out of the loss every
    instance object that has no labels in the region (e.g. neighbouring organelles the expert did not label),
    so a wide margin can teach background without teaching that unlabelled objects are background. p_labelled:
    share of training tiles centred on labelled pixels (lower it for large regions, so background is seen). Runs in the
    background; poll job_status; then apply_model."""
    t = get_task(task)
    vals = [t.class_value(c) for c in class_names]
    ign = t.class_value(ignore_class) if ignore_class else None
    jid = next_job_id()
    JOBS[jid] = {"task": task, "name": name, "kind": kind, "state": "preparing", "log": [], "started": time.time()}

    def run():
        from autonator import finetune
        try:
            items = []
            for reg in regions:
                box = tuple(slice(a, b) for a, b in reg)
                sem, img = np.asarray(t.semantic[box]), t.image(box)
                if len(t.shape) == 3:
                    ai = t.spatial.index(axis)
                    sem, img = np.moveaxis(sem, ai, 0), np.moveaxis(img, ai, 0)
                else:
                    sem, img = sem[None], img[None]
                lo, hi = np.percentile(img, [0.5, 99.5])
                img = np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
                tgt = np.zeros(sem.shape, np.int64)
                for k, v in enumerate(vals, 1):
                    tgt[sem == v] = k
                ok = np.ones(sem.shape, bool) if margin is None else np.stack([ndimage.binary_dilation(
                    ndimage.binary_fill_holes(ndimage.binary_closing(p > 0, iterations=3)), iterations=margin) for p in tgt])
                if ign is not None:
                    ok &= sem != ign
                if exclude_unlabelled_objects:
                    ins = np.asarray(t.instances[box])
                    ins = np.moveaxis(ins, t.spatial.index(axis), 0) if len(t.shape) == 3 else ins[None]
                    lab_ids = set(np.unique(ins[tgt > 0]).tolist()) - {0}
                    other = np.isin(ins, [i for i in np.unique(ins) if i and i not in lab_ids])
                    ok &= ~np.stack([ndimage.binary_dilation(o, iterations=6) for o in other])
                items.append((img, tgt, ok))
            JOBS[jid]["state"] = "training"
            net, rec = finetune.train(items, len(vals) + 1, kind=kind, d=context, steps=steps, p_labelled=p_labelled,
                                      log=lambda s_, r: JOBS[jid]["log"].append(f"step {s_}: loss {r['loss'][-1][1]}"))
            d = t.root / "models"
            d.mkdir(exist_ok=True)
            finetune.save(net, d / f"{name}.pt", {"classes": class_names, "axis": axis, "regions": regions,
                                                  "record": rec, "end_to_end": True})
            JOBS[jid].update(state="done", record={k: v for k, v in rec.items() if k != "loss"})
        except Exception as e:
            JOBS[jid].update(state="failed", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])

    threading.Thread(target=run, daemon=True).start()
    return f"training job {jid} started ({kind}, model {name!r}); poll job_status({jid})"


_nets: dict[tuple, object] = {}


def _net(t, name):
    from autonator import finetune
    key = (t.spec.name, name)
    if key not in _nets:
        _nets[key] = finetune.load(t.root / "models" / f"{name}.pt")
    return _nets[key]


@tool
def apply_model(task: str, name: str | list[str], class_name: str, axis: str | None = None, objects: list[int] | None = None,
                boxes: list[list[list[int]]] | None = None, threshold: float = 0.5, within_object_px: int | None = 3,
                margin: int = 8, replace: bool = False, skip_objects: list[int] | None = None,
                smooth_planes: int = 0, ridge_gate: float = 0.0, thin_width: int = 0, min_size: int = 0) -> str:
    """Run an end-to-end model (train_model) over many places and write class_name into the labels, as a
    background job (name: one model, or a list whose probabilities are averaged): either inside instance objects (objects: ids, or [] for all; the prediction is kept within
    within_object_px pixels of the object's mask) or over boxes [[start, stop] per spatial axis]. Planes along
    axis. replace=True first clears class_name inside the object region (so an earlier run does not remain);
    skip_objects: ids left untouched (e.g. objects with expert labels). Post-processing for thin structures:
    smooth_planes k averages probabilities over planes i-k..i+k; ridge_gate keeps pixels only where the ridge
    filter (dark lines, sigma 2.5, smoothing 2) is at least this value; min_size drops smaller components per
    plane; thin_width w replaces the result with its skeleton dilated w pixels (a fixed line width). Each object or box is one edit
    (undo-able). Poll job_status; inspect results with view/critic_sample."""
    t = get_task(task)
    v = t.class_value(class_name)
    names = [name] if isinstance(name, str) else list(name)
    nets = [_net(t, n_) for n_ in names]
    ks = [m_["classes"].index(class_name) + 1 for _, m_ in nets]
    if boxes is None:
        bb = t.bboxes()
        ids = sorted(bb) if not objects else objects
        work = [("object", i, bb[i]) for i in ids if i not in set(skip_objects or [])]
    else:
        work = [("box", None, b) for b in boxes]
    jid = next_job_id()
    JOBS[jid] = {"task": task, "name": name, "state": "running", "done": 0, "total": len(work), "log": [],
                  "started": time.time()}

    def run():
        from autonator import finetune
        try:
            for what, oid, (b0, b1) in work:
                box = tuple(slice(max(0, a - margin), min(n, b + margin)) for a, b, n in zip(b0, b1, t.shape))
                img = t.image(box)
                ai = t.spatial.index(axis) if len(t.shape) == 3 else None
                st = np.moveaxis(img, ai, 0) if ai is not None else img[None]
                lo, hi = np.percentile(st, [0.5, 99.5])
                st = np.clip((st.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
                probs = np.stack([np.mean([finetune.predict(n_, st, i)[k_] for (n_, _), k_ in zip(nets, ks)], 0)
                                  for i in range(len(st))])
                if smooth_planes:
                    probs = ndimage.uniform_filter1d(probs, 2 * smooth_planes + 1, axis=0, mode="nearest")
                pred = probs >= threshold
                del probs
                if ridge_gate or min_size or thin_width:
                    from skimage.morphology import skeletonize
                    for i in range(len(pred)):
                        q = pred[i]
                        if ridge_gate:
                            q &= models.ridges(st[i], 2.5, True, 2.0) >= ridge_gate
                        if min_size:
                            lq, nq = ndimage.label(q, np.ones((3, 3)))
                            if nq:
                                sz = ndimage.sum(np.ones_like(lq), lq, range(1, nq + 1))
                                q = np.isin(lq, [j + 1 for j, v_ in enumerate(sz) if v_ >= min_size])
                        if thin_width:
                            q = ndimage.binary_dilation(skeletonize(q), iterations=thin_width) & (q | ndimage.binary_dilation(q, iterations=thin_width))
                        pred[i] = q
                if what == "object":
                    om = np.asarray(t.instances[box]) == oid
                    om = np.moveaxis(om, ai, 0) if ai is not None else om[None]
                    if within_object_px:
                        om = np.stack([ndimage.binary_dilation(p, iterations=within_object_px) for p in om])
                    pred &= om
                m = np.moveaxis(pred, 0, ai) if ai is not None else pred[0]
                if replace and what == "object":
                    region = np.moveaxis(om, 0, ai) if ai is not None else om[0]
                    old = np.asarray(t.semantic[box])
                    vals = old.copy()
                    vals[region & (old == v)] = 0
                    vals[m] = v
                    rec = t.apply("semantic", box, region | m, 0, "paint", f"apply_model {name} object {oid} (replace)",
                                  values=vals)
                else:
                    rec = t.apply("semantic", box, m, v, "paint", f"apply_model {name} {what} {oid if oid else b0}")
                JOBS[jid]["done"] += 1
                JOBS[jid]["log"].append(f"{what} {oid if oid else b0}: edit {rec['edit']}, {rec['changed_voxels']} voxels")
            JOBS[jid]["state"] = "done"
        except Exception as e:
            JOBS[jid].update(state="failed", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])

    threading.Thread(target=run, daemon=True).start()
    return f"job {jid}: {len(work)} {'objects' if boxes is None else 'boxes'}; poll job_status({jid})"


_heads: dict[tuple, object] = {}


@tool
def predict_head(task: str, name: str, class_name: str, region: list[int], axis: str | None = None,
                 index: int | None = None, stop: int | None = None, threshold: float = 0.5,
                 within_candidate: int | None = None, within_class: str | None = None) -> list:
    """Apply a trained head on planes index..stop-1 (one plane if stop is None) of a region: pixels whose
    probability of class_name is at least threshold become a candidate (optionally only inside a candidate
    or class mask). Show it, then accept or discard."""
    from autonator import learn
    t = get_task(task)
    key = (task, name)
    if key not in _heads:
        _heads[key] = learn.load(t.root / "models" / f"{name}.pt")
    head, meta = _heads[key]
    k = meta["classes"].index(class_name) + 1
    stop = (index + 1) if (stop is None and index is not None) else stop  # 2D tasks: no index
    axes, _, (r0, c0, r1, c1) = locate_plane(t, axis, index, region)
    within = CANDIDATES[within_candidate] if within_candidate is not None else None
    planes = []
    rng_ = range(index, stop) if len(t.shape) == 3 else [None]
    for i in rng_:
        _, pb, _ = locate_plane(t, axis, i, [r0, c0, r1, c1])
        prob = learn.predict(head, render.stretch(t.image(pb)))[k]
        m = prob >= threshold
        if within is not None:
            m &= candidate_on_plane(within, axis, i, pb, t)
        if within_class:
            m &= np.asarray(t.semantic[pb]) == t.class_value(within_class)
        planes.append(m)
    if len(planes) == 1:
        m, box, kind = planes[0], locate_plane(t, axis, index, [r0, c0, r1, c1])[1], "plane"
    else:
        ai = t.spatial.index(axis)
        m = np.moveaxis(np.stack(planes), 0, ai)
        b = [slice(r0, r1), slice(c0, c1)]
        b.insert(ai, slice(index, stop))
        box, kind = tuple(b), "volume"
    cid = new_candidate(t, kind, box, m, None, f"head {name} {class_name} thr {threshold}")
    show = [index] if len(planes) == 1 else sorted(set(int(v) for v in np.linspace(index, stop - 1, 4)))
    return [f"candidate {cid}: {int(m.sum())} px"] + [
        candidate_view(t, axis, i, [r0, c0, r1, c1], planes[(i - index) if i is not None else 0], cid, f"{axis}={i}")
        for i in show]
