"""Tracks from per-frame nuclei (Cellpose masks), following the convention in docs/datasets/transienttrack/convention.md.
1. Frame-to-frame matching by overlap (IoU), then by distance for moving nuclei (Hungarian, max 40 px).
2. Gap closing: a track that ends and one that starts within 2 frames and 40 px, with similar size, are one cell.
3. Divisions: a track ending (or a parent) next to two new tracks starting at the next frame, each about half to
   full the mother's area, close to the mother's last position; the daughters must both persist >= 3 frames
   (a pair that fuses back is not a division, CTC rule). Geminin (channel 0) high in the mother before is support.
4. Deaths: the first frame of a lasting collapse: area drops below 0.6 x the cell's median over the previous 10
   frames and the nucleus turns compact and bright or fragmented, and it stops moving; one-way (dead stays dead).
   p53 (channel 2) high before death is support. The dead cell is kept while it stays one object, then ends.
Writes the dataset's formats per video: annotations (COCO-video rows, JSON), ctc_files (man_trackNNN.tif with
real outlines + man_track.txt), motm_NNN.csv.
track_link.py <raw dir> <seg dir> <out dir> <first frame> <video>..."""
import json, sys
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

MAX_STEP, GAP, MIN_DAUGHTER = 40.0, 2, 3


def props(L, img):
    """Per object: centroid (y, x), area, bbox, mean of each channel, solidity proxy."""
    ids = np.unique(L); ids = ids[ids > 0]
    out = {}
    if not len(ids):
        return out
    idx = ndimage.find_objects(L)
    for i in ids:
        sl = idx[i - 1]; m = L[sl] == i
        ys, xs = np.nonzero(m)
        y0, x0 = sl[0].start, sl[1].start
        mean = [float(img[sl][..., c][m].mean()) for c in range(img.shape[-1])]
        hull_area = (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)
        # contrast against a ring 4-14 px outside the object (halos and background patches are ~1)
        win = tuple(slice(max(0, a.start - 14), a.stop + 14) for a in sl)
        inner = L[win] == i; ring = ndimage.binary_dilation(inner, iterations=14) & ~ndimage.binary_dilation(inner, iterations=4) & (L[win] == 0)
        sub = img[win].astype(np.float32)
        contrast = max(float(sub[..., c][inner].mean() / max(sub[..., c][ring].mean(), 1)) for c in range(img.shape[-1])) if ring.any() else 2.0
        out[int(i)] = dict(c=(ys.mean() + y0, xs.mean() + x0), area=int(m.sum()),
                           bbox=(int(xs.min() + x0), int(ys.min() + y0), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)),
                           mean=mean, fill=float(m.sum() / hull_area), contrast=contrast)
    return out


def match(L0, P0, L1, P1):
    """Pairs (a, b) between consecutive frames: overlap first, then distance."""
    a_ids, b_ids = list(P0), list(P1)
    if not a_ids or not b_ids:
        return []
    cost = np.full((len(a_ids), len(b_ids)), 1e6)
    m = (L0 > 0) & (L1 > 0)
    inter = {}
    if m.any():
        pr, cnt = np.unique(np.stack([L0[m], L1[m]]), axis=1, return_counts=True)
        inter = {(int(a), int(b)): int(c) for (a, b), c in zip(pr.T, cnt)}
    ai = {a: i for i, a in enumerate(a_ids)}; bi = {b: j for j, b in enumerate(b_ids)}
    for (a, b), c in inter.items():
        iou = c / (P0[a]["area"] + P1[b]["area"] - c)
        cost[ai[a], bi[b]] = 1 - iou  # 0..1
    for a in a_ids:
        for b in b_ids:
            if cost[ai[a], bi[b]] < 1e6:
                continue
            d = np.hypot(*np.subtract(P0[a]["c"], P1[b]["c"]))
            if d <= MAX_STEP:
                cost[ai[a], bi[b]] = 1 + d / MAX_STEP  # 1..2, worse than any overlap
    r, c = linear_sum_assignment(cost)
    return [(a_ids[i], b_ids[j]) for i, j in zip(r, c) if cost[i, j] < 1e6]


def split_debris(labs):
    """Apoptotic bodies: objects smaller than 0.45 x the video's median nucleus with at least two other such
    objects within 70 px. They are removed from the nuclei and returned as a per-frame debris mask."""
    areas = np.concatenate([np.bincount(L.ravel())[1:] for L in labs[::10]]); areas = areas[areas > 0]
    small = 0.45 * np.median(areas)
    debris = np.zeros(labs.shape, bool)
    for t, L in enumerate(labs):
        ids = np.unique(L); ids = ids[ids > 0]
        if not len(ids):
            continue
        a = np.bincount(L.ravel()); c = np.array(ndimage.center_of_mass(L > 0, L, ids))
        sm = [i for k, i in enumerate(ids) if a[i] < small]
        if len(sm) < 3:
            continue
        cs = np.array([c[list(ids).index(i)] for i in sm])
        d = np.hypot(*(cs[:, None] - cs[None]).transpose(2, 0, 1))
        frag = [i for k, i in enumerate(sm) if (d[k] < 70).sum() >= 3]
        if frag:
            m = np.isin(L, frag); debris[t] = m; L[m] = 0
    return debris


def dead_bodies(tracks, P, labs, debris, death, T, keep=6):
    """A track ending inside the field with debris appearing at its place within 2 frames is a death by
    fragmentation: the death frame is the first debris frame, and the dead cell's mask is the debris near it
    (grouped within 10 px), for up to `keep` frames. New labels are written into labs."""
    for tid, tr in tracks.items():
        e = first_last(tr)[1]
        if e >= T - 1:
            continue
        c = P[e][tr[e]]["c"]; y, x = int(c[0]), int(c[1])
        for g in (1, 2):
            t = e + g
            if t >= T or not debris[t].any():
                continue
            G, _ = ndimage.label(ndimage.binary_dilation(debris[t], iterations=10))
            y0, y1, x0, x1 = max(0, y - 60), y + 60, max(0, x - 60), x + 60
            ids = np.unique(G[y0:y1, x0:x1]); ids = ids[ids > 0]
            if not len(ids):
                continue
            if tid not in death:
                death[tid] = t
            grp = ids[0] if len(ids) == 1 else ids[np.argmax([(G[y0:y1, x0:x1] == i).sum() for i in ids])]
            for k in range(keep):
                tt = t + k
                if tt >= T:
                    break
                if k:
                    G, _ = ndimage.label(ndimage.binary_dilation(debris[tt], iterations=10))
                    v = G[min(y, 1023), min(x, 1023)]
                    if not v:
                        sub = G[y0:y1, x0:x1]; vs = np.unique(sub[sub > 0])
                        if not len(vs):
                            break
                        v = vs[0]
                    grp = v
                m = (G == grp) & debris[tt]
                if not m.any():
                    break
                debris[tt] &= ~m
                o = int(labs[tt].max()) + 1; labs[tt][m] = o
                ys, xs = np.nonzero(m)
                P[tt][o] = dict(c=(ys.mean(), xs.mean()), area=int(m.sum()),
                                bbox=(int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)),
                                mean=[0.0, 0.0, 0.0], fill=0.5, contrast=2.0)
                tr[tt] = o
            break
    return death


def build_tracks(labs, imgs, min_contrast=1.06):
    """Returns tracks {tid: {frame: object id}} plus per-frame props. Objects that do not stand out from their
    surroundings (contrast < min_contrast: halos, background patches) are removed first."""
    T = len(labs); P = [props(labs[t], imgs[t]) for t in range(T)]
    for t in range(T):
        bad = [o for o, p in P[t].items() if p["contrast"] < min_contrast]
        if bad:
            labs[t][np.isin(labs[t], bad)] = 0
            for o in bad:
                del P[t][o]
    tracks, cur, nxt = {}, {}, 1
    for o in P[0]:
        tracks[nxt] = {0: o}; cur[o] = nxt; nxt += 1
    for t in range(1, T):
        pairs = dict(match(labs[t - 1], P[t - 1], labs[t], P[t]))
        new = {}
        for a, b in pairs.items():
            tid = cur[a]; tracks[tid][t] = b; new[b] = tid
        for o in P[t]:
            if o not in new:
                tracks[nxt] = {t: o}; new[o] = nxt; nxt += 1
        cur = new
    return tracks, P


def first_last(tr):
    return min(tr), max(tr)


def close_gaps(tracks, P):
    """Join a track ending at t with one starting at t+2..t+1+GAP nearby with similar size."""
    starts = {}
    for tid, tr in tracks.items():
        starts.setdefault(first_last(tr)[0], []).append(tid)
    merged = set()
    for tid in sorted(tracks, key=lambda k: first_last(tracks[k])[1]):
        if tid in merged:
            continue
        tr = tracks[tid]; e = first_last(tr)[1]; pe = P[e][tr[e]]
        for g in range(2, GAP + 2):
            best = None
            for s in starts.get(e + g, []):
                if s in merged or s == tid:
                    continue
                ps = P[e + g][tracks[s][e + g]]
                d = np.hypot(*np.subtract(pe["c"], ps["c"]))
                if d <= MAX_STEP * g and 0.6 < ps["area"] / pe["area"] < 1.6 and (best is None or d < best[0]):
                    best = (d, s)
            if best:
                tr.update(tracks[best[1]]); merged.add(best[1]); break
    for s in merged:
        del tracks[s]
    return tracks


def separate(tracks, P, labs, a, b, t0, n=3):
    """Real daughters become two distinct nuclei: not touching in at least 2 of the n frames from t0, and their
    distance grows. Two touching pieces of one object (fragmenting apoptotic cell, over-segmentation) fail."""
    apart, ds = 0, []
    for t in range(t0, t0 + n):
        if t not in tracks[a] or t not in tracks[b]:
            continue
        ma = labs[t] == tracks[a][t]; mb = labs[t] == tracks[b][t]
        if not (ndimage.binary_dilation(ma, iterations=2) & mb).any():
            apart += 1
        ds.append(np.hypot(*np.subtract(P[t][tracks[a][t]]["c"], P[t][tracks[b][t]]["c"])))
    return apart >= 2 and len(ds) >= 2 and ds[-1] >= ds[0]


def collapse_links(tracks, P, T):
    """Apoptosis condenses the nucleus: a track that ends inside the field and, within 2 frames and 60 px, a new
    smaller (0.15-0.9 x area) and brighter object appears, are the same cell (its collapse). Returns the set of
    joined tracks with the frame of the collapse, which the death step uses as the death frame."""
    starts = {}
    for tid, tr in tracks.items():
        starts.setdefault(first_last(tr)[0], []).append(tid)
    collapsed, gone = {}, set()
    for tid in sorted(tracks, key=lambda k: first_last(tracks[k])[1]):
        if tid in gone:
            continue
        tr = tracks[tid]; e = first_last(tr)[1]
        if e >= T - 1:
            continue
        pe = P[e][tr[e]]; best = None
        for g in (1, 2, 3):
            for s in starts.get(e + g, []):
                if s in gone or s == tid:
                    continue
                ps = P[e + g][tracks[s][e + g]]
                d = np.hypot(*np.subtract(pe["c"], ps["c"]))
                changed = (max(ps["mean"]) > 1.3 * max(pe["mean"]) or ps["fill"] < 0.85 * pe["fill"]
                           or ps["area"] < 0.7 * pe["area"])
                if d <= 60 and 0.15 <= ps["area"] / pe["area"] <= 1.5 and changed and len(tracks[s]) <= 40:
                    if best is None or d < best[0]:
                        best = (d, s, e + 1)  # death = the first frame without the intact nucleus
            if best:
                break
        if best:
            tr.update(tracks[best[1]]); gone.add(best[1]); collapsed[tid] = best[2]
    for s in gone:
        del tracks[s]
    return collapsed


def division_candidates(tracks, P, labs):
    """Liberal division candidates, in a fixed order (ids are stable for the same input):
    kind A: a track ends at e and two tracks start within 1-6 frames, near it, each 0.15-1.2 of its area;
    kind B: a new track starts next to a continuing track whose nucleus just shrank (one daughter kept the id).
    'auto' marks those that pass the strict rule (same start frame, near-equal daughters >= 0.3 of the mother,
    separating), used when no eye review exists."""
    by_start = {}
    for tid, tr in tracks.items():
        by_start.setdefault(first_last(tr)[0], []).append(tid)
    out = []
    for tid in sorted(tracks):
        tr = tracks[tid]; b, e = first_last(tr); pe = P[e][tr[e]]
        cand = []
        for g in range(1, 11):  # newborn daughters can stay nearly invisible for several frames (Geminin drops)
            for s in by_start.get(e + g, []):
                if s == tid or len(tracks[s]) < MIN_DAUGHTER:
                    continue
                ps = P[e + g][tracks[s][e + g]]
                d = np.hypot(*np.subtract(pe["c"], ps["c"]))
                if d <= min(60 + 15 * g, 160) and 0.15 <= ps["area"] / pe["area"] <= 1.2:
                    cand.append((d, s, g))
        if len(cand) >= 2:
            cand.sort(); (d0, s0, g0), (d1, s1, g1) = cand[0], cand[1]
            a0 = P[e + g0][tracks[s0][e + g0]]["area"]; a1 = P[e + g1][tracks[s1][e + g1]]["area"]
            auto = g0 == g1 and 0.5 <= a0 / a1 <= 2 and min(a0, a1) >= 0.3 * pe["area"] and separate(tracks, P, labs, s0, s1, e + g0)
            out.append(dict(kind="A", mother=tid, daughters=[s0, s1], frame=e + min(g0, g1), mother_end=e,
                            pos=[float(pe["c"][1]), float(pe["c"][0])], auto=bool(auto)))
            continue
        for t in sorted(tr):
            if t == b:
                continue
            prev = max(k for k in tr if k < t)
            for s in by_start.get(t, []):
                if s == tid or len(tracks[s]) < MIN_DAUGHTER:
                    continue
                pt, ps, pm = P[t][tr[t]], P[t][tracks[s][t]], P[prev][tr[prev]]
                d = np.hypot(*np.subtract(pt["c"], ps["c"]))
                if d <= 90 and 0.15 <= pt["area"] / pm["area"] <= 1.0 and 0.15 <= ps["area"] / pm["area"] <= 1.0:
                    auto = (0.3 <= pt["area"] / pm["area"] and 0.3 <= ps["area"] / pm["area"] and 0.5 <= pt["area"] / ps["area"] <= 2
                            and len([k for k in tr if k >= t]) >= MIN_DAUGHTER and separate(tracks, P, labs, tid, s, t))
                    out.append(dict(kind="B", mother=tid, daughters=[s], frame=t, mother_end=prev,
                                    pos=[float(pm["c"][1]), float(pm["c"][0])], auto=bool(auto)))
    for i, c in enumerate(out):
        c["id"] = i
        c["key"] = f'{c["kind"]}-{c["mother"]}-' + "-".join(map(str, c["daughters"])) + f'-{c["frame"]}'
        c["dpos"] = []
        for d in c["daughters"]:
            f = c["frame"] if c["kind"] == "B" else first_last(tracks[d])[0]
            q = P[f][tracks[d][f]]["c"]; c["dpos"].append([int(f), float(q[1]), float(q[0])])
        if c["kind"] == "B":
            q = P[c["frame"]][tracks[c["mother"]][c["frame"]]]["c"]; c["dpos"].append([int(c["frame"]), float(q[1]), float(q[0])])
    return out


def decide(c, rows, tol=15):
    """Eye-review decision for a candidate, matched by kind, frame and positions (mother and daughters within tol
    px), so decisions survive changes in segmentation and track ids. Unreviewed candidates count as rejected."""
    for r in rows:
        if r["kind"] != c["kind"] or abs(r["frame"] - c["frame"]) > 1 or np.hypot(r["pos"][0] - c["pos"][0], r["pos"][1] - c["pos"][1]) > tol:
            continue
        if len(r["dpos"]) == len(c["dpos"]) and all(min(np.hypot(a[1] - b[1], a[2] - b[2]) for b in r["dpos"]) <= tol for a in c["dpos"]):
            return r["ok"]
    return None


def divisions(tracks, P, labs, decisions=None):
    """Apply division candidates: those accepted by the eye review (decisions {id: bool}), else the 'auto' ones.
    A daughter is used in one division only; kind B splits the continuing track into mother + daughter."""
    cands = division_candidates(tracks, P, labs)
    parent, mothers = {}, set()  # a cell divides once, and has one mother; a daughter may divide later itself
    nxt = max(tracks) + 1
    moved = {}  # kind B split: frames from the split on now belong to a new track id
    def owner(tid, f):
        while tid in moved and f >= moved[tid][0]:
            tid = moved[tid][1]
        return tid
    for c in sorted(cands, key=lambda c: c["frame"]):
        ok = decide(c, decisions) if decisions is not None else c["auto"]
        c["reviewed"] = ok is not None
        if not ok:
            continue
        tid = owner(c["mother"], c["frame"] - 1); ds = [owner(d, c["frame"]) for d in c["daughters"]]
        if tid in mothers or any(d in parent for d in ds) or tid not in tracks:
            continue
        tr = tracks[tid]
        if c["kind"] == "A":
            for d in ds:
                parent[d] = tid
        else:
            rest = {k: v for k, v in tr.items() if k >= c["frame"]}
            if not rest:
                continue
            for k in rest:
                del tr[k]
            tracks[nxt] = rest; parent[nxt] = tid; parent[ds[0]] = tid; moved[tid] = (c["frame"], nxt); nxt += 1
        mothers.add(tid)
    return tracks, parent, cands


def deaths(tracks, P, parent, T, collapsed=None):
    """First frame of a lasting collapse (see module doc); returns {tid: death frame}."""
    out = dict(collapsed or {}); divided = set(parent.values())
    for tid, tr in tracks.items():
        if tid in out:
            continue
        if tid in parent:  # newborn daughters are small and dim: no death call in their first 10 frames
            tr_ = {k: v for k, v in tr.items() if k >= first_last(tr)[0] + 10}
            if len(tr_) < 6:
                continue
        fr = sorted(tr)
        if len(fr) < 6:
            continue
        area = np.array([P[t][tr[t]]["area"] for t in fr], float)
        bright = np.array([max(P[t][tr[t]]["mean"]) for t in fr], float)
        pos = np.array([P[t][tr[t]]["c"] for t in fr], float)
        for i in range(5, len(fr) - 2):
            ref = np.median(area[max(0, i - 10):i]); refb = np.median(bright[max(0, i - 10):i])
            after = slice(i, min(len(fr), i + 4))
            shrunk = np.all(area[after] < 0.6 * ref)
            brighter = np.median(bright[after]) > 1.4 * refb
            still = np.all(np.hypot(*(np.diff(pos[after], axis=0).T)) < 6) if after.stop - after.start > 1 else True
            if shrunk and brighter:  # condensation; stillness alone is normal for a living cell
                out[tid] = fr[i]; break
        if tid in out or tid in divided:
            continue
        # a track ending inside the field (not at the border, not at the video end): death if its last frames show
        # collapse - shrinking, brightening, or losing a smooth outline (fragmentation)
        e = fr[-1]; y, x = pos[-1]
        if e >= T - 1 or min(y, x, 1023 - y, 1023 - x) < 30:
            continue
        k = len(fr); last = slice(max(0, k - 4), k); ref = slice(max(0, k - 14), max(1, k - 4))
        fill = np.array([P[t][tr[t]]["fill"] for t in fr])
        if (np.median(area[last]) < 0.7 * np.median(area[ref]) or np.median(bright[last]) > 1.3 * np.median(bright[ref])
                or np.median(fill[last]) < 0.8 * np.median(fill[ref])):
            onset = next((fr[j] for j in range(max(0, k - 4), k) if area[j] < 0.8 * np.median(area[ref])
                          or bright[j] > 1.3 * np.median(bright[ref])), fr[max(0, k - 2)])
            out[tid] = onset
    return out


def write(v, labs, tracks, parent, death, P, out, f0):
    """The dataset's formats. Frame index t (0-based in the arrays) is file frame f0 + t."""
    (out / v / "ctc_files").mkdir(parents=True, exist_ok=True)
    order = sorted(tracks, key=lambda k: (first_last(tracks[k])[0], k))
    newid = {tid: i + 1 for i, tid in enumerate(order)}
    T, H, W = labs.shape
    lines, motm, rows = [], [], []
    obj2cell = [dict() for _ in range(T)]
    for tid, tr in tracks.items():
        for t, o in tr.items():
            obj2cell[t][o] = newid[tid]
    ends = {tid: first_last(tr)[1] for tid, tr in tracks.items()}
    has_daughters = set(parent.values())
    for t in range(T):
        lut = np.zeros(int(labs[t].max()) + 1, np.uint16)
        for o, c in obj2cell[t].items():
            lut[o] = c
        tifffile.imwrite(out / v / "ctc_files" / f"man_track{f0 + t:03d}.tif", lut[labs[t]], compression="zlib")
    for tid in order:
        tr = tracks[tid]; b, e = first_last(tr); cid = newid[tid]; par = newid.get(parent.get(tid), 0)
        lines.append(f"{cid} {f0 + b} {f0 + e} {par}")
        tod = f0 + e if tid in has_daughters else None
        dth = f0 + death[tid] if tid in death else None
        for t in sorted(tr):
            p = P[t][tr[t]]; x, y, w, h = p["bbox"]
            dead = dth is not None and f0 + t >= dth
            rows.append(dict(video=v, cell_id=cid, parent_label=par or None, category_id=2 if dead else 1,
                             first_frame=f0 + b, centroid=[p["c"][1] / W, p["c"][0] / H],
                             bbox=[(x + w / 2) / W, (y + h / 2) / H, w / W, h / H], area=p["area"], iscrowd=0,
                             time_of_death=dth, time_of_division=tod, time_step=f0 + t))
            motm.append(f"{f0 + t},{cid},{x},{y},{w},{h},1,{p['c'][1]:.1f},{p['c'][0]:.1f},-1")
    (out / v / "ctc_files" / "man_track.txt").write_text("\n".join(lines) + "\n")
    (out / v / f"motm_{v}.csv").write_text("\n".join(motm) + "\n")
    json.dump(rows, open(out / v / "annotation_rows.json", "w"))
    return len(order), sum(1 for x in parent), len(death)


if __name__ == "__main__":
    raw, seg, out, f0 = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
    for v in sys.argv[5:]:
        labs = np.load(seg / f"{v}.npz")["labels"]
        files = sorted((raw / v / "images").glob("*.tif"))
        imgs = [tifffile.imread(f) for f in files]
        debris = split_debris(labs)
        tracks, P = build_tracks(labs, imgs)
        tracks = close_gaps(tracks, P)
        tracks = {k: v_ for k, v_ in tracks.items() if len(v_) >= 2 or first_last(v_)[0] in (0, len(labs) - 1)}
        collapsed = collapse_links(tracks, P, len(labs))
        dec_file = out.parent / "decisions" / f"{v}_divisions_pos.json"  # eye review, kept outside the output
        decisions = json.load(open(dec_file)) if dec_file.exists() else None
        tracks, parent, cands = divisions(tracks, P, labs, decisions)
        (out / v).mkdir(parents=True, exist_ok=True)
        json.dump(cands, open(out / v / "division_candidates.json", "w"))
        collapsed = {k: f for k, f in collapsed.items() if k in tracks and k not in set(parent.values())}
        death = deaths(tracks, P, parent, len(labs), collapsed)
        death = dead_bodies(tracks, P, labs, debris, death, len(labs))
        # apoptotic bodies: short tracks without parent starting within 10 frames after and 60 px of a death are
        # fragments of the dead cell, not cells (removed)
        sites = [(f, P[f][tracks[t][f]]["c"]) for t, f in death.items() if f in tracks[t]]
        for tid in [k for k, tr in tracks.items() if k not in parent and k not in death]:
            b = first_last(tracks[tid])[0]; c = P[b][tracks[tid][b]]["c"]
            if len(tracks[tid]) <= 20 and any(0 <= b - f <= 10 and np.hypot(*np.subtract(c, cc)) < 60 for f, cc in sites):
                del tracks[tid]
        # objects in no track (single-frame specks) are removed from the masks
        keep = [set() for _ in range(len(labs))]
        for tr in tracks.values():
            for t, o in tr.items():
                keep[t].add(o)
        for t in range(len(labs)):
            labs[t][~np.isin(labs[t], list(keep[t]))] = 0
        n, d, k = write(v, labs, tracks, parent, death, P, out, f0)
        print(v, "tracks", n, "daughters", d, "deaths", k, flush=True)
