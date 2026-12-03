"""Editable shapes: outlines and lines kept as control points on one plane of a task, edited by point number,
snapped to image features, and written into a label layer only when accepted.

A shape is stored in <task>/shapes.json as
  {"id", "axis", "index", "kind": "closed" | "open", "points": [[row, col], ...], "smooth": bool,
   "width": float (band width when an open shape is accepted), "note", "history": [previous point lists]}
Points are absolute voxel coordinates on the plane (rows, columns as in `view`); a point [row, col, 1] is a sharp
corner (the curve may bend there, snapping keeps it in place). With smooth=True the curve is a centripetal
Catmull-Rom spline through the points, broken at corners; otherwise straight segments.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
from scipy import ndimage

_lock = threading.RLock()
FEATURES = ("edge", "ridge", "valley", "tissue_edge", "texture_edge")


# ---------------------------------------------------------------- storage
def _path(root: Path) -> Path:
    return root / "shapes.json"


def load_all(root: Path) -> dict[int, dict]:
    p = _path(root)
    return {int(k): v for k, v in json.loads(p.read_text()).items()} if p.exists() else {}


def save_all(root: Path, shapes: dict[int, dict]) -> None:
    _path(root).write_text(json.dumps(shapes))


def get(root: Path, sid: int) -> dict:
    s = load_all(root).get(int(sid))
    if s is None:
        raise ValueError(f"no shape {sid}; shapes: {sorted(load_all(root))}")
    return s


def put(root: Path, shape: dict, keep_history: bool = True, old_points: list | None = None) -> dict:
    """Store a shape (new or changed); the previous points go onto its history for shape_undo."""
    with _lock:
        allp = load_all(root)
        if "id" not in shape:
            shape["id"] = max(allp, default=0) + 1
            shape.setdefault("history", [])
        elif keep_history and old_points is not None:
            shape["history"] = (shape.get("history", []) + [old_points])[-30:]
        allp[int(shape["id"])] = shape
        save_all(root, allp)
    return shape


def delete(root: Path, sid: int) -> None:
    with _lock:
        allp = load_all(root)
        allp.pop(int(sid), None)
        save_all(root, allp)


# ---------------------------------------------------------------- geometry
def _catmull_rom(P: np.ndarray, closed: bool, step: float) -> np.ndarray:
    """Centripetal Catmull-Rom spline through P (n x 2), sampled about every `step` px."""
    if len(P) < 3:
        return _polyline(P, closed, step)
    Q = np.vstack([P[-1], P, P[0], P[1]]) if closed else np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(Q) - 2):
        p0, p1, p2, p3 = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-6) ** 0.5
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-6) ** 0.5
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-6) ** 0.5
        n = max(2, int(np.ceil(np.linalg.norm(p2 - p1) / step)))
        t = np.linspace(t1, t2, n, endpoint=False)[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    if not closed:
        out.append(P[-1:])
    return np.vstack(out)


def _polyline(P: np.ndarray, closed: bool, step: float) -> np.ndarray:
    Q = np.vstack([P, P[:1]]) if closed else P
    out = []
    for a, b in zip(Q[:-1], Q[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    if not closed:
        out.append(P[-1:])
    return np.vstack(out) if out else P.copy()


def xy(points: list) -> np.ndarray:
    return np.array([p[:2] for p in points], float).reshape(-1, 2)


def corner_ids(points: list) -> list[int]:
    return [i for i, p in enumerate(points) if len(p) > 2 and p[2]]


def corner_section(points: list, corners: list[int], closed: bool) -> tuple[int, int]:
    """Point numbers (start, stop) of the section between the a-th and b-th corner (corners = [a, b], counted in
    drawing order from 0). Corner numbers stay valid across snaps, where point numbers shift. On a closed shape
    they wrap: [last, last + 1] is the stretch from the last corner to the first."""
    cs = corner_ids(points)
    if len(corners) != 2:
        raise ValueError("corners must be two corner numbers [a, b]")
    a, b = int(corners[0]), int(corners[1])
    nc = len(cs)
    if nc < 2:
        raise ValueError(f"the shape has {nc} corner(s); naming a section by corners needs two (shape_edit corner=)")
    if closed:
        a, b = a % nc, b % nc
        if a == b:
            raise ValueError(f"corners {corners} are the same corner (the shape has {nc})")
    elif not 0 <= a < b < nc:
        raise ValueError(f"on an open shape corners must be 0 <= a < b <= {nc - 1}")
    return cs[a], cs[b]


def keep_corner_order(old: list, new: list) -> tuple[list, int]:
    """Rotate a closed shape's new point list so that its corners keep the numbers they had in `old` (an edit
    that wraps past point 0 would otherwise renumber them). The anchor is the new corner closest to an old one;
    needs the same number of corners. Returns the points and the shift (old index i is now (i - shift) % n)."""
    co, cn = corner_ids(old), corner_ids(new)
    if not co or len(co) != len(cn):
        return new, 0
    Old, Nw = xy(old)[co], xy(new)[cn]
    d = np.linalg.norm(Nw[:, None] - Old[None], axis=2)
    j, r = np.unravel_index(int(np.argmin(d)), d.shape)
    shift = int(j - r) % len(cn)  # the corner list must start at cn[shift]
    if shift == 0:
        return new, 0
    s = (cn[shift - 1] + 1) % len(new)
    return new[s:] + new[:s], s


def _split_at_corners(n: int, corners: list[int], closed: bool) -> list[list[int]]:
    """Index runs between corners (each run includes both end corners)."""
    if closed:
        k0 = corners[0]
        order = list(range(k0, n)) + list(range(0, k0)) + [k0]
    else:
        order = list(range(n))
    runs, cur = [], [order[0]]
    for i in order[1:]:
        cur.append(i)
        if i in corners or (not closed and i == n - 1):
            runs.append(cur)
            cur = [i]
    if len(cur) > 1:
        runs.append(cur)
    return runs


def curve(shape: dict, step: float = 1.0) -> np.ndarray:
    """Dense points along the shape (about `step` px apart)."""
    P = xy(shape["points"])
    closed = shape["kind"] == "closed"
    if not shape.get("smooth"):
        return _polyline(P, closed, step)
    cs = corner_ids(shape["points"])
    if not cs or len(P) < 3:
        return _catmull_rom(P, closed, step)
    parts = []
    for run in _split_at_corners(len(P), cs, closed):
        parts.append(_catmull_rom(P[run], False, step)[:-1])
    if not closed:
        parts.append(P[-1:])
    return np.vstack(parts)


def resample(C: np.ndarray, closed: bool, spacing: float) -> np.ndarray:
    """Points evenly spaced along a dense curve."""
    Q = np.vstack([C, C[:1]]) if closed else C
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    L = s[-1]
    if L < 1e-6:
        return C[:1].copy()
    n = max(3 if closed else 2, int(round(L / spacing)))
    u = np.linspace(0, L, n, endpoint=not closed)
    return np.stack([np.interp(u, s, Q[:, 0]), np.interp(u, s, Q[:, 1])], 1)


def normals(C: np.ndarray, closed: bool) -> np.ndarray:
    """Unit normals; for closed shapes they point outward, for open ones to the right of the drawing direction
    (as seen on the image, rows down)."""
    if closed:
        d = np.roll(C, -1, 0) - np.roll(C, 1, 0)
    else:
        d = np.gradient(C, axis=0)
    n = np.stack([d[:, 1], -d[:, 0]], 1)  # (row, col): rotate tangent
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    if closed:
        area2 = np.sum(C[:, 1] * np.roll(C[:, 0], -1) - np.roll(C[:, 1], -1) * C[:, 0])
        if area2 > 0:  # orientation decides which side is outside
            n = -n
    return n


def simplify(C: np.ndarray, closed: bool, tolerance: float = 1.0) -> np.ndarray:
    """Fewer control points, keeping the curve within `tolerance` px (Douglas-Peucker)."""
    from skimage.measure import approximate_polygon
    Q = np.vstack([C, C[:1]]) if closed else C
    S = approximate_polygon(Q, tolerance)
    return S[:-1] if closed and len(S) > 3 else S


def bbox(shape: dict, margin: float = 0) -> tuple[int, int, int, int]:
    C = curve(shape, 2.0)
    w = shape.get("width", 0) / 2 if shape["kind"] == "open" else 0
    r0, c0 = np.floor(C.min(0) - margin - w).astype(int)
    r1, c1 = np.ceil(C.max(0) + margin + w).astype(int) + 1
    return int(r0), int(c0), int(r1), int(c1)


def raster(shape: dict, region: tuple[int, int, int, int]) -> np.ndarray:
    """Mask of the shape inside region [r0, c0, r1, c1]: closed shapes filled, open shapes as a band of `width`."""
    from PIL import Image, ImageDraw
    r0, c0, r1, c1 = region
    im = Image.new("L", (c1 - c0, r1 - r0), 0)
    d = ImageDraw.Draw(im)
    C = curve(shape, 1.0) - [r0, c0]
    pts = [(float(c), float(r)) for r, c in C]
    if shape["kind"] == "closed":
        d.polygon(pts, fill=1)
    else:
        w = max(1.0, float(shape.get("width", 3)))
        d.line(pts, fill=1, width=int(round(w)), joint="curve")
        for x, y in (pts[0], pts[-1]):
            d.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=1)
    return np.array(im) > 0


# ---------------------------------------------------------------- edits
def edit_points(points: list, move: dict | None = None, delete: list | None = None,
                insert_after: dict | None = None) -> list:
    """Move points by number {i: [r, c]}, delete numbers, insert new points after a number {i: [[r, c], ...]}
    (-1 inserts before the first). Numbers refer to the shape before this edit."""
    P = [list(map(float, p)) for p in points]
    move = {int(k): v for k, v in (move or {}).items()}
    ins = {int(k): v for k, v in (insert_after or {}).items()}
    dele = set(int(i) for i in (delete or []))
    for i in list(move) + list(ins) + list(dele):
        if not -1 <= i < len(P):
            raise ValueError(f"point {i} does not exist (0..{len(P) - 1})")
    out = [list(map(float, p)) for p in ins.get(-1, [])]
    for i, p in enumerate(P):
        if i not in dele:
            out.append(list(map(float, move.get(i, p))))
        out += [list(map(float, q)) for q in ins.get(i, [])]
    return out


def replace_section(points: list, start: int, stop: int, new: list, closed: bool) -> list:
    """Replace points start..stop (inclusive) by `new`; on a closed shape the section may wrap past the end."""
    n = len(points)
    if not (0 <= start < n and 0 <= stop < n):
        raise ValueError(f"start and stop must be point numbers 0..{n - 1}")
    if start <= stop:
        return points[:start] + [list(map(float, p)) for p in new] + points[stop + 1:]
    if not closed:
        raise ValueError("start must not be after stop on an open shape")
    return keep_corner_order(points, [list(map(float, p)) for p in new] + points[stop + 1:start])[0]


def smooth_points(shape: dict, sigma: float, spacing: float) -> list:
    """Gaussian smoothing of the curve (sigma in px along it), then control points every `spacing` px. Corners
    and the ends of open shapes stay where they are."""
    closed = shape["kind"] == "closed"
    cs = corner_ids(shape["points"])
    if not cs:
        C = curve(shape, 1.0)
        mode = "wrap" if closed else "nearest"
        S = np.stack([ndimage.gaussian_filter1d(C[:, k], sigma, mode=mode) for k in range(2)], 1)
        if not closed:
            S[0], S[-1] = C[0], C[-1]
        return resample(S, closed, spacing).tolist()
    P = shape["points"]
    out = []
    for run in _split_at_corners(len(P), cs, closed):
        sub = {"kind": "open", "smooth": shape.get("smooth"), "points": [P[i][:2] for i in run]}
        C = curve(sub, 1.0)
        S = np.stack([ndimage.gaussian_filter1d(C[:, k], sigma, mode="nearest") for k in range(2)], 1)
        S[0], S[-1] = C[0], C[-1]
        R = resample(S, False, spacing).tolist()
        out.append([float(R[0][0]), float(R[0][1]), 1.0] if run[0] in cs else R[0])
        out += R[1:-1]
    if not closed:
        out.append(list(map(float, P[-1])))
    return out


def _nearest(C: np.ndarray, Q: np.ndarray) -> list[int]:
    """Index of the sample of C nearest to each point of Q."""
    return [int(np.argmin(np.linalg.norm(C - q, axis=1))) for q in np.asarray(Q, float).reshape(-1, 2)]


def _along(m: int, idx: list[int], closed: bool) -> np.ndarray:
    """Distance in samples from each of m samples to the nearest of the samples idx (around a closed curve)."""
    j = np.arange(m)
    d = np.abs(j[:, None] - np.asarray(idx)[None, :])
    if closed:
        d = np.minimum(d, m - d)
    return d.min(1)


def push_points(shape: dict, at: list, by: float, radius: float, spacing: float) -> list:
    """Move the curve near `at` along its normal by `by` px (outward for closed shapes if positive), fading out
    over `radius` px along the curve (Gaussian). Corners are fixed points: the push fades to 0 at them (within
    radius / 2), and they stay marked."""
    closed = shape["kind"] == "closed"
    C = resample(curve(shape, 1.0), closed, 1.0)
    N = normals(C, closed)
    d = np.linalg.norm(C - np.asarray(at, float), axis=1)
    i0 = int(np.argmin(d))
    if d[i0] > 3 * radius:
        raise ValueError(f"the shape passes {d[i0]:.0f} px from {at}; point at the curve")
    k = np.arange(len(C)) - i0
    if closed:
        k = (k + len(C) // 2) % len(C) - len(C) // 2
    w = np.exp(-0.5 * (k / max(radius / 2, 1e-6)) ** 2)
    cs = corner_ids(shape["points"])
    ck = _nearest(C, xy(shape["points"])[cs]) if cs else []
    if ck:
        f = np.clip(_along(len(C), ck, closed) / max(radius / 2, 1e-6), 0, 1)
        w = w * f * f * (3 - 2 * f)  # smoothstep: no kink where the fade starts
    C2 = C + (by * w)[:, None] * N
    if ck:
        C2[ck] = xy(shape["points"])[cs]  # exactly where they were, not the nearest sample
    return from_curve(C2, closed, ck, spacing)


def offset_points(shape: dict, by: float, spacing: float) -> list:
    """The whole shape moved along its normals by `by` px (closed: outward if positive, via distance transform so
    the result has no loops; open: to the right of the drawing direction, as seen on the image, if positive).
    Corners stay marked (on a closed shape at the offset curve's point nearest the old corner), the drawing
    direction and the first corner stay, so corner numbers keep their meaning."""
    closed = shape["kind"] == "closed"
    P = xy(shape["points"])
    cs = corner_ids(shape["points"])
    if not closed:
        C = resample(curve(shape, 1.0), False, 1.0)
        return from_curve(C + by * normals(C, False), False, _nearest(C, P[cs]) if cs else [], spacing)
    from skimage.measure import find_contours
    m = abs(by) + 5
    r0, c0, r1, c1 = bbox(shape, m)
    M = raster(shape, (r0, c0, r1, c1))
    if by >= 0:
        M2 = ndimage.distance_transform_edt(~M) <= by
    else:
        M2 = ndimage.distance_transform_edt(M) > -by
    found = find_contours(np.pad(M2, 1).astype(float), 0.5)
    if not found:
        raise ValueError("offset leaves nothing")
    C = max(found, key=len) - 1 + [r0, c0]
    if len(C) > 1 and np.allclose(C[0], C[-1]):
        C = C[:-1]
    if np.sign(_area2(C)) != np.sign(_area2(curve(shape, 1.0))):
        C = C[::-1]  # same drawing direction as the shape
    first = _nearest(C, P[cs[0] if cs else 0])[0]
    C = np.roll(C, -first, axis=0)  # start at the old first corner (or point 0)
    return from_curve(C, True, _nearest(C, P[cs]) if cs else [], spacing)


def _area2(C: np.ndarray) -> float:
    """Twice the signed area of a closed curve (its sign is the drawing direction)."""
    return float(np.sum(C[:, 1] * np.roll(C[:, 0], -1) - np.roll(C[:, 1], -1) * C[:, 0]))


def simplify_or_resample(C: np.ndarray, closed: bool, spacing: float) -> list:
    return resample(C, closed, spacing).tolist() if spacing > 0 else simplify(C, closed).tolist()


def from_curve(C: np.ndarray, closed: bool, corner_at: list[int], spacing: float) -> list:
    """Control points for a dense curve C with corners at the samples `corner_at` (kept exactly and marked); the
    runs between corners are simplified (spacing 0) or resampled every `spacing` px. A closed curve's points
    start at its first corner."""
    if not corner_at:
        return simplify_or_resample(C, closed, spacing)

    def run(Q: np.ndarray) -> list:
        return (simplify(Q, False, 1.0) if spacing <= 0 else resample(Q, False, spacing)).tolist()

    ks = sorted(set(int(k) for k in corner_at))
    out: list = []
    if closed:
        CC = np.vstack([C, C])
        for u, v in zip(ks, ks[1:] + [ks[0] + len(C)]):
            out.append([float(C[u][0]), float(C[u][1]), 1.0])
            out += run(CC[u:v + 1])[1:-1]
        return out
    stops = [0] + [k for k in ks if 0 < k < len(C) - 1] + [len(C) - 1]
    for u, v in zip(stops[:-1], stops[1:]):
        out.append([float(C[u][0]), float(C[u][1]), 1.0] if u in ks else list(map(float, C[u])))
        out += run(C[u:v + 1])[1:-1]
    e = len(C) - 1
    out.append([float(C[e][0]), float(C[e][1]), 1.0] if e in ks else list(map(float, C[e])))
    return out


def band_points(shape: dict, start: int, stop: int, width: float, sigma: float | None = None,
                spacing: float = 10.0) -> list:
    """The stretch of the shape from point `start` to point `stop` (drawing order; may wrap on a closed shape),
    moved `width` px inward (closed; to the left of the drawing direction for an open shape; negative: the other
    way) along normals smoothed over `sigma` px (default width / 2, at least 2), then smoothed itself, so the
    result keeps a constant distance without copying every wiggle (e.g. the limbus as tissue edge minus band
    width). Returned as points of a line from the moved start to the moved stop; both ends and corners inside the
    stretch are marked as corners."""
    closed = shape["kind"] == "closed"
    pts = shape["points"]
    n = len(pts)
    if not (0 <= start < n and 0 <= stop < n) or start == stop:
        raise ValueError(f"start and stop must be two different point numbers 0..{n - 1}")
    if start > stop and not closed:
        raise ValueError("start must be before stop on an open shape")
    sigma = max(2.0, abs(width) / 2) if sigma is None else float(sigma)
    C = resample(curve(shape, 1.0), closed, 1.0)
    m = len(C)
    mode = "wrap" if closed else "nearest"
    N = ndimage.gaussian_filter1d(normals(C, closed), sigma, axis=0, mode=mode)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    Moved = ndimage.gaussian_filter1d(C - width * N, sigma, axis=0, mode=mode)
    P = xy(pts)
    a, b = _nearest(C, P[[start, stop]])
    idx = np.arange(a, b + 1) if a < b else np.r_[a:m, 0:b + 1]
    run_ids = list(range(start, stop + 1)) if start < stop else list(range(start, n)) + list(range(0, stop + 1))
    inner = [k for k in run_ids[1:-1] if k in corner_ids(pts)]
    pos = {int(i): j for j, i in enumerate(idx)}
    marks = [0, len(idx) - 1] + [pos[i] for i in _nearest(C, P[inner]) if i in pos]
    return from_curve(Moved[idx], False, marks, spacing)


# ---------------------------------------------------------------- snapping to the image
def feature_map(im: np.ndarray, feature: str, sigma: float, inside: str | None = None) -> np.ndarray:
    """0..1 map that is high where the curve should lie. im: 2D float 0..1.
    edge: strongest intensity change; with inside "dark"/"bright" only changes of that sign across the curve count
    (handled in snap, here unsigned). ridge: bright line. valley: dark line. tissue_edge: border between
    background (black, or grey and uneven: normalised locally) and tissue, also for dim specimens. texture_edge:
    border between regions of different fine texture (e.g. dots vs smooth), at scale sigma."""
    from skimage.filters import sato
    if feature == "edge":
        g = ndimage.gaussian_gradient_magnitude(im, sigma)
    elif feature == "ridge":
        g = sato(im, sigmas=[sigma, 1.6 * sigma], black_ridges=False)
    elif feature == "valley":
        g = sato(im, sigmas=[sigma, 1.6 * sigma], black_ridges=True)
    elif feature == "tissue_edge":
        n = _tissue_level(ndimage.gaussian_filter(im, sigma))
        tissue = n > 0.5  # halfway between the local background and the local tissue level
        g = np.exp(-ndimage.distance_transform_edt(tissue) ** 2 / (2 * sigma ** 2)) * \
            np.exp(-ndimage.distance_transform_edt(~tissue) ** 2 / (2 * sigma ** 2))
        g = np.maximum(g, ndimage.gaussian_gradient_magnitude(n, 1.0))
    elif feature == "texture_edge":
        fine = np.abs(ndimage.gaussian_laplace(im, 1.5))
        dens = ndimage.gaussian_filter(fine, sigma)
        g = ndimage.gaussian_gradient_magnitude(dens, sigma / 2)
    else:
        raise ValueError(f"feature must be one of {FEATURES}")
    g = g.astype(np.float32)
    hi = np.percentile(g, 99.5)
    return np.clip(g / max(hi, 1e-9), 0, 1)


def _local_percentile(s: np.ndarray, q: float, window: int) -> np.ndarray:
    """Percentile q of s in a window x window neighbourhood, computed on a coarse grid (a large window at full
    resolution would be slow) and interpolated back."""
    f = max(1, window // 16)
    small = ndimage.percentile_filter(s[::f, ::f], q, size=max(3, window // f))
    rr, cc = np.mgrid[:s.shape[0], :s.shape[1]].astype(np.float32) / f
    return ndimage.map_coordinates(small, [rr, cc], order=1, mode="nearest")


def _tissue_level(s: np.ndarray) -> np.ndarray:
    """0 (background) .. 1 (tissue), normalised locally: background from a low and tissue from a high percentile
    in a large window, so a dim specimen on a grey or uneven background still gives a clear edge. The span is
    kept at least half the global one so windows of tissue only do not blow up its texture."""
    window = int(max(64, min(s.shape) // 2))
    lo = _local_percentile(s, 5, window)
    hi = _local_percentile(s, 95, window)
    glo, ghi = np.percentile(s, [5, 95])
    span = np.maximum(hi - lo, max(0.5 * (ghi - glo), 1e-6))
    return np.clip((s - lo) / span, 0, 1).astype(np.float32)


def snap(shape: dict, im: np.ndarray, origin: tuple[int, int], feature: str, reach: float, sigma: float = 2.0,
         stiffness: float = 1.0, section: tuple[int, int] | None = None, inside: str | None = None,
         spacing: float = 15.0, max_step: float = 3.0) -> tuple[list, dict]:
    """Move the curve (or the section between two point numbers) to the feature within `reach` px along its
    normals. A dynamic programme picks one offset per 2 px sample so that the feature is strong and the offset
    changes slowly (stiffness: cost per px of change) and never by more than `max_step` px between neighbouring
    samples (so it cannot jump across a narrow gap). The ends of a section, and corner points, stay fixed; the
    allowed shift grows with the distance from them (1 px per px), so the snapped part joins its neighbours
    without kinks. Only the snapped part gets new control points (every `spacing` px; 0 keeps every bend); the
    other points keep their coordinates. im: 2D 0..1 image whose [0, 0] is the absolute point `origin`. inside:
    "dark" or "bright" restricts edges to that sign (inside of a closed shape / left of an open one). The end
    points of an open shape stay fixed. If more than 80% of the samples free to move find only a weak feature,
    the points are returned unchanged and info["unchanged"] is set."""
    closed = shape["kind"] == "closed"
    pts0 = shape["points"]
    P = xy(pts0)
    n = len(P)
    cs = corner_ids(pts0)
    F = feature_map(im, feature, sigma)
    C = resample(curve(shape, 1.0), closed, 2.0)
    N = normals(C, closed)
    m = len(C)
    ci = np.array([int(np.argmin(np.linalg.norm(C - P[i], axis=1))) for i in range(n)])
    fixed = np.zeros(m, bool)
    if section is not None:
        a_, b_ = section
        if not (0 <= a_ < n and 0 <= b_ < n) or a_ == b_:
            raise ValueError(f"start and stop must be two different point numbers 0..{n - 1}")
        if a_ > b_ and not closed:
            raise ValueError("start must be before stop on an open shape")
        a, b = ci[a_], ci[b_]
        mov = np.zeros(m, bool)
        if a < b:
            mov[a + 1:b] = True
        else:
            mov[a + 1:] = True
            mov[:b] = True
        fixed = ~mov
    for k in cs:
        fixed[ci[k]] = True
    if not closed and section is None:
        fixed[0] = fixed[-1] = True
    if fixed.any():
        idx = np.flatnonzero(fixed)
        j = np.arange(m)
        dist = np.abs(j[:, None] - idx[None, :])
        if closed:
            dist = np.minimum(dist, m - dist)
        allowed = np.minimum(reach, 2.0 * dist.min(1))
    else:
        allowed = np.full(m, float(reach))
    K = int(np.ceil(reach))
    offs = np.arange(-K, K + 1, 1.0)
    pts = C[:, None, :] + offs[None, :, None] * N[:, None, :] - np.asarray(origin, float)
    cost = -ndimage.map_coordinates(F, [pts[..., 0], pts[..., 1]], order=1, mode="nearest")
    if feature == "edge" and inside in ("dark", "bright"):
        S = ndimage.gaussian_filter(im, sigma)
        o = ndimage.map_coordinates(S, [pts[..., 0] + 2 * N[:, None, 0], pts[..., 1] + 2 * N[:, None, 1]], order=1, mode="nearest")
        i_ = ndimage.map_coordinates(S, [pts[..., 0] - 2 * N[:, None, 0], pts[..., 1] - 2 * N[:, None, 1]], order=1, mode="nearest")
        good = (o - i_) > 0 if inside == "dark" else (o - i_) < 0
        cost = np.where(good, cost, 0.0)
    BIG = 1e6
    cost = np.where(np.abs(offs)[None, :] > allowed[:, None] + 1e-6, BIG, cost)
    # order the samples so that a closed curve starts at a fixed sample (then one pass suffices)
    if closed and fixed.any():
        start = int(np.flatnonzero(fixed)[0])
        order = np.r_[start:m, 0:start]
        laps = 1
    else:
        order = np.arange(m)
        laps = 2 if closed else 1
    Cc = np.vstack([cost[order]] * laps)
    trans = stiffness * np.abs(offs[:, None] - offs[None, :]) / 2.0
    trans = np.where(np.abs(offs[:, None] - offs[None, :]) > max_step, BIG, trans)
    acc = Cc[0].copy()
    back = np.zeros(Cc.shape, np.int32)
    for i in range(1, len(Cc)):
        tot = acc[:, None] + trans
        back[i] = np.argmin(tot, 0)
        acc = tot[back[i], np.arange(len(offs))] + Cc[i]
    sel = np.zeros(len(Cc), np.int32)
    sel[-1] = int(np.argmin(acc))
    for i in range(len(Cc) - 1, 0, -1):
        sel[i - 1] = back[i, sel[i]]
    sel_o = np.empty(m, np.int32)
    sel_o[order] = sel[-m:]
    d = offs[sel_o]
    new = C + d[:, None] * N
    strength = -cost[np.arange(m), sel_o]
    mv = ~fixed if fixed.any() else np.ones(m, bool)
    # "weak" relative to what this part of the curve offers at all: a dim section is judged against its own
    # best, but never below 0.05 (a flat image stays weak) and never above the old absolute 0.15
    best = np.where(cost < BIG / 2, -cost, 0.0).max(1)
    ref = float(np.percentile(best[mv], 90)) if mv.any() else 1.0
    cutoff = float(np.clip(0.3 * ref, 0.05, 0.15))
    weak = mv & (strength < cutoff)
    limit = mv & (np.abs(d) >= reach - 0.5)
    flagged = weak | limit  # a sample both weak and at the limit counts once
    info = {"samples": int(mv.sum()), "mean_shift_px": float(np.abs(d[mv]).mean()) if mv.any() else 0.0,
            "max_shift_px": float(np.abs(d[mv]).max()) if mv.any() else 0.0,
            "at_reach_limit": int(limit.sum()), "weak_samples": int(weak.sum()), "flagged": int(flagged.sum()),
            "weak_cutoff": cutoff, "marks": new[flagged][::3].round(1).tolist()}
    if mv.any() and weak.sum() > 0.8 * mv.sum():
        # the feature is not there: moving the curve would only follow noise
        info["unchanged"] = True
        if section is not None:
            info["section_now"] = list(section)
        return [list(p) for p in pts0], info
    simp = (lambda Q: simplify(Q, False, 1.0)) if spacing <= 0 else (lambda Q: resample(Q, False, spacing))
    if section is not None:
        A, B = section
        run_ids = list(range(A, B + 1)) if A < B else list(range(A, n)) + list(range(0, B + 1))
        stop_ids = [A] + [k for k in run_ids[1:-1] if k in cs] + [B]  # corners inside the section stay
        mid = []
        for j, (ka, kb) in enumerate(zip(stop_ids[:-1], stop_ids[1:])):
            u, v = ci[ka], ci[kb]
            seg = new[u:v + 1] if u < v else np.vstack([new[u:], new[:v + 1]])
            if j:
                mid.append([float(P[ka][0]), float(P[ka][1]), 1.0])  # exactly where it was
            mid += [list(map(float, q)) for q in simp(seg)[1:-1]]
        keep = [list(p) for p in pts0]
        if A < B:
            out = keep[:A + 1] + mid + keep[B:]
            info["section_now"] = [A, A + len(mid) + 1]
        else:
            out, r = keep_corner_order(pts0, keep[B:A + 1] + mid)
            info["section_now"] = [(A - B - r) % len(out), (0 - r) % len(out)]
        return out, info
    if cs:
        out = []
        for run in _split_at_corners(n, cs, closed):
            i0, i1 = ci[run[0]], ci[run[-1]]
            seg = new[i0:i1 + 1] if i0 < i1 else np.vstack([new[i0:], new[:i1 + 1]])
            R = simp(seg).tolist()
            out.append([*pts0[run[0]][:2], 1.0] if run[0] in cs else R[0])
            out += R[1:-1]
        if not closed:
            out.append(list(pts0[-1]))
        return out, info
    if closed:
        return (simplify(new, True, 1.0) if spacing <= 0 else resample(new, True, spacing)).tolist(), info
    R = simp(new).tolist()
    R[0], R[-1] = list(pts0[0]), list(pts0[-1])
    return R, info


SNAP_KEYS = ("corners", "start", "stop", "feature", "reach", "sigma", "stiffness", "inside", "channels", "spacing",
             "max_step")


def snap_sections(shape: dict, sections: list[dict], image_for) -> tuple[list, list[dict]]:
    """Snap several sections one after another. Each section is a dict with corners [a, b] (or start/stop),
    feature, reach and optionally the other snap settings. Corner numbers are resolved on the current points
    before each snap, so they stay right while point numbers shift. image_for(shape, reach, sigma, channels)
    returns (image, origin) covering the shape. Returns the final points and one info per section."""
    pts = [list(p) for p in shape["points"]]
    closed = shape["kind"] == "closed"
    infos = []
    for k, sec in enumerate(sections):
        bad = set(sec) - set(SNAP_KEYS)
        if bad or "feature" not in sec or "reach" not in sec:
            raise ValueError(f"section {k}: needs feature and reach; allowed keys {SNAP_KEYS}; unknown {sorted(bad)}")
        if sec.get("corners") is not None and (sec.get("start") is not None or sec.get("stop") is not None):
            raise ValueError(f"section {k}: give corners or start/stop, not both")
        if sec.get("corners") is not None:
            span = corner_section(pts, sec["corners"], closed)
        elif sec.get("start") is not None and sec.get("stop") is not None:
            span = (int(sec["start"]), int(sec["stop"]))
        else:
            raise ValueError(f"section {k}: give corners [a, b] or start and stop")
        cur = shape | {"points": pts}
        sigma = float(sec.get("sigma", 2.0))
        im, origin = image_for(cur, float(sec["reach"]), sigma, sec.get("channels"))
        pts, info = snap(cur, im, origin, sec["feature"], float(sec["reach"]), sigma,
                         float(sec.get("stiffness", 1.0)), span, sec.get("inside"), float(sec.get("spacing", 15.0)),
                         float(sec.get("max_step", 3.0)))
        info["section"] = sec.get("corners") or [sec.get("start"), sec.get("stop")]
        infos.append(info)
    for info in infos[:-1]:  # later snaps renumber the points: only the last range is still right
        info.pop("section_now", None)
    return pts, infos


def from_mask(mask: np.ndarray, origin: tuple[int, int], tolerance: float = 1.5) -> list:
    """Outline of the largest region of a mask as control points."""
    from skimage.measure import find_contours
    cs = find_contours(np.pad(mask.astype(float), 1), 0.5)
    if not cs:
        raise ValueError("empty mask")
    C = max(cs, key=len) - 1 + np.asarray(origin, float)
    return simplify(C, True, tolerance).tolist()
