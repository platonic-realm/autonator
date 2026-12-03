"""Reassemble NucSeg tiles into their source regions (row/column layout inferred from edge continuity)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from autonator_lab.histo_miner import data


def _edge_cost(a: np.ndarray, b: np.ndarray, axis: int) -> float:
    """Mean abs difference between the touching edges (axis 1: a left of b; axis 0: a above b)."""
    if axis == 1:
        return float(np.abs(a[:, -1].astype(float) - b[:, 0].astype(float)).mean())
    return float(np.abs(a[-1].astype(float) - b[0].astype(float)).mean())


def _inner_cost(tiles: list[np.ndarray]) -> float:
    """Typical difference between adjacent pixel columns inside a tile (reference scale)."""
    return float(np.mean([np.abs(np.diff(t.astype(float), axis=1)).mean() for t in tiles]))


def layout(tiles: dict[int, np.ndarray]) -> dict:
    """Pick (cols, order) for tiles numbered 1..N. Returns positions {tile: (row, col)} and a score."""
    n = len(tiles)
    idx = sorted(tiles)
    assert idx == list(range(1, n + 1)), "tiles must be 1..N"
    best = None
    for order in ("row", "col"):
        for cols in range(1, n + 1):
            if n % cols:
                continue
            rows = n // cols
            pos = {}
            for k in idx:
                i = k - 1
                pos[k] = (i // cols, i % cols) if order == "row" else (i % rows, i // rows)
            inv = {v: k for k, v in pos.items()}
            costs = []
            for (r, c), k in inv.items():
                if (r, c + 1) in inv:
                    costs.append(_edge_cost(tiles[k], tiles[inv[(r, c + 1)]], 1))
                if (r + 1, c) in inv:
                    costs.append(_edge_cost(tiles[k], tiles[inv[(r + 1, c)]], 0))
            if not costs:
                continue
            score = float(np.mean(costs))
            if best is None or score < best["score"]:
                best = {"cols": cols, "rows": rows, "order": order, "pos": pos, "score": score}
    if best is None:  # single tile
        best = {"cols": 1, "rows": 1, "order": "row", "pos": {idx[0]: (0, 0)}, "score": 0.0}
    best["inner"] = _inner_cost(list(tiles.values()))
    return best


def all_regions() -> dict[tuple[int, int], dict]:
    """{(slide, region): {"patches": {tile: Patch}, "layout": ...}}"""
    groups = defaultdict(dict)
    for p in data.patches():
        groups[(p.slide, p.region)][p.tile] = p
    out = {}
    for key, ps in groups.items():
        tiles = {k: p.image() for k, p in ps.items()}
        out[key] = {"patches": ps, "layout": layout(tiles)}
    return out


def mosaic(region: dict) -> np.ndarray:
    lay = region["layout"]
    any_p = next(iter(region["patches"].values()))
    h, w = any_p.image().shape[:2]
    m = np.full((lay["rows"] * h, lay["cols"] * w, 3), 255, np.uint8)
    for k, p in region["patches"].items():
        r, c = lay["pos"][k]
        m[r * h:(r + 1) * h, c * w:(c + 1) * w] = p.image()
    return m
