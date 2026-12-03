"""Dataset access. Raw images only: ground-truth maps are read solely by autonator_lab.histo_miner.evaluate."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from autonator_lab import paths

ROOT = paths.HISTO_MINER_DATA
NUCSEG = ROOT / "nucseg" / "NucSeg_OriginalFormat"
TUMSEG = ROOT / "tumseg" / "TumSeg"
TILE_RE = re.compile(r"nucseg_(\d+)_Region(\d+)_tile(\d+)")


@dataclass(frozen=True)
class Patch:
    name: str
    split: str
    slide: int
    region: int
    tile: int
    magnification: str  # "40x" or "20x"

    @property
    def path(self) -> Path:
        return NUCSEG / self.split / "RawImages" / f"{self.name}.npy"

    def image(self) -> np.ndarray:
        """RGB uint8, H x W x 3."""
        a = np.load(self.path)
        return np.ascontiguousarray(a[..., :3]).astype(np.uint8)


def magnifications() -> dict[int, str]:
    out = {}
    with open(ROOT / "raw" / "NucSeg_PatientID.csv") as f:
        for row in csv.DictReader(f, delimiter=";"):
            out[int(row["image.name"].split("_")[1])] = row["resolution"].strip()
    return out


def patches(split: str | None = None) -> list[Patch]:
    mags = magnifications()
    out = []
    for s in ("Train", "Val") if split is None else (split,):
        for p in sorted((NUCSEG / s / "RawImages").glob("*.npy")):
            m = TILE_RE.fullmatch(p.stem)
            if m is None:
                raise ValueError(f"unexpected name {p.name}")
            slide, region, tile = map(int, m.groups())
            out.append(Patch(p.stem, s, slide, region, tile, mags[slide]))
    return out


def slides() -> list[tuple[str, Path]]:
    """TumSeg whole-slide thumbnails (1.25x): (name, tif path)."""
    return [(p.stem, p) for s in ("Train", "Val") for p in sorted((TUMSEG / s / "images").glob("*.tif"))]
