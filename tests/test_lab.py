"""Light checks of the lab code: everything compiles, the paths follow the environment, and the Histo-Miner
toolkit's small scoring functions behave. No data, no GPU, no model weights."""
import importlib
import py_compile
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
DATASETS = ["histo-miner", "transienttrack", "gbm-seg", "mitoem2-jurkat-cristae", "cornea-flatmounts"]


def lab_python_files() -> list[Path]:
    files = sorted(REPO.glob("scripts/*/*.py")) + [REPO / "scripts/build_views.py"]
    return files + sorted((REPO / "src/autonator_lab").rglob("*.py"))


@pytest.mark.parametrize("path", lab_python_files(), ids=lambda p: str(p.relative_to(REPO)))
def test_compiles(path: Path):
    # The dataset scripts run their pipeline at import, so compiling is the check that works without data.
    py_compile.compile(str(path), doraise=True)


@pytest.mark.parametrize("name", DATASETS)
def test_every_dataset_has_scripts_and_docs(name: str):
    assert any((REPO / "scripts" / name).iterdir())
    for doc in ("brief.md", "report.md"):
        assert (REPO / "docs/datasets" / name / doc).is_file()


def test_paths_follow_environment(tmp_path):
    # A fresh interpreter, because the module reads the environment once at import.
    code = "from autonator_lab import paths; print(paths.CORNEA_WORK); print(paths.MITO_EM_VOLUME)"
    env = {"AUTONATOR_LAB_ROOT": str(tmp_path / "lab"), "AUTONATOR_MITO_EM_ROOT": str(tmp_path / "em"),
           "PYTHONPATH": str(REPO / "src")}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    cornea, volume = out.stdout.split()
    assert cornea == str(tmp_path / "lab/data/cornea/work")
    assert volume == str(tmp_path / "em/Dataset002_ME2-Jurkat_test01_volume.zarr")


@pytest.mark.parametrize("module", ["paths", "histo_miner.data", "histo_miner.nuclei", "histo_miner.regions",
                                    "histo_miner.evaluate", "histo_miner.viz", "histo_miner.tumseg",
                                    "histo_miner.toolkit", "histo_miner.cli", "histo_miner.segment"])
def test_imports(module: str):
    pytest.importorskip("skimage")
    importlib.import_module(f"autonator_lab.{module}")


def test_tile_names_parse():
    from autonator_lab.histo_miner import data
    m = data.TILE_RE.search("nucseg_2_Region6_tile70")
    assert m is not None and m.groups() == ("2", "6", "70")


def test_match_and_panoptic_quality():
    pytest.importorskip("skimage")
    from autonator_lab.histo_miner import evaluate
    gt = np.zeros((20, 20), int)
    gt[2:8, 2:8] = 1
    gt[12:18, 12:18] = 2
    pred = np.zeros_like(gt)
    pred[2:8, 2:9] = 5  # overlaps nucleus 1 well (IoU 36/42)
    pred[0:2, 15:20] = 6  # matches nothing
    matched, missed, extra = evaluate.match(gt, pred)
    assert [(g, p) for g, p, _ in matched] == [(1, 5)]
    assert missed == [2] and extra == [6]
    quality = evaluate.pq([iou for _, _, iou in matched], fp=len(extra), fn=len(missed))
    assert quality == pytest.approx((36 / 42) / (1 + 0.5 * 2))


def test_instance_class_takes_the_majority():
    pytest.importorskip("skimage")
    from autonator_lab.histo_miner import evaluate
    inst = np.array([[1, 1, 1], [2, 2, 0]])
    cls = np.array([[4, 4, 5], [0, 3, 0]])
    assert evaluate.instance_class(inst, cls) == {1: 4, 2: 3}
