"""Where the lab's data, models and results live.

The defaults are the lab's locations on its Slurm cluster (Lyn): one project folder with `data/`, `runs/`,
`results/`, `tools/` and `code/` (a copy of the development repository). Elsewhere, set the environment
variables below; every path in the dataset scripts is derived from them.

- `AUTONATOR_LAB_ROOT`: the project folder (default `/projects/ag-bozek/afatehi/autonator`).
- `AUTONATOR_MITO_EM_ROOT`: the MitoEM 2.0 Jurkat cristae data as shared by the lab
  (default `/projects/ag-bozek/data/MITO_EM/cristae`, read-only, outside the project folder).
- `AUTONATOR_CORNEA_VIEW_DIR`: the local copy used by the cornea outline viewer on a workstation
  (default `scratch/cornea_fix`, relative to the working directory).
"""
import os
from pathlib import Path

LAB_ROOT = Path(os.environ.get("AUTONATOR_LAB_ROOT", "/projects/ag-bozek/afatehi/autonator"))
DATA = LAB_ROOT / "data"
RUNS = LAB_ROOT / "runs"
RESULTS = LAB_ROOT / "results"
TOOLS = LAB_ROOT / "tools"
# The development repository's scratch folder, synced to the cluster; some hand-made inputs were kept there.
DEV_SCRATCH = LAB_ROOT / "code" / "scratch"

# cornea-flatmounts: corneal flatmounts (cornea outline, blood vessels)
CORNEA_DATA = DATA / "cornea"
CORNEA_WORK = CORNEA_DATA / "work"  # per-eye images, stacks, polygons (made by cornea_prepare / cornea_stack)
# 1/16-scale U-Net; the 1/8-scale model is scored against it
CORNEA_X16_MODEL = RUNS / "mcp/tasks/cornea16b/models/c16_unet_final3.pt"
CORNEA_REDRAWN = DEV_SCRATCH / "cornea_fix/new"  # outlines redrawn after the author's corrections
CORNEA_CORRECTIONS = DEV_SCRATCH / "cornea_corr/Correction"  # the author's marked corrections (Cornea/, Vessel/)
CORNEA_VIEW_DIR = Path(os.environ.get("AUTONATOR_CORNEA_VIEW_DIR", "scratch/cornea_fix"))
VESSEL_V1_MODEL = RUNS / "vessels/vessel_unet.pt"  # first vessel U-Net; v2 is scored against it

# gbm-seg: glomerular basement membrane, 3D confocal
GBM_DATA = DATA / "gbm"
GBM_UNLABELLED = GBM_DATA / "ds_test_unlabeled/ds_test_unlabeled"  # the 62 volumes annotated
GBM_EXPERT_TEST = GBM_DATA / "ds_test_labeled/ds_test_labeled"  # crops labelled by three experts
GBM_TRAIN = GBM_DATA / "ds_train/ds_train"

# transienttrack: cell tracking, widefield time-lapse
TRACKING_DATA = DATA / "tracking"
TRACKING_RAW = TRACKING_DATA / "raw"  # NNN/images/*.tif, extracted per video

# mitoem2-jurkat-cristae: mitochondrial membranes, FIB-SEM
MITO_EM_ROOT = Path(os.environ.get("AUTONATOR_MITO_EM_ROOT", "/projects/ag-bozek/data/MITO_EM/cristae"))
MITO_EM_VOLUME = MITO_EM_ROOT / "Dataset002_ME2-Jurkat_test01_volume.zarr"
MITO_EM_EXPERT_LABELS = MITO_EM_ROOT / "labels"  # one npz per expert-labelled mitochondrion
MITO_DATA = DATA / "em"  # MitoEM 2.0 instance labels and their placement in the block

# histo-miner: H&E nuclei and tumour regions (Zenodo 15973142)
HISTO_MINER_DATA = DATA / "histominer"
CELLVIT_REPO = TOOLS / "CellViT-plus-plus"  # checkout of CellViT++ with its SAM-H weights
