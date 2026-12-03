"""Shared fixtures. Nothing here needs a GPU or model weights: tools that run a model are tested with the model
function replaced."""
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def configured(tmp_path):
    """The server's tools, called directly as functions, on an empty tasks folder."""
    pytest.importorskip("mcp")
    from autonator.server import app, core  # noqa: F401  (importing app registers every tool)
    core.configure(tmp_path / "tasks")
    core.CANDIDATES.clear()
    return SimpleNamespace(**core.TOOLS, get_task=core.get_task, store=core.store)


@pytest.fixture
def blobs_2d(tmp_path):
    """A 2D image (two bright disks on a dark background) saved as .npy; returns its path."""
    yy, xx = np.mgrid[:120, :160]
    im = 0.1 + 0.8 * ((yy - 40) ** 2 + (xx - 50) ** 2 < 15 ** 2) + 0.8 * ((yy - 80) ** 2 + (xx - 110) ** 2 < 20 ** 2)
    p = tmp_path / "blobs.npy"
    np.save(p, im.astype(np.float32))
    return p


@pytest.fixture
def ball_3d(tmp_path):
    """A 3D volume (a bright ball) saved as .npy; returns its path."""
    zz, yy, xx = np.mgrid[:24, :48, :48]
    im = 0.1 + 0.8 * ((zz - 12) ** 2 + (yy - 24) ** 2 + (xx - 24) ** 2 < 9 ** 2)
    p = tmp_path / "ball.npy"
    np.save(p, im.astype(np.float32))
    return p
