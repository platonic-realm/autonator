"""Views: contrast stretch, and that compose() puts each voxel where panel_geometry() says (tools rely on this to
draw points and shapes on top of a view)."""
import numpy as np
import pytest

from autonator import render


def test_stretch_maps_to_full_range_and_handles_channels():
    a = np.linspace(100, 200, 1000).reshape(20, 50)
    s = render.stretch(a)
    assert s.dtype == np.uint8 and s.min() == 0 and s.max() == 255
    rgb = render.stretch(np.stack([a, a[::-1], a], -1))
    assert rgb.shape == (20, 50, 3)
    assert render.stretch(np.full((4, 4), 7.0)).max() == 0  # flat images do not divide by zero


@pytest.mark.parametrize("shape", [(60, 80), (300, 200), (2500, 1200)])
@pytest.mark.parametrize("raw_too", [True, False])
def test_compose_geometry_matches_panel_geometry(shape, raw_too):
    H, W = shape
    img = np.zeros(shape, np.uint8)
    lab = np.zeros(shape, np.int32)
    r, c = H // 3, W // 4
    lab[r:r + max(4, H // 20), c:c + max(4, W // 20)] = 1  # a block, so it survives downscaling
    im = render.compose(img, [(lab, {1: (255, 0, 0)}, "fill")], origin=(1000, 2000), axes=("y", "x"),
                        px_size=0.5, unit="um", title="t", raw_too=raw_too)
    x0, y0, k = render.panel_geometry(H, W, panel=1 if raw_too else 0)
    a = np.asarray(im)
    X, Y = int(x0 + (c + 2) * k), int(y0 + (r + 2) * k)
    assert a[Y, X, 0] > 100 and a[Y, X, 1] < 100  # inside the block: red
    assert a[int(y0 + 2), int(x0 + 2)].max() < 50  # the panel's corner: black image, no label


def test_class_colors_follow_value_order():
    cols = render.class_colors({"b": 2, "a": 1})
    assert cols[1] == render.PALETTE[0] and cols[2] == render.PALETTE[1]


def test_png_and_jpeg_bytes():
    im = render.compose(np.zeros((10, 10), np.uint8), [], (0, 0), ("y", "x"), 1.0, "px", "t")
    assert render.png(im)[:4] == b"\x89PNG" and render.jpeg(im)[:2] == b"\xff\xd8"
