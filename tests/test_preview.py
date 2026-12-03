"""The preview renderer on tiny synthetic examples of each data family, from files and from a task."""
import json

import numpy as np
import pytest
from PIL import Image

from autonator.preview import build_preview
from autonator.preview.__main__ import main as preview_main
from autonator.preview.sources import Item, from_files, from_tasks
from autonator.preview.timelapse import read_track_table


def disk(shape, centre, radius):
    grid = np.mgrid[tuple(slice(0, n) for n in shape)]
    return sum((g - c) ** 2 for g, c in zip(grid, centre)) < radius ** 2


def test_2d_from_files_with_seeded_sample(tmp_path):
    (tmp_path / "raw").mkdir()
    (tmp_path / "ann").mkdir()
    for k in range(5):
        lab = (disk((64, 80), (20 + k * 5, 30), 10) * 1 + disk((64, 80), (40, 60), 8) * 2).astype(np.uint8)
        rgb = np.stack([lab * 60 + 20] * 3, -1).astype(np.uint8)
        Image.fromarray(rgb).save(tmp_path / "raw" / f"img{k}.png")
        Image.fromarray(lab).save(tmp_path / "ann" / f"img{k}_mask.png")
    items = from_files([tmp_path / "raw" / f"img{k}.png" for k in range(5)], tmp_path / "ann", "yxc", "_mask",
                       classes={"nucleus": 1, "vessel": 2})
    assert len(items) == 5
    rec = build_preview(items, "2d", tmp_path / "preview", seed=3, n=3, source="test")
    again = build_preview(items, "2d", tmp_path / "preview2", seed=3, n=3, source="test")
    assert list(rec["items"]) == list(again["items"]) and rec["sampled"] == 3 and rec["of"] == 5
    html = (tmp_path / "preview" / "index.html").read_text()
    assert "seed <b>3</b>" in html
    for files in rec["items"].values():
        im = np.asarray(Image.open(tmp_path / "preview" / files[0]))
        assert im.shape[1] > 2 * 80
        assert (im[..., :3] == [255, 0, 255]).all(-1).any()  # the first class's outline colour
    assert json.loads((tmp_path / "preview" / "preview.json").read_text())["seed"] == 3


def test_volume_from_a_task_has_slices_sections_and_surface(configured, ball_3d):
    configured.create_task(name="vol", image=str(ball_3d), axes="zyx", pixel_size=[2.0, 1.0, 1.0],
                           classes={"ball": 1})
    configured.paint_polygon(task="vol", points=[[15, 15], [15, 33], [33, 33], [33, 15]], class_name="ball",
                             axis="z", index=12)
    for z in range(6, 18):
        configured.paint_polygon(task="vol", points=[[18, 18], [18, 30], [30, 30], [30, 18]], class_name="ball",
                                 axis="z", index=z)
    root = configured.store().root
    rec = build_preview(from_tasks(root), "volume", root.parent / "preview", seed=0, n=5)
    assert rec["items"]["vol"] == ["vol/slices.png", "vol/sections.png", "vol/surface.png"]
    surface = np.asarray(Image.open(root.parent / "preview" / "vol" / "surface.png"))
    assert surface.std() > 5  # something was drawn


def test_timelapse_with_track_table(tmp_path):
    T = 6
    image = np.zeros((T, 48, 64), np.float32)
    labels = np.zeros((T, 48, 64), np.uint16)
    for t in range(T):
        if t < 3:
            labels[t][disk((48, 64), (24, 10 + 4 * t), 6)] = 1
        else:  # cell 1 divides into 2 and 3
            labels[t][disk((48, 64), (14, 22 + 3 * t), 5)] = 2
            labels[t][disk((48, 64), (34, 22 + 3 * t), 5)] = 3
        image[t] = labels[t] > 0
    (tmp_path / "tracks.txt").write_text("1 0 2 0\n2 3 5 1\n3 3 5 1\n")
    tracks = read_track_table(tmp_path / "tracks.txt")
    assert tracks[3] == (3, 5, 1)
    item = Item(name="movie", image=image, labels=labels)
    rec = build_preview([item], "timelapse", tmp_path / "preview", seed=1, tracks={"movie": tracks})
    files = rec["items"]["movie"]
    assert files[0] in ("movie/segmented.mp4", "movie/segmented.gif")
    for f in files:
        assert (tmp_path / "preview" / f).stat().st_size > 0
    assert {f.split("/")[1] for f in files[1:]} == {"mask_frames.png", "trajectories.png", "lineage.png"}


def test_large_image_overview_and_tiles(tmp_path):
    image = np.random.default_rng(0).random((900, 1200)).astype(np.float32)
    labels = np.zeros((900, 1200), np.uint8)
    labels[200:500, 300:700] = 1
    item = Item(name="slide", image=image, labels=labels, classes={"tumour": 1})
    rec = build_preview([item], "large", tmp_path / "preview", seed=2)
    assert rec["items"]["slide"][0] == "slide/overview.png" and len(rec["items"]["slide"]) == 5


def test_command_line_from_files(tmp_path):
    (tmp_path / "raw").mkdir()
    (tmp_path / "ann").mkdir()
    np.save(tmp_path / "raw" / "a.npy", np.random.default_rng(0).random((2, 32, 40)).astype(np.float32))  # c y x
    np.save(tmp_path / "ann" / "a.npy", disk((32, 40), (16, 20), 8).astype(np.uint8))
    preview_main(["--family", "2d", "--images", str(tmp_path / "raw"), "--labels", str(tmp_path / "ann"),
                  "--axes", "cyx", "--out", str(tmp_path / "preview"), "--seed", "5"])
    assert (tmp_path / "preview" / "a.png").exists()
    with pytest.raises(SystemExit):
        preview_main(["--family", "2d", "--out", str(tmp_path / "x")])
