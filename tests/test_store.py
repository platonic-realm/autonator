"""Tasks: formats, creation, edits and undo."""
import json

import numpy as np
import pytest
from PIL import Image

from autonator.store import Store, TaskSpec, open_array


def make_task(tmp_path, shape=(20, 30), axes="yx", **kw):
    p = tmp_path / "im.npy"
    np.save(p, np.arange(np.prod(shape), dtype=np.float32).reshape(shape))
    store = Store(tmp_path / "tasks")
    return store, store.create(TaskSpec(name="t", image=str(p), axes=axes, pixel_size=[1.0] * len(axes.replace("c", "")),
                                        classes={"cell": 1, "edge": 2}, **kw))


def test_create_task_reads_shape_and_refuses_duplicates(tmp_path):
    store, t = make_task(tmp_path)
    assert t.shape == (20, 30) and t.spatial == ["y", "x"] and t.channels == 1
    assert store.names() == ["t"]
    assert json.loads((tmp_path / "tasks" / "t" / "task.json").read_text())["classes"] == {"cell": 1, "edge": 2}
    with pytest.raises(ValueError, match="exists"):
        store.create(TaskSpec(name="t", image=t.spec.image, axes="yx", pixel_size=[1, 1]))


def test_wrong_axes_leave_no_task_behind(tmp_path):
    p = tmp_path / "im.npy"
    np.save(p, np.zeros((4, 5), np.float32))
    store = Store(tmp_path / "tasks")
    with pytest.raises(ValueError, match="do not match"):
        store.create(TaskSpec(name="bad", image=str(p), axes="zyx", pixel_size=[1, 1, 1]))
    assert store.names() == []


def test_channels_come_last_and_planes_of_a_volume(tmp_path):
    p = tmp_path / "vol.npy"
    np.save(p, np.random.default_rng(0).random((5, 2, 6, 7)).astype(np.float32))  # z c y x
    store = Store(tmp_path / "tasks")
    t = store.create(TaskSpec(name="v", image=str(p), axes="zcyx", pixel_size=[2, 1, 1]))
    assert t.shape == (5, 6, 7) and t.channels == 2
    axes, box = t.plane("z", 3)
    assert axes == ["y", "x"] and t.image(box).shape == (6, 7, 2)
    axes, box = t.plane("y", 0)
    assert axes == ["z", "x"] and t.image(box).shape == (5, 7, 2)
    with pytest.raises(ValueError, match="outside"):
        t.plane("z", 5)


def test_apply_paint_fill_erase_and_undo(tmp_path):
    _, t = make_task(tmp_path)
    box = (slice(0, 10), slice(0, 10))
    m = np.zeros((10, 10), bool)
    m[2:6, 2:6] = True
    e1 = t.apply("semantic", box, m, 1, "paint", "square")
    assert e1["changed_voxels"] == 16 and int(np.asarray(t.semantic[:]).sum()) == 16
    m2 = np.zeros((10, 10), bool)
    m2[4:8, 4:8] = True
    e2 = t.apply("semantic", box, m2, 2, "fill", "only empty voxels")
    assert e2["changed_voxels"] == 16 - 4
    sem = np.asarray(t.semantic[:])
    assert sem[5, 5] == 1 and sem[7, 7] == 2
    with pytest.raises(ValueError, match="later edits overlap"):
        t.undo(e1["edit"])
    t.undo(e2["edit"])
    t.undo(e1["edit"])
    assert not np.asarray(t.semantic[:]).any()
    with pytest.raises(ValueError, match="already undone"):
        t.undo(e1["edit"])
    e3 = t.apply("semantic", box, m, 1, "paint", "again")
    assert e3["edit"] == 3 and [e["edit"] for e in t.edits()] == [1, 2, 3]
    t.apply("semantic", box, np.ones((10, 10), bool), 1, "erase", "erase class 1 only")
    assert not np.asarray(t.semantic[:]).any()


def test_per_voxel_values_in_the_instance_layer(tmp_path):
    _, t = make_task(tmp_path)
    vals = np.zeros((20, 30), np.uint32)
    vals[1:3, 1:3], vals[5:9, 5:9] = 7, 8
    t.apply("instances", (slice(None), slice(None)), vals > 0, 0, "paint", "two objects", values=vals)
    assert set(np.unique(np.asarray(t.instances[:]))) == {0, 7, 8}


@pytest.mark.parametrize("suffix", [".npy", ".npz", ".png", ".tif", ".zarr"])
def test_open_array_formats(tmp_path, suffix):
    a = (np.arange(48).reshape(6, 8) % 7).astype(np.uint8)
    p = tmp_path / f"a{suffix}"
    key = None
    if suffix == ".npy":
        np.save(p, a)
    elif suffix == ".npz":
        np.savez(p, img=a)
        key = "img"
    elif suffix == ".png":
        Image.fromarray(a).save(p)
    elif suffix == ".tif":
        tifffile = pytest.importorskip("tifffile")
        tifffile.imwrite(p, a)
    else:
        import zarr
        zarr.open_array(str(p), mode="w", shape=a.shape, dtype=a.dtype)[:] = a
    assert np.array_equal(np.asarray(open_array(str(p), key)[:]), a)
    with pytest.raises(ValueError, match="unsupported"):
        open_array(str(tmp_path / "a.bmp"), None)
