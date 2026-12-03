"""Datasets, toolset versions and provenance: membership, immutable toolsets, automatic cuts, diffs, stamps on
edits and exports, release records, the web pages, and tasks made before datasets existed."""
import asyncio
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from autonator import models

SQUARE = [[25, 35], [25, 65], [55, 65], [55, 35]]


@pytest.fixture
def ds(configured, blobs_2d):
    """Dataset "blobs" holding task "flat"; task "loose" in no dataset."""
    configured.dataset_create(name="blobs", description="two disks")
    configured.create_task(name="flat", image=str(blobs_2d), axes="yx", pixel_size=[0.5, 0.5], unit="um",
                           classes={"blob": 1}, dataset="blobs")
    configured.create_task(name="loose", image=str(blobs_2d), axes="yx", pixel_size=[0.5, 0.5], classes={"blob": 1})
    return configured


def last_edit(c, task):
    return c.get_task(task).edits()[-1]


def save_recipe(name, dataset=None):
    from autonator.server import recipes
    steps = [{"tool": "paint_polygon", "args": {"task": "{task}", "points": SQUARE, "class_name": "blob"}}]
    asyncio.run(recipes.save_recipe(name=name, description="paint a square", steps=steps,
                                    params={"task": {"required": True}}, dataset=dataset))


def test_tasks_belong_to_at_most_one_dataset(ds):
    from mcp.server.mcpserver.exceptions import ToolError
    assert ds.get_task("flat").spec.dataset == "blobs"
    assert json.loads(ds.task_info(task="flat"))["dataset"] == "blobs"
    ds.dataset_create(name="other", tasks=["loose"])
    with pytest.raises(ToolError, match="belongs to dataset other"):
        ds.dataset_attach(dataset="blobs", tasks=["loose"])
    assert "moved ['loose (from other)']" in ds.dataset_attach(dataset="blobs", tasks=["loose"], move=True)
    datasets = ds.store().datasets
    assert datasets.info("blobs")["tasks"] == ["flat", "loose"] and datasets.info("other")["tasks"] == []
    with pytest.raises(ToolError, match="no dataset"):
        ds.create_task(name="x", image="nowhere.npy", axes="yx", pixel_size=[1, 1], dataset="missing")
    assert "blobs: two disks" in ds.list_datasets()


def test_toolsets_are_immutable_and_cut_only_on_change(ds):
    datasets = ds.store().datasets
    v1 = datasets.toolset("blobs", 1)
    assert v1["note"] == "created" and v1["server"]["version"] == "0.3.0" and v1["recipes"] == {}
    path = datasets.dir / "blobs" / "toolset_v1.json"
    assert not os.access(path, os.W_OK) or os.geteuid() == 0
    assert "no new version" in ds.toolset_cut(dataset="blobs", note="again")
    ds.dataset_params(dataset="blobs", params={"threshold": 0.4})
    assert "toolset v2" in ds.toolset_cut(dataset="blobs", note="threshold set")
    assert datasets.toolset("blobs", 1) == v1
    assert json.loads(ds.toolset_show(dataset="blobs"))["params"] == {"threshold": 0.4}
    with pytest.raises(FileExistsError):
        open(path, "x")


def test_changed_recipe_or_model_cuts_a_version_at_the_next_edit(ds):
    ds.paint_polygon(task="flat", points=SQUARE, class_name="blob")
    assert last_edit(ds, "flat")["provenance"] == {"dataset": "blobs", "toolset": 1, "tool": "paint_polygon"}
    save_recipe("square")
    assert "recipe added square" in ds.list_datasets()  # pending, not yet cut
    ds.erase(task="flat", region=[0, 0, 10, 10])
    assert last_edit(ds, "flat")["provenance"]["toolset"] == 2
    ts = ds.store().datasets.toolset("blobs", 2)
    assert ts["note"] == "auto: recipe added square" and len(ts["recipes"]["square"]) == 64

    save_recipe("square")  # saved again unchanged: no new version
    ds.erase(task="flat", region=[0, 0, 10, 10])
    assert last_edit(ds, "flat")["provenance"]["toolset"] == 2

    (ds.get_task("flat").root / "models").mkdir()
    (ds.get_task("flat").root / "models" / "head.pt").write_bytes(b"weights")
    ds.run_recipe(name="square", args={"task": "flat"})
    prov = last_edit(ds, "flat")["provenance"]
    assert prov == {"dataset": "blobs", "toolset": 3, "tool": "paint_polygon", "via": ["run_recipe"]}
    assert ds.store().datasets.toolset("blobs", 3)["note"] == "auto: model added flat/head"


def test_recipe_of_another_dataset_is_not_in_the_toolset(ds):
    ds.dataset_create(name="other")
    save_recipe("theirs", dataset="other")
    assert "no changes" in ds.toolset_diff(dataset="blobs", a=1, b=1)
    assert ds.store().datasets.pending("blobs") == {}
    assert "theirs" in ds.list_recipes(dataset="other") and "theirs" not in ds.list_recipes(dataset="blobs")


def test_diff_lists_what_changed(ds):
    ds.dataset_params(dataset="blobs", params={"threshold": 0.4, "sigma": 2})
    save_recipe("square")
    ds.toolset_cut(dataset="blobs", note="first method")
    ds.dataset_params(dataset="blobs", params={"threshold": 0.5})
    from autonator.server import recipes
    asyncio.run(recipes.remove_recipe(name="square"))
    ds.toolset_cut(dataset="blobs", note="tuned")
    out = ds.toolset_diff(dataset="blobs")
    assert out.startswith("toolset v2 -> v3 of blobs: recipe removed square; parameter changed threshold")
    changes = json.loads(out.split("\n", 1)[1])
    assert changes == {"recipes": {"removed": ["square"]}, "params": {"changed": ["threshold"]}}
    assert "recipe added square; parameter added sigma, threshold" in ds.toolset_diff(dataset="blobs", a=1, b=2)


def test_provenance_on_accept_shape_import_and_export(ds, tmp_path, monkeypatch):
    def fake_sam(img, points, labels, box, multimask=True):
        m = np.zeros(img.shape[:2], bool)
        m[10:20, 10:20] = True
        return [(m, 0.9)]
    monkeypatch.setattr(models, "sam2_image", fake_sam)
    ds.segment(task="flat", region=[20, 30, 60, 70], points=[[40, 50]])
    ds.accept(task="flat", candidate=1, class_name="blob", instance=True)
    sem_edit, inst_edit = ds.get_task("flat").edits()[-2:]
    for e in (sem_edit, inst_edit):
        assert e["provenance"] == {"dataset": "blobs", "toolset": 1, "tool": "accept"}
        assert e["source"] == {"candidate": 1, "made_by": "segment"}

    ds.shape_new(task="flat", points=SQUARE)
    ds.shape_accept(task="flat", shape=1, class_name="blob")
    assert last_edit(ds, "flat")["source"] == {"shape": 1}
    assert last_edit(ds, "flat")["provenance"]["tool"] == "shape_accept"

    lab = np.zeros((120, 160), np.uint8)
    lab[5:10, 5:10] = 3
    np.save(tmp_path / "lab.npy", lab)
    ds.import_labels(task="flat", path=str(tmp_path / "lab.npy"), class_map={"3": "blob"})
    assert last_edit(ds, "flat")["provenance"]["tool"] == "import_labels"

    out = tmp_path / "out" / "flat.npy"
    assert "provenance flat.npy.provenance.json" in ds.export_labels(task="flat", path=str(out))
    side = json.loads((tmp_path / "out" / "flat.npy.provenance.json").read_text())
    assert side["dataset"] == "blobs" and side["toolset"] == 1 and side["tool"] == "export_labels"
    assert side["task"] == "flat" and side["last_edit"] == last_edit(ds, "flat")["edit"]

    ds.export_labels(task="flat", path=str(tmp_path / "out" / "flat.zarr"), fmt="zarr")
    import zarr
    assert zarr.open_array(str(tmp_path / "out" / "flat.zarr"), mode="r").attrs["provenance"]["toolset"] == 1

    ds.shape_save(task="flat", shape=1, path=str(tmp_path / "out" / "shape.json"))
    assert json.loads((tmp_path / "out" / "shape.json").read_text())["provenance"]["dataset"] == "blobs"

    n = last_edit(ds, "flat")["edit"]
    ds.undo(task="flat", edit=n)
    assert last_edit(ds, "flat")["undone_by"] == {"dataset": "blobs", "toolset": 1, "tool": "undo"}


def test_release_record_names_the_toolset_in_version_json(ds, tmp_path):
    from mcp.server.mcpserver.exceptions import ToolError
    rel = tmp_path / "blobs" / "v1"
    rel.mkdir(parents=True)
    (rel / "version.json").write_text(json.dumps({"dataset": "blobs", "version": 1, "changes": "first"}))
    ds.dataset_params(dataset="blobs", params={"threshold": 0.4})  # pending: the record cuts v2 first
    assert "toolset v2" in ds.release_record(dataset="blobs", version=1, path=str(rel), note="first delivery")
    meta = json.loads((rel / "version.json").read_text())
    assert meta == {"dataset": "blobs", "version": 1, "changes": "first", "toolset": {"dataset": "blobs", "version": 2}}
    assert ds.store().datasets.releases("blobs")[0]["toolset"] == 2
    with pytest.raises(ToolError, match="recorded already"):
        ds.release_record(dataset="blobs", version=1, path=str(rel))
    rel2 = tmp_path / "blobs" / "v2"
    rel2.mkdir()
    ds.release_record(dataset="blobs", version=2, path=str(rel2))
    assert json.loads((rel2 / "version.json").read_text())["toolset"] == {"dataset": "blobs", "version": 2}


def test_web_dataset_pages_and_log_filters(ds, tmp_path):
    from autonator.server import web

    def get(route, path_params=None, query_params=None):
        return asyncio.run(route(SimpleNamespace(path_params=path_params or {}, query_params=query_params or {})))

    ds.paint_polygon(task="flat", points=SQUARE, class_name="blob")
    ds.dataset_params(dataset="blobs", params={"threshold": 0.4})
    ds.paint_polygon(task="flat", points=SQUARE, class_name="blob")
    ds.view(task="loose")
    rel = tmp_path / "rel"
    rel.mkdir()
    ds.release_record(dataset="blobs", version=1, path=str(rel))

    assert b"blobs" in get(web.web_datasets).body
    page = get(web.web_dataset, {"name": "blobs"}).body.decode()
    assert "auto: parameter added threshold" in page and "Releases" in page and "/task/flat" in page
    assert "<td>v1</td><td>v2</td>" in page  # release v1 made with toolset v2
    assert "dataset" in get(web.web_index).body.decode()
    assert "v2 paint_polygon" in get(web.web_task, {"name": "flat"}).body.decode()

    log = get(web.web_log, query_params={"dataset": "blobs", "toolset": "1"}).body.decode()
    assert "<b>paint_polygon</b>" in log and "<b>view</b>" not in log
    assert "<b>view</b>" in get(web.web_log, query_params={"tool": "view"}).body.decode()
    assert "<b>paint_polygon</b>" not in get(web.web_log, query_params={"tool": "view"}).body.decode()
    assert "<b>paint_polygon</b>" in get(web.web_log, query_params={"toolset": "v1"}).body.decode()
    assert "<b>view</b>" in get(web.web_log, query_params={"toolset": "x"}).body.decode()  # no filter, no error


def test_tasks_from_before_datasets_still_work(configured, blobs_2d):
    from autonator.server import core
    configured.create_task(name="old", image=str(blobs_2d), axes="yx", pixel_size=[1, 1], classes={"blob": 1})
    spec_path = configured.store().root / "old" / "task.json"
    spec = json.loads(spec_path.read_text())
    del spec["dataset"]  # a task.json written by an earlier version
    spec_path.write_text(json.dumps(spec))
    core.configure(configured.store().root)
    assert configured.get_task("old").spec.dataset is None
    assert configured.paint_polygon(task="old", points=SQUARE, class_name="blob").startswith("edit 1:")
    assert last_edit(configured, "old")["provenance"] == {"dataset": None, "toolset": None, "tool": "paint_polygon"}
    assert configured.list_datasets() == "no datasets"
