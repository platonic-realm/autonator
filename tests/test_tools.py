"""The tool layer, called as plain functions, without GPU or model weights (model calls are replaced)."""
import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from autonator import models


def text(out):
    return "\n".join(x for x in (out if isinstance(out, list) else [out]) if isinstance(x, str))


def images(out):
    return [x for x in out if not isinstance(x, str)]


@pytest.fixture
def two_d(configured, blobs_2d):
    configured.create_task(name="flat", image=str(blobs_2d), axes="yx", pixel_size=[0.5, 0.5], unit="um",
                           classes={"blob": 1, "ring": 2})
    return configured


@pytest.fixture
def three_d(configured, ball_3d):
    configured.create_task(name="vol", image=str(ball_3d), axes="zyx", pixel_size=[2.0, 1.0, 1.0],
                           classes={"ball": 1}, critic_views=["xy", "xz"])
    return configured


def test_tasks_info_and_classes(two_d):
    assert "flat: shape {'y': 120, 'x': 160}" in two_d.list_tasks()
    info = json.loads(two_d.task_info(task="flat"))
    assert info["shape"] == [120, 160] and info["classes"] == {"blob": 1, "ring": 2} and info["edits"] == 0
    assert "{'blob': 1}" in two_d.set_classes(task="flat", classes={"blob": 1}, notes="only blobs")
    assert json.loads(two_d.task_info(task="flat"))["notes"] == "only blobs"


def test_errors_reach_the_client_with_their_text(configured):
    from mcp.server.mcpserver.exceptions import ToolError
    with pytest.raises(ToolError, match="no task nothing"):
        configured.task_info(task="nothing")


def test_view_is_logged_with_its_image(two_d):
    out = two_d.view(task="flat", region=[10, 10, 100, 150], grid=20)
    assert len(images(out)) == 1 and images(out)[0].data[:2] == b"\xff\xd8"
    log = two_d.store().root / "_log"
    rec = json.loads((log / "calls.jsonl").read_text().splitlines()[-1])
    assert rec["tool"] == "view" and rec["images"] and (log / "img" / rec["images"][0]).exists()


def test_polygon_measure_and_undo(two_d):
    msg = two_d.paint_polygon(task="flat", points=[[25, 35], [25, 65], [55, 65], [55, 35]], class_name="blob")
    assert msg.startswith("edit 1:")
    assert "blob:" in two_d.measure(task="flat")
    assert "undone" in two_d.undo(task="flat", edit=1)
    assert "blob:" not in two_d.measure(task="flat")


def test_segment_accept_as_instance_and_discard(two_d, monkeypatch):
    def fake_sam(img, points, labels, box, multimask=True):
        m = np.zeros(img.shape[:2], bool)
        r, c = int(points[0][1]), int(points[0][0])  # SAM gets [x, y] in crop pixels
        m[r - 5:r + 5, c - 5:c + 5] = True
        return [(m, 0.9)]
    monkeypatch.setattr(models, "sam2_image", fake_sam)
    out = two_d.segment(task="flat", region=[20, 30, 60, 70], points=[[40, 50]])
    assert "candidate 1: predicted IoU 0.90, 100 px" in text(out) and len(images(out)) == 1
    assert "instance 1" in two_d.accept(task="flat", candidate=1, class_name="blob", instance=True)
    t = two_d.get_task("flat")
    sem = np.asarray(t.semantic[:])
    assert sem[40, 50] == 1 and sem.sum() == 100 and t.objects() == {1: "blob"}
    assert "discarded" in two_d.discard(candidates=[1])
    with pytest.raises(Exception):
        two_d.accept(task="flat", candidate=1, class_name="blob")


def test_cellpose_candidate_becomes_one_object_per_instance(two_d, monkeypatch):
    def fake_cellpose(img, diameter=None):
        lab = np.zeros(img.shape[:2], np.int32)
        lab[25:55, 35:65] = 4
        lab[60:100, 90:130] = 9
        lab[0:2, 0:2] = 5  # below min_size
        return lab
    monkeypatch.setattr(models, "cellpose_instances", fake_cellpose)
    out = two_d.cellpose(task="flat")
    assert "2 objects" in text(out)
    msg = two_d.accept(task="flat", candidate=1, class_name="blob", instance=True)
    assert "instances 1..2" in msg
    t = two_d.get_task("flat")
    assert t.objects() == {1: "blob", 2: "blob"}
    assert set(np.unique(np.asarray(t.instances[:]))) == {0, 1, 2}


def test_ridges_combine_and_morph_without_models(configured, tmp_path):
    im = np.full((64, 64), 0.8, np.float32)
    im[30:33, 5:60] = 0.1  # a dark line
    np.save(tmp_path / "line.npy", im)
    configured.create_task(name="line", image=str(tmp_path / "line.npy"), axes="yx", pixel_size=[1, 1],
                           classes={"membrane": 1})
    out = configured.ridges(task="line", region=[0, 0, 64, 64], sigma=1.5, threshold=0.3)
    assert "candidate 1" in text(out)
    assert "candidate 2" in configured.morph(task="line", candidate=1, op="dilate", radius=2)
    assert "candidate 3" in configured.combine(task="line", a=2, b=1, op="minus")
    configured.accept(task="line", candidate=1, class_name="membrane")
    sem = np.asarray(configured.get_task("line").semantic[:])
    assert sem[28:35, 10:55].any() and not sem[:20].any()


def test_volume_views_erase_and_export_import_roundtrip(three_d, tmp_path, monkeypatch):
    def fake_propagate(frames, prompts, reverse_too=True):
        m = np.zeros(frames.shape, bool)
        m[:, 10:20, 10:20] = True
        return m
    monkeypatch.setattr(models, "sam2_propagate", fake_propagate)
    out = three_d.propagate(task="vol", axis="z", start=5, stop=15, region=[10, 10, 40, 40],
                            prompts=[{"index": 10, "points": [[24, 24]]}])
    assert "10 planes; 0 planes empty" in text(out)
    three_d.accept(task="vol", candidate=1, class_name="ball")
    assert len(images(three_d.orthoviews(task="vol", center=[12, 24, 24], size=32))) == 3
    assert len(images(three_d.stack_strip(task="vol", axis="z", indices=[5, 10, 14], region=[0, 0, 48, 48]))) == 1
    assert "erased 200 voxels" in three_d.erase(task="vol", region=[20, 20, 48, 48], axis="z", index=5, stop=7)
    three_d.export_labels(task="vol", path=str(tmp_path / "out" / "labels.npy"))
    exported = np.load(tmp_path / "out" / "labels.npy")
    assert exported.sum() == 10 * 100 - 200
    three_d.create_task(name="copy", image=three_d.get_task("vol").spec.image, axes="zyx", pixel_size=[2, 1, 1],
                        classes={"ball": 1})
    three_d.import_labels(task="copy", path=str(tmp_path / "out" / "labels.npy"), class_map={"1": "ball"})
    assert np.array_equal(np.asarray(three_d.get_task("copy").semantic[:]), exported)


def test_instance_import_and_export_objects(three_d, tmp_path):
    lab = np.zeros((24, 48, 48), np.uint32)
    lab[5:10, 5:15, 5:15], lab[12:20, 30:40, 30:40] = 3, 4
    np.save(tmp_path / "inst.npy", lab)
    msg = three_d.import_labels(task="vol", path=str(tmp_path / "inst.npy"), layer="instances", instance_class="ball")
    assert msg.startswith("2 objects")
    t = three_d.get_task("vol")
    assert t.bboxes()[3] == [[5, 5, 5], [10, 15, 15]]
    three_d.import_labels(task="vol", path=str(tmp_path / "inst.npy"), class_map={"3": "ball", "4": "ball"})
    three_d.export_objects(task="vol", folder=str(tmp_path / "objects"), class_map={"ball": 1}, margin=2)
    z = np.load(tmp_path / "objects" / "object3.npz")
    assert z["labels"].sum() == 5 * 10 * 10 and list(z["start"]) == [3, 3, 3]


def test_critic_round(three_d):
    assert three_d.critic_rubric(task="vol") == "no rubric yet"
    three_d.critic_rubric(task="vol", rubric="ball: bright sphere; outline on the edge")
    three_d.paint_polygon(task="vol", points=[[15, 15], [15, 33], [33, 33], [33, 15]], class_name="ball",
                          axis="z", index=12)
    out = three_d.critic_sample(task="vol", n=3, size=32, seed=1)
    assert text(out).startswith("critic round 1: 3 items, views ['xy', 'xz']") and len(images(out)) == 6
    for item in (1, 2, 3):
        three_d.critic_score(task="vol", round=1, item=item, outline=9, classes=10, completeness=9 if item < 3 else 5,
                             reasons="item 3: misses the lower half", critic="a")
    summary = three_d.critic_summary(task="vol")
    assert "round 1: 3 scores from 1 critics on 3 items" in summary and "below the bar" in summary


def test_recipe_saved_listed_run_and_removed(two_d):
    from autonator.server import recipes
    steps = [{"tool": "paint_polygon", "args": {"task": "{task}", "class_name": "blob",
                                                "points": [[10, 10], [10, 20], [20, 20], [20, 10]]}},
             {"tool": "measure", "args": {"task": "{task}"}}]
    msg = asyncio.run(recipes.save_recipe(name="square", description="paint a square and measure", steps=steps,
                                          params={"task": {"description": "task name", "required": True}},
                                          family="test"))
    assert "recipe_square" in msg
    assert "square [test]" in two_d.list_recipes()
    out = two_d.run_recipe(name="square", args={"task": "flat"})
    assert "step 1 paint_polygon: edit 1" in out and "step 2 measure" in out
    with pytest.raises(Exception, match="missing parameters"):
        two_d.run_recipe(name="square", args={})
    with pytest.raises(ValueError, match="not allowed"):
        asyncio.run(recipes.save_recipe(name="bad", description="", steps=[{"tool": "save_recipe"}]))
    asyncio.run(recipes.remove_recipe(name="square"))
    assert two_d.list_recipes() == "no recipes"


def test_web_pages_render(two_d):
    from autonator.server import web
    two_d.view(task="flat")

    def get(route, path_params=None, query_params=None):
        return asyncio.run(route(SimpleNamespace(path_params=path_params or {}, query_params=query_params or {})))

    assert b"flat" in get(web.web_index).body
    assert b"Critic rounds" in get(web.web_task, {"name": "flat"}).body
    assert get(web.web_render, query_params={"task": "flat"}).body[:2] == b"\xff\xd8"
    assert b"view" in get(web.web_log).body
