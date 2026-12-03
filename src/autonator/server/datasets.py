"""Datasets and toolsets: group the tasks of one dataset, version the tools that annotate it (immutable toolsets
v1, v2, ... with hashes of recipes, code tools and models, and key parameters), and record each delivered release
with the toolset that made it. Every edit and export of a task in a dataset is stamped with {dataset, toolset,
tool}; when the tools changed since the newest toolset, the next edit or export first cuts a new version with the
note "auto: <what changed>", so nothing is ever stamped with an out-of-date toolset."""
from __future__ import annotations

import json
from pathlib import Path

from autonator.datasets import diff, summary
from autonator.server.core import get_task, store, tool


def _datasets():
    return store().datasets


@tool
def dataset_create(name: str, description: str = "", tasks: list[str] | None = None) -> str:
    """Create a dataset: a named group of tasks annotated with the same tools, best named as its output folder
    (e.g. "histo-miner"). description: one line on what it is. tasks: existing tasks to attach now (a task
    belongs to at most one dataset; new tasks join with create_task(dataset=...)). Cuts toolset v1 from the
    current recipes, code tools, the tasks' models and parameters. Returns the dataset and its toolset."""
    for task in tasks or []:
        other = get_task(task).spec.dataset
        if other is not None:
            raise ValueError(f"task {task} belongs to dataset {other}; use dataset_attach(move=True) after creating")
    _datasets().create(name, description)
    for task in tasks or []:
        store().set_dataset(task, name)
    rec, _ = _datasets().cut(name, "created")
    return f"dataset {name}: {len(tasks or [])} tasks, toolset v{rec['version']}"


@tool
def list_datasets() -> str:
    """Datasets with their tasks, newest toolset, releases, and changes not yet in a toolset (the next edit or
    export cuts a version for them)."""
    out = []
    for name in _datasets().names():
        info = _datasets().info(name)
        pending = _datasets().pending(name)
        releases = [f"v{r['version']} (toolset v{r['toolset']})" for r in _datasets().releases(name)]
        out.append(f"{name}: {info['description']}\n  tasks {info['tasks']}\n  toolset v{_datasets().latest(name)}"
                   f"{'; not yet cut: ' + summary(pending) if pending else ''}\n  releases {releases or 'none'}")
    return "\n".join(out) or "no datasets"


@tool
def dataset_attach(dataset: str, tasks: list[str], move: bool = False) -> str:
    """Put existing tasks into a dataset. A task belongs to at most one dataset: move=True takes it out of the
    one it is in; without it, such a task is an error. Its models join the dataset's toolset (the next edit
    cuts a new version). Earlier edits keep the stamp they were made with."""
    moved = []
    for task in tasks:
        old = store().set_dataset(task, dataset, move=move)
        if old not in (None, dataset):
            moved.append(f"{task} (from {old})")
    return f"dataset {dataset}: attached {tasks}" + (f"; moved {moved}" if moved else "")


@tool
def dataset_params(dataset: str, params: dict, replace: bool = False) -> str:
    """Record the key parameters of the dataset's method, free-form (e.g. {"threshold": 0.45, "snap_reach": 12,
    "model": "gbm_unet"}). Merged into those recorded before; replace=True replaces them all. They are part of
    the toolset: the next edit or export cuts a new version. Returns the parameters now recorded."""
    return json.dumps(_datasets().set_params(dataset, params, replace), indent=1)


@tool
def toolset_cut(dataset: str, note: str) -> str:
    """Cut a new toolset version now, from the current state: server version and commit, instruction-file
    version, recipes and code tools available to the dataset (sha256 of each definition), models of its tasks
    (sha256 of the weights) and parameters. note: why (e.g. "method frozen for the blind check"). If nothing
    changed since the newest version, no version is made and that one is returned. Toolsets never change once
    cut."""
    rec, made = _datasets().cut(dataset, note)
    if not made:
        return f"nothing changed since toolset v{rec['version']} of {dataset}; no new version"
    return f"toolset v{rec['version']} of {dataset} cut ({len(rec['recipes'])} recipes, {len(rec['code_tools'])} " \
           f"code tools, {len(rec['models'])} models, {len(rec['params'])} parameters)"


@tool
def toolset_show(dataset: str, version: int | None = None) -> str:
    """One toolset as JSON (default the newest): version, parent, date, note, server, instructions, recipes,
    code_tools, models (name -> sha256) and params."""
    return json.dumps(_datasets().toolset(dataset, version), indent=1)


@tool
def toolset_diff(dataset: str, a: int | None = None, b: int | None = None) -> str:
    """What changed from toolset version a to version b (default: b the newest, a the one before it): server
    and instruction versions (old, new); recipes, code tools, models and parameters added, removed or changed.
    Returns a summary line and the changes as JSON."""
    ds = _datasets()
    b = b if b is not None else ds.latest(dataset)
    a = a if a is not None else (b or 1) - 1
    old = ds.toolset(dataset, a) if a >= 1 else {}
    changes = diff(old, ds.toolset(dataset, b))
    return f"toolset v{a} -> v{b} of {dataset}: {summary(changes)}\n" + json.dumps(changes, indent=1)


@tool
def release_record(dataset: str, version: int, path: str, note: str = "") -> str:
    """Register a delivered release (docs/standards/versioning.md): version N of the release, path of its
    folder (<dataset name>/v<N>/, made first), note (what it is). Records the toolset in force (cutting one
    first if the tools changed) and writes it into the release's version.json as "toolset": {"dataset",
    "version"} (version.json is created if missing; its other fields are kept). A release is recorded once."""
    rec = _datasets().record_release(dataset, version, Path(path), note)
    return f"release v{version} of {dataset} recorded with toolset v{rec['toolset']}; version.json updated"
