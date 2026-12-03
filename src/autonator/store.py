"""Tasks: an image (read-only, any accepted format) plus the annotation layers the agent builds on it.

A task lives in <root>/<name>/:
  task.json        image source, axes, pixel size, classes, settings
  labels.zarr/     "semantic" (class value per voxel) and "instances" (object id per voxel) layers
  objects.json     {instance id: class name}
  edits/           one npz per edit with the previous content of the touched box (for undo)
  critics/         rubric, samples, scores
Every edit record carries its provenance {dataset, toolset, tool} (see datasets.py).
The server knows no biology: classes are names with integer values, chosen by the agent.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import zarr

from autonator.datasets import Datasets, now, unstamped

SPATIAL = "zyx"


@dataclass
class TaskSpec:
    name: str
    image: str                      # path of the image (zarr array or group, tif, png/jpg, npy/npz)
    axes: str                       # axes of the stored array, e.g. "zyx", "yx", "yxc", "czyx"
    pixel_size: list[float]         # per spatial axis, in the order they appear in `axes`
    unit: str = "nm"
    key: str | None = None          # array inside a zarr group or npz
    classes: dict[str, int] = field(default_factory=dict)
    critic_views: list[str] = field(default_factory=lambda: ["xy"])
    notes: str = ""
    dataset: str | None = None      # the dataset the task belongs to (None for tasks made before datasets)


def open_array(path: str, key: str | None):
    """Lazy array for the accepted input formats."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".zarr" or (p / "zarr.json").exists() or (p / ".zarray").exists() or (p / ".zgroup").exists():
        z = zarr.open(str(p), mode="r")
        return z[key] if key else z
    if suf in (".tif", ".tiff"):
        import tifffile
        return zarr.open(tifffile.imread(str(p), aszarr=True), mode="r")
    if suf in (".png", ".jpg", ".jpeg"):
        from PIL import Image
        return np.asarray(Image.open(p))
    if suf == ".npy":
        return np.load(p, mmap_mode="r")
    if suf == ".npz":
        return np.load(p)[key]
    raise ValueError(f"unsupported format {suf}: accepted are zarr, tif/tiff, png/jpg, npy/npz")


class Task:
    def __init__(self, root: Path):
        self.root = root
        self.spec = TaskSpec(**json.loads((root / "task.json").read_text()))
        self.lock = threading.RLock()
        self.datasets: Datasets | None = None  # set by the Store, so edits can be stamped with the dataset's toolset
        self._img = open_array(self.spec.image, self.spec.key)
        if len(self._img.shape) != len(self.spec.axes):
            raise ValueError(f"axes {self.spec.axes} do not match array shape {self._img.shape}")
        self.spatial = [a for a in self.spec.axes if a in SPATIAL]
        self.shape = tuple(self._img.shape[self.spec.axes.index(a)] for a in self.spatial)
        self.channels = self._img.shape[self.spec.axes.index("c")] if "c" in self.spec.axes else 1
        lz = zarr.open_group(str(root / "labels.zarr"), mode="a")
        chunks = tuple(min(128, n) for n in self.shape) if len(self.shape) == 3 else tuple(min(1024, n) for n in self.shape)
        self.semantic = lz.require_array("semantic", shape=self.shape, dtype="uint16", chunks=chunks, fill_value=0)
        self.instances = lz.require_array("instances", shape=self.shape, dtype="uint32", chunks=chunks, fill_value=0)

    # ---------------------------------------------------------------- image access
    def image(self, box: tuple[slice, ...]) -> np.ndarray:
        """Spatial box (in `self.spatial` order) -> array with spatial axes in that order, channels last."""
        idx = []
        for a in self.spec.axes:
            idx.append(box[self.spatial.index(a)] if a in self.spatial else slice(None))
        a = np.asarray(self._img[tuple(idx)])
        order = [self.spec.axes.index(x) for x in self.spatial]
        if "c" in self.spec.axes:
            order.append(self.spec.axes.index("c"))
        kept = [i for i, s in enumerate(idx) if not isinstance(s, int)]
        return np.transpose(a, [kept.index(o) for o in order if o in kept])

    def plane(self, axis: str | None, index: int | None) -> tuple[list[str], tuple]:
        """Which spatial axes a view shows, and the box selecting it."""
        if len(self.spatial) == 2:
            return self.spatial, (slice(None), slice(None))
        if axis not in self.spatial:
            raise ValueError(f"axis must be one of {self.spatial} for a 3D task")
        if not 0 <= index < self.shape[self.spatial.index(axis)]:
            raise ValueError(f"index {index} outside 0..{self.shape[self.spatial.index(axis)] - 1} along {axis}")
        box = tuple(index if a == axis else slice(None) for a in self.spatial)
        return [a for a in self.spatial if a != axis], box

    def pixel_size(self, a: str) -> float:
        return float(self.spec.pixel_size[self.spatial.index(a)])

    # ---------------------------------------------------------------- classes and edits
    def class_value(self, name: str) -> int:
        if name not in self.spec.classes:
            raise ValueError(f"unknown class {name!r}; classes: {self.spec.classes}")
        return int(self.spec.classes[name])

    def objects(self) -> dict[int, str]:
        p = self.root / "objects.json"
        return {int(k): v for k, v in json.loads(p.read_text()).items()} if p.exists() else {}

    def write_objects(self, objs: dict[int, str]):
        (self.root / "objects.json").write_text(json.dumps(objs))

    def bboxes(self) -> dict[int, list]:
        p = self.root / "bboxes.json"
        return {int(k): v for k, v in json.loads(p.read_text()).items()} if p.exists() else {}

    def write_bboxes(self, bb: dict[int, list]):
        (self.root / "bboxes.json").write_text(json.dumps(bb))

    def save_spec(self):
        (self.root / "task.json").write_text(json.dumps(asdict(self.spec), indent=1))

    def provenance(self) -> dict:
        """{dataset, toolset, tool} for an edit or export of this task; cuts a new toolset first when the
        dataset's tools changed since the newest one."""
        if self.datasets is None or self.spec.dataset is None:
            return unstamped()
        return self.datasets.stamp(self.spec.dataset)

    def export_provenance(self, layer: str) -> dict:
        """What an export says about where its labels came from: the stamp, the task, the layer and the newest
        edit in force, so the exported state can be found again in the edit history."""
        live = [e["edit"] for e in self.edits() if not e.get("undone")]
        return {**self.provenance(), "task": self.spec.name, "layer": layer, "last_edit": max(live, default=None),
                "exported": now()}

    def apply(self, layer: str, box: tuple[slice, ...], mask: np.ndarray, value: int, mode: str, note: str,
              only_where: int | None = None, values: np.ndarray | None = None, source: dict | None = None) -> dict:
        """Write `value` (or per-voxel `values`) where mask is true inside box. mode: "paint" (overwrite), "fill"
        (only empty voxels), "erase" (set to 0). source: where the mask came from (candidate, shape, file), kept in
        the record. Saves the previous content for undo; returns the edit record, stamped with its provenance."""
        arr = self.semantic if layer == "semantic" else self.instances
        provenance = self.provenance()  # before the lock: it may cut a toolset (hashing models)
        with self.lock:
            old = np.asarray(arr[box])
            new = old.copy()
            m = mask.astype(bool)
            if only_where is not None:
                m &= old == only_where
            src = values if values is not None else value
            if mode == "paint":
                new[m] = src[m] if values is not None else value
            elif mode == "fill":
                mm = m & (old == 0)
                new[mm] = src[mm] if values is not None else value
            elif mode == "erase":
                new[m & ((old == value) if value else True)] = 0
            else:
                raise ValueError("mode must be paint, fill or erase")
            changed = int((new != old).sum())
            ed = self.root / "edits"
            ed.mkdir(exist_ok=True)
            n = max((int(q.stem) for q in ed.glob("*.json")), default=0) + 1  # robust to gaps
            starts = [s.start or 0 if isinstance(s, slice) else s for s in box]
            np.savez_compressed(ed / f"{n:06d}.npz", old=old, starts=np.array(starts),
                                ints=np.array([isinstance(s, int) for s in box]))
            rec = {"edit": n, "layer": layer, "mode": mode, "value": value, "changed_voxels": changed,
                   "box": [[_i(s.start), _i(s.stop)] if isinstance(s, slice) else int(s) for s in box], "note": note,
                   "time": time.time(), "provenance": provenance}
            if source:
                rec["source"] = source
            (ed / f"{n:06d}.json").write_text(json.dumps(rec))
            arr[box] = new
        return rec

    def undo(self, n: int) -> dict:
        # an undo changes labels too, so it is stamped like an edit (the record keeps its own stamp as well)
        provenance = self.provenance()
        with self.lock:
            ed = self.root / "edits"
            rec = json.loads((ed / f"{n:06d}.json").read_text())
            if rec.get("undone"):
                raise ValueError(f"edit {n} is already undone")
            later = [json.loads(p.read_text()) for p in sorted(ed.glob("*.json"))
                     if int(p.stem) > n and not json.loads(p.read_text()).get("undone")]
            if any(r["layer"] == rec["layer"] and _overlap(r["box"], rec["box"]) for r in later):
                raise ValueError(f"later edits overlap edit {n}; undo those first (newest first)")
            z = np.load(ed / f"{n:06d}.npz")
            box = tuple(b if isinstance(b, int) else slice(b[0], b[1]) for b in rec["box"])
            arr = self.semantic if rec["layer"] == "semantic" else self.instances
            arr[box] = z["old"]
            rec["undone"] = True
            rec["undone_by"] = provenance
            (ed / f"{n:06d}.json").write_text(json.dumps(rec))
        return rec

    def edits(self) -> list[dict]:
        ed = self.root / "edits"
        return [json.loads(p.read_text()) for p in sorted(ed.glob("*.json"))] if ed.exists() else []


def _i(v):
    return None if v is None else int(v)


def _overlap(a, b) -> bool:
    for x, y in zip(a, b):
        xs = (x, x + 1) if isinstance(x, int) else (x[0], x[1])
        ys = (y, y + 1) if isinstance(y, int) else (y[0], y[1])
        if xs[1] <= ys[0] or ys[1] <= xs[0]:
            return False
    return True


class Store:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self._tasks: dict[str, Task] = {}
        self.datasets = Datasets(root)

    def create(self, spec: TaskSpec) -> Task:
        d = self.root / spec.name
        if (d / "task.json").exists():
            raise ValueError(f"task {spec.name} exists")
        if spec.dataset is not None:
            self.datasets.info(spec.dataset)  # fail before anything is written
        d.mkdir(parents=True)
        (d / "task.json").write_text(json.dumps(asdict(spec), indent=1))
        try:
            t = self.get(spec.name)
        except Exception:
            (d / "task.json").unlink()
            raise
        if spec.dataset is not None:
            self.datasets.add_task(spec.dataset, spec.name)
        return t

    def set_dataset(self, name: str, dataset: str | None, move: bool = False) -> str | None:
        """Put task `name` into `dataset` (None: into none). A task belongs to at most one dataset: moving it
        out of another needs move=True. Returns the dataset it was in."""
        t = self.get(name)
        old = t.spec.dataset
        if old == dataset:
            return old
        if dataset is not None:
            self.datasets.info(dataset)
        if old is not None and dataset is not None and not move:
            raise ValueError(f"task {name} belongs to dataset {old}; pass move=True to move it to {dataset}")
        if old is not None:
            self.datasets.remove_task(old, name)
        if dataset is not None:
            self.datasets.add_task(dataset, name)
        t.spec.dataset = dataset
        t.save_spec()
        return old

    def get(self, name: str) -> Task:
        if name not in self._tasks:
            if not (self.root / name / "task.json").exists():
                raise ValueError(f"no task {name}; tasks: {self.names()}")
            t = Task(self.root / name)
            t.datasets = self.datasets
            self._tasks[name] = t
        return self._tasks[name]

    def names(self) -> list[str]:
        return sorted(p.parent.name for p in self.root.glob("*/task.json"))
