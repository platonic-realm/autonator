"""Where preview items come from: tasks of a running (or stopped) server's tasks folder, or image and label files
given by path. Every item ends up as an image with spatial axes first and channels last, and a label array with
the same spatial axes (class values, or object ids for instances and tracks)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from autonator.store import Store, open_array

IMAGE_SUFFIXES = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".npy", ".npz", ".zarr")


@dataclass
class Item:
    name: str
    image: object                   # array-like: spatial axes (y x, z y x or t y x), then channels if any
    labels: object                  # array-like with the image's spatial shape
    channels_last: bool = False
    pixel_size: list[float] = field(default_factory=list)  # per spatial axis; empty: 1 each
    unit: str = "px"
    classes: dict[str, int] | None = None  # None: label values are object (or track) ids


class TaskImage:
    """A task's image as an array-like (slicing goes through Task.image, which puts channels last)."""

    def __init__(self, task):
        self.task = task
        self.shape = tuple(task.shape) + ((task.channels,) if "c" in task.spec.axes else ())

    def __getitem__(self, box):
        box = box if isinstance(box, tuple) else (box,)
        box = box + (slice(None),) * (len(self.task.shape) - len(box))
        return self.task.image(box[:len(self.task.shape)])


def from_tasks(root: Path, names: list[str] | None = None, layer: str = "semantic") -> list[Item]:
    """Items from the tasks in a server's tasks folder (all tasks if names is empty). layer: "semantic" (class
    values, legend from the task's classes) or "instances" (object ids)."""
    store = Store(Path(root))
    items = []
    for name in names or store.names():
        t = store.get(name)
        items.append(Item(name=name, image=TaskImage(t), labels=t.semantic if layer == "semantic" else t.instances,
                          channels_last="c" in t.spec.axes, pixel_size=[float(p) for p in t.spec.pixel_size],
                          unit=t.spec.unit, classes=dict(t.spec.classes) if layer == "semantic" else None))
    return items


def to_spatial_first(a, axes: str):
    """Reorder an array with the given axis letters so channels ("c") come last; other axes keep their order."""
    if len(axes) != len(a.shape):
        raise ValueError(f"axes {axes!r} do not match array shape {a.shape}")
    if "c" not in axes or axes.endswith("c"):
        return a
    order = [i for i, x in enumerate(axes) if x != "c"] + [axes.index("c")]
    return np.transpose(np.asarray(a), order)


def find_label_file(image: Path, labels_dir: Path, suffix: str) -> Path | None:
    """The label file for an image: same stem plus `suffix`, any accepted format, in labels_dir."""
    for p in sorted(labels_dir.glob(f"{image.stem}{suffix}.*")):
        if p.suffix.lower() in IMAGE_SUFFIXES:
            return p
    return None


def from_files(images: list[Path], labels_dir: Path, axes: str, label_suffix: str = "",
               pixel_size: list[float] | None = None, unit: str = "px", classes: dict[str, int] | None = None,
               key: str | None = None) -> list[Item]:
    """Items from image files and their label files (matched by name, see find_label_file). axes: the image's
    axis letters, e.g. "yx", "yxc", "cyx", "zyx", "zcyx", "tyx", "tyxc"; labels have the same axes without c.
    Images without a label file are skipped."""
    items = []
    for path in sorted(images):
        lab_path = find_label_file(path, labels_dir, label_suffix)
        if lab_path is None:
            continue
        image = to_spatial_first(open_array(str(path), key), axes)
        labels = open_array(str(lab_path), key)
        spatial = tuple(image.shape[:-1] if "c" in axes else image.shape)
        if tuple(labels.shape) != spatial:
            raise ValueError(f"{lab_path.name}: labels {labels.shape} do not match the image's {spatial}")
        items.append(Item(name=path.stem, image=image, labels=labels, channels_last="c" in axes,
                          pixel_size=list(pixel_size or []), unit=unit, classes=classes))
    return items


def expand(paths: list[str]) -> list[Path]:
    """Files given directly, or every image file in a given folder."""
    out = []
    for p in map(Path, paths):
        if p.is_dir() and p.suffix.lower() != ".zarr":
            out += [q for q in sorted(p.iterdir()) if q.suffix.lower() in IMAGE_SUFFIXES]
        else:
            out.append(p)
    return out
