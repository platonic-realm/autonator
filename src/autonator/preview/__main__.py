"""Command line for the preview renderer; see `python -m autonator.preview --help`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from autonator.preview import FAMILIES, build_preview
from autonator.preview.sources import expand, from_files, from_tasks
from autonator.preview.timelapse import read_track_table


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m autonator.preview",
                                 description="Draw a random sample of annotated items into a preview folder.")
    ap.add_argument("--family", required=True, choices=sorted(FAMILIES))
    ap.add_argument("--out", required=True, type=Path, help="the preview folder to write")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-n", type=int, default=12, help="how many items to draw")
    src = ap.add_argument_group("from tasks of the server")
    src.add_argument("--tasks-root", type=Path, help="the server's tasks folder (its --root)")
    src.add_argument("--task", action="append", default=[], help="task name (repeatable; default all tasks)")
    src.add_argument("--layer", default="semantic", choices=["semantic", "instances"])
    files = ap.add_argument_group("from files")
    files.add_argument("--images", nargs="+", help="image files, or folders of them")
    files.add_argument("--labels", type=Path, help="folder holding one label file per image (same name)")
    files.add_argument("--label-suffix", default="", help="label file name = image name + this suffix")
    files.add_argument("--axes", help='image axis letters, e.g. "yx", "yxc", "zyx", "zcyx", "tyx"')
    files.add_argument("--key", help="array inside a zarr group or npz")
    files.add_argument("--pixel-size", type=float, nargs="+", help="per spatial axis (for 3D aspect)")
    files.add_argument("--unit", default="px")
    files.add_argument("--classes", type=json.loads, help='{"class name": label value, ...} for the legend')
    files.add_argument("--tracks", type=Path,
                       help="time-lapse: folder with <image name>.txt track tables (id first last parent)")
    return ap


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    if a.tasks_root:
        items = from_tasks(a.tasks_root, a.task, a.layer)
        source = f"tasks in {a.tasks_root} ({a.layer} layer)"
    elif a.images and a.labels and a.axes:
        items = from_files(expand(a.images), a.labels, a.axes, a.label_suffix, a.pixel_size, a.unit, a.classes,
                           a.key)
        source = f"images {', '.join(a.images)}; labels {a.labels}"
    else:
        raise SystemExit("give --tasks-root, or --images, --labels and --axes")
    tracks = {}
    if a.tracks:
        for it in items:
            table = a.tracks / f"{it.name}.txt"
            if table.exists():
                tracks[it.name] = read_track_table(table)
    record = build_preview(items, a.family, a.out, a.seed, a.n, source, tracks)
    print(f"{record['sampled']} of {record['of']} items -> {a.out / 'index.html'} (seed {a.seed})")


if __name__ == "__main__":
    main()
