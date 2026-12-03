"""What every tool module shares: the MCP server object, the task store, the tool decorator (which logs every call
for the web view and passes errors back to the client), candidates, background jobs and plane rendering.

Coordinates: voxel indices in the task's spatial axis order (e.g. z, y, x). A view of a 3D task is a plane
across one axis at one index; the plane's rows and columns are the two remaining axes in order. Regions are
[row0, col0, row1, col1] in absolute voxel coordinates of that plane; points are [row, col].
"""
from __future__ import annotations

import contextvars
import functools
import itertools
import json
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from autonator import render
from autonator.datasets import current_tool, tool_call
from autonator.store import Store, Task

INSTRUCTIONS = """Annotation tools for bio-images (2D images and 3D volumes). Create a task for an image, define
classes, look at planes with `view`, make candidate masks with `segment` (SAM 2 prompts), `propagate`
(SAM 2 through a stack), `find` (SAM 3 text prompts), `cellpose` (cell and nucleus instances) or `ridges` (thin
lines such as membranes), look at each candidate, then `accept` it into a label layer or `discard` it. To draw by
hand, use editable shapes:
`shape_new` (rough points), `shape_view` (numbered points), `shape_edit` / `shape_replace` / `shape_push` /
`shape_offset` / `shape_smooth` / `shape_band`, `shape_snap` or `shape_snap_sections` (pull onto edges, ridges or
texture borders; name sections by corner numbers, which do not shift), `shape_copy` to another task, then
`shape_accept`.
`undo` reverts edits. `critic_sample` and
`critic_score` support independent quality rounds. `train_head` fine-tunes a per-pixel head on SAM 2
features from labels in the task; `predict_head` applies it. Coordinates are absolute voxel indices; regions are
[row0, col0, row1, col1] and points [row, col] in the plane shown by `view`. Group the tasks of one dataset
with `dataset_create` (or `create_task(dataset=...)`): every edit and export is then stamped with the dataset's
toolset version (`toolset_cut`, `toolset_diff`), and `release_record` names the toolset that made a release."""

mcp = MCPServer("autonator", instructions=INSTRUCTIONS)


@dataclass
class ServerState:
    store: Store | None = None
    log_dir: Path | None = None


STATE = ServerState()
TOOLS: dict[str, object] = {}  # tool name -> logged function, for recipe steps
CANDIDATES: dict[int, dict] = {}
JOBS: dict[int, dict] = {}
_candidate_ids = itertools.count(1)
_job_ids = itertools.count(1)
_log_ids = itertools.count(1)


def configure(root: Path) -> None:
    """Point the server at a tasks folder; the activity log goes to <root>/_log."""
    global _candidate_ids
    STATE.store = Store(Path(root))
    CANDIDATES.clear()  # candidates belong to the tasks of the previous root
    _candidate_ids = itertools.count(1)
    STATE.log_dir = Path(root) / "_log"
    (STATE.log_dir / "img").mkdir(parents=True, exist_ok=True)


def store() -> Store:
    if STATE.store is None:
        raise RuntimeError("the server is not configured: call configure(root) first")
    return STATE.store


def get_task(name: str) -> Task:
    return store().get(name)


def next_job_id() -> int:
    return next(_job_ids)


def start_job(run) -> None:
    """Run `run` in a background thread that knows the tool that started it, so its edits are stamped with it."""
    threading.Thread(target=contextvars.copy_context().run, args=(run,), daemon=True).start()


# ---------------------------------------------------------------- logging (feeds the web view)
def logged(fn):
    @functools.wraps(fn)
    def wrap(*a, **kw):
        t0 = time.time()
        rec = {"id": next(_log_ids), "time": t0, "tool": fn.__name__, "args": _short(kw)}
        with tool_call(fn.__name__) as call:
            try:
                out = fn(*a, **kw)
                items = out if isinstance(out, list) else [out]
                rec["text"] = "\n".join(str(x) for x in items if isinstance(x, str))[:4000]
                imgs = []
                for k, x in enumerate(x for x in items if isinstance(x, Image)):
                    p = STATE.log_dir / "img" / f"{rec['id']:06d}_{k}.jpg"
                    p.write_bytes(x.data)
                    imgs.append(p.name)
                rec["images"] = imgs
                return out
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
                rec["trace"] = traceback.format_exc()[-2000:]
                # the SDK hides the text of anything but ToolError; the agent needs it to correct its call
                raise ToolError(rec["error"]) from e
            finally:
                rec["seconds"] = round(time.time() - t0, 2)
                rec.update(_call_provenance(call, kw))
                if STATE.log_dir is not None:
                    with open(STATE.log_dir / "calls.jsonl", "a") as f:
                        f.write(json.dumps(rec) + "\n")
    return wrap


def _call_provenance(call: dict, kw: dict) -> dict:
    """Dataset and toolset of a logged call, for filtering the activity log: the stamp of what it wrote, else
    the dataset named by its arguments and that dataset's newest toolset."""
    if call["dataset"] is not None:
        return {"dataset": call["dataset"], "toolset": call["toolset"]}
    if STATE.store is None:
        return {"dataset": None, "toolset": None}
    dataset = kw.get("dataset") if isinstance(kw.get("dataset"), str) else None
    try:
        if dataset is None and isinstance(kw.get("task"), str):
            dataset = STATE.store.get(kw["task"]).spec.dataset
        return {"dataset": dataset, "toolset": STATE.store.datasets.latest(dataset) if dataset else None}
    except Exception:  # an unknown task or dataset: the call itself reports that error
        return {"dataset": dataset, "toolset": None}


def _short(kw):
    s = {}
    for k, v in kw.items():
        t = json.dumps(v, default=str)
        s[k] = v if len(t) < 600 else t[:600] + "..."
    return s


def tool(fn):
    """Register fn as an MCP tool (name, signature and docstring as written) and as a possible recipe step."""
    wrapped = logged(fn)
    TOOLS[fn.__name__] = wrapped
    return mcp.tool()(wrapped)


def as_image(im) -> Image:
    return Image(data=render.jpeg(im), format="jpeg")


# ---------------------------------------------------------------- planes and views
def locate_plane(task: Task, axis, index, region):
    """The plane's axes, the box selecting the region in it, and the region clipped to the plane."""
    axes, box = task.plane(axis, index)
    H, W = (task.shape[task.spatial.index(a)] for a in axes)
    r0, c0, r1, c1 = region or [0, 0, H, W]
    r0, c0, r1, c1 = max(0, int(r0)), max(0, int(c0)), min(H, int(r1)), min(W, int(c1))
    if r1 <= r0 or c1 <= c0:
        raise ValueError(f"empty region; plane is {H} x {W} ({axes[0]} x {axes[1]})")
    it = iter([slice(r0, r1), slice(c0, c1)])
    box = tuple(next(it) if isinstance(b, slice) else b for b in box)
    return axes, box, (r0, c0, r1, c1)


def label_layers(task: Task, box, which, style, extra=None):
    out = []
    if which in ("semantic", "both"):
        out.append((np.asarray(task.semantic[box]), render.class_colors(task.spec.classes), style))
    if which in ("instances", "both"):
        lab = np.asarray(task.instances[box])
        cols = {int(v): render.PALETTE[int(v) % len(render.PALETTE)] for v in np.unique(lab) if v}
        out.append((lab, cols, "outline"))
    if extra is not None:
        out.append((extra.astype(np.int32), {1: (255, 255, 0)}, "fill"))
    return out


def view_title(task: Task, axis, index, extra=""):
    where = f"{axis}={index}" if len(task.shape) == 3 else "2D"
    cls = ", ".join(f"{n}={v}" for n, v in task.spec.classes.items())
    return f"{task.spec.name}  {where}  classes: {cls}  {extra}"


def view_image(task: Task, axis, index, region, layers="semantic", style="fill", raw_too=True, extra=None, note="",
               grid=0, channel=None, gamma=1.0):
    axes, box, (r0, c0, r1, c1) = locate_plane(task, axis, index, region)
    im = task.image(box)
    if channel is not None and im.ndim == 3:
        im = im[..., channel]
    raw = render.stretch(im)
    if gamma != 1.0:  # <1 brightens dim tissue next to bright structures
        raw = (255 * (raw / 255.0) ** gamma).astype(np.uint8)
    return render.compose(raw, label_layers(task, box, layers, style, extra), (r0, c0), tuple(axes),
                          task.pixel_size(axes[1]), task.spec.unit, view_title(task, axis, index, note),
                          raw_too=raw_too, rgb=raw.ndim == 3, grid=grid)


# ---------------------------------------------------------------- candidates (masks not yet written)
def new_candidate(task: Task, kind, box, mask, score=None, note="", labels=None) -> int:
    """kind "plane" (box selects one plane) or "volume"; labels: optional instance labels inside the mask."""
    cid = next(_candidate_ids)
    CANDIDATES[cid] = {"task": task.spec.name, "kind": kind, "box": box, "mask": mask, "score": score, "note": note,
                       "labels": labels, "time": time.time(), "tool": current_tool()}
    for old in sorted(CANDIDATES)[:-200]:  # keep memory bounded
        CANDIDATES.pop(old)
    return cid


def candidate_view(task: Task, axis, index, region, mask2d, cid, extra_note):
    return as_image(view_image(task, axis, index, region, "semantic", "outline", True, extra=mask2d,
                               note=f"candidate {cid} (yellow) {extra_note}"))


def candidate_on_plane(c, axis, i, pb, t) -> np.ndarray:
    """A candidate's mask on one plane, cropped to the plane box pb (zeros where it has no data)."""
    out = np.zeros(tuple(s.stop - s.start for s in pb if isinstance(s, slice)), bool)
    cb = c["box"]
    if c["kind"] == "plane":
        idx = next((b for b in cb if isinstance(b, int)), None)
        if idx is not None and idx != i:
            return out
        m, sl = c["mask"], [b for b in cb if isinstance(b, slice)]
    else:
        ai = t.spatial.index(axis)
        s = cb[ai]
        if not s.start <= i < s.stop:
            return out
        m = np.take(c["mask"], i - s.start, ai)
        sl = [b for k, b in enumerate(cb) if k != ai]
    ps = [b for b in pb if isinstance(b, slice)]
    ys = slice(max(sl[0].start, ps[0].start), min(sl[0].stop, ps[0].stop))
    xs = slice(max(sl[1].start, ps[1].start), min(sl[1].stop, ps[1].stop))
    if ys.stop > ys.start and xs.stop > xs.start:
        out[ys.start - ps[0].start:ys.stop - ps[0].start, xs.start - ps[1].start:xs.stop - ps[1].start] = \
            m[ys.start - sl[0].start:ys.stop - sl[0].start, xs.start - sl[1].start:xs.stop - sl[1].start]
    return out
