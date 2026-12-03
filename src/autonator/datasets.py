"""Datasets and their toolsets: which tools made which labels.

A dataset is a named group of tasks; a task belongs to at most one. Per dataset the server keeps numbered,
immutable toolsets v1, v2, ...: the server and instruction-file versions, the recipes and code tools available to
the dataset with a hash of each definition, the trained models of its tasks with a hash of their weights, and the
key parameters the agent records. Every edit and export is stamped with {dataset, toolset, tool}.

Under the tasks folder:
  _datasets/<name>/dataset.json        name, description, created, tasks, params
  _datasets/<name>/toolset_v<N>.json   one toolset per version, written once and made read-only
  _datasets/<name>/releases.json       delivered releases, each with the toolset that made it

Nothing is stamped with an out-of-date toolset: when the current state differs from the newest toolset (a recipe,
code tool or model added, changed or removed, parameters changed, the server upgraded), the next stamp first cuts
a new version with the note "auto: <what changed>".
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import subprocess
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path

from autonator import __version__

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
DEFINITIONS = {"recipes": "_recipes", "code_tools": "_code_tools"}  # toolset key -> folder of JSON definitions
CHANGE_LABELS = {"recipes": "recipe", "code_tools": "code tool", "models": "model", "params": "parameter"}

# The tools running in this context, outermost first (a recipe and its steps), so a stamp can say which tool
# wrote. Each entry also collects the dataset and toolset its call stamped, for the activity log.
_calls: ContextVar[tuple[dict, ...]] = ContextVar("autonator_calls", default=())


@contextmanager
def tool_call(name: str) -> Iterator[dict]:
    """Mark `name` as the running tool for everything stamped inside; yields the call's record."""
    call = {"tool": name, "dataset": None, "toolset": None}
    token = _calls.set(_calls.get() + (call,))
    try:
        yield call
    finally:
        _calls.reset(token)


def current_tool() -> str | None:
    calls = _calls.get()
    return calls[-1]["tool"] if calls else None


def _stamp(dataset: str | None, toolset: int | None) -> dict:
    calls = _calls.get()
    for c in calls:
        c["dataset"], c["toolset"] = dataset, toolset
    stamp = {"dataset": dataset, "toolset": toolset, "tool": calls[-1]["tool"] if calls else None}
    if len(calls) > 1:
        stamp["via"] = [c["tool"] for c in calls[:-1]]
    return stamp


def unstamped() -> dict:
    """The stamp of a task outside any dataset: only the tool is known."""
    return _stamp(None, None)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- versions and hashes
@functools.cache
def server_commit() -> str | None:
    """The server checkout's git commit ("+modified" if tracked files differ from it), or $AUTONATOR_COMMIT for
    copies without .git; None when neither is known."""
    if os.environ.get("AUTONATOR_COMMIT"):
        return os.environ["AUTONATOR_COMMIT"]
    checkout = Path(__file__).resolve().parents[2]

    def git(*args: str) -> str:
        r = subprocess.run(["git", "-C", str(checkout), *args], capture_output=True, text=True, timeout=10)
        if r.returncode:
            raise subprocess.SubprocessError(r.stderr)
        return r.stdout.strip()
    try:
        # an installed package may sit inside some other repository: only trust the server's own checkout
        if Path(git("rev-parse", "--show-toplevel")).resolve() != checkout:
            return None
        modified = git("status", "--porcelain", "--untracked-files=no")
        return git("rev-parse", "--short", "HEAD") + ("+modified" if modified else "")
    except (OSError, subprocess.SubprocessError):
        return None


def instructions_version() -> str:
    """The instruction file ships with the repository and carries its version; a deployment using another
    instruction file names it in $AUTONATOR_INSTRUCTIONS_VERSION."""
    return os.environ.get("AUTONATOR_INSTRUCTIONS_VERSION", __version__)


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


_file_hashes: dict[str, tuple[tuple[int, int], str]] = {}


def sha256_file(path: Path) -> str:
    """Hash of a file's content, cached by size and modification time (model weights are hashed on every stamp)."""
    st = path.stat()
    key = (st.st_size, st.st_mtime_ns)
    cached = _file_hashes.get(str(path))
    if cached and cached[0] == key:
        return cached[1]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    _file_hashes[str(path)] = (key, h.hexdigest())
    return h.hexdigest()


# ---------------------------------------------------------------- differences between toolsets
def diff(a: dict, b: dict) -> dict:
    """What changed from toolset (or state) a to b: old and new values of the versions; added, removed and
    changed names of recipes, code tools, models and parameters."""
    out = {}
    for k in ("server", "instructions"):
        if a.get(k) != b.get(k):
            out[k] = [a.get(k), b.get(k)]
    for k in CHANGE_LABELS:
        old, new = a.get(k, {}), b.get(k, {})
        change = {"added": sorted(new.keys() - old.keys()), "removed": sorted(old.keys() - new.keys()),
                  "changed": sorted(n for n in old.keys() & new.keys() if old[n] != new[n])}
        change = {kind: names for kind, names in change.items() if names}
        if change:
            out[k] = change
    return out


def summary(changes: dict) -> str:
    """One line for a diff, e.g. "recipe added nuclei; model changed t1/head"."""
    parts = []
    for k in ("server", "instructions"):
        if k in changes:
            parts.append(f"{k} {changes[k][0]} -> {changes[k][1]}")
    for k, label in CHANGE_LABELS.items():
        for kind, names in changes.get(k, {}).items():
            parts.append(f"{label} {kind} {', '.join(names)}")
    return "; ".join(parts) or "no changes"


# ---------------------------------------------------------------- the datasets of a tasks folder
class Datasets:
    def __init__(self, root: Path):
        self.root = root
        self.dir = root / "_datasets"
        self._lock = threading.RLock()  # two edits must not cut the same version twice

    def names(self) -> list[str]:
        return sorted(p.parent.name for p in self.dir.glob("*/dataset.json"))

    def info(self, name: str) -> dict:
        p = self.dir / name / "dataset.json"
        if not p.exists():
            raise ValueError(f"no dataset {name!r}; datasets: {self.names()}")
        return json.loads(p.read_text())

    def _write_info(self, info: dict) -> None:
        (self.dir / info["name"] / "dataset.json").write_text(json.dumps(info, indent=1))

    def create(self, name: str, description: str = "") -> dict:
        if not NAME.fullmatch(name):
            raise ValueError("a dataset name uses letters, digits, '.', '_' and '-', starting with a letter or digit")
        with self._lock:
            if (self.dir / name / "dataset.json").exists():
                raise ValueError(f"dataset {name} exists")
            (self.dir / name).mkdir(parents=True, exist_ok=True)
            info = {"name": name, "description": description, "created": now(), "tasks": [], "params": {}}
            self._write_info(info)
        return info

    def add_task(self, name: str, task: str) -> None:
        with self._lock:
            info = self.info(name)
            if task not in info["tasks"]:
                info["tasks"] = sorted(info["tasks"] + [task])
                self._write_info(info)

    def remove_task(self, name: str, task: str) -> None:
        with self._lock:
            info = self.info(name)
            info["tasks"] = [t for t in info["tasks"] if t != task]
            self._write_info(info)

    def set_params(self, name: str, params: dict, replace: bool = False) -> dict:
        with self._lock:
            info = self.info(name)
            info["params"] = dict(params) if replace else {**info.get("params", {}), **params}
            self._write_info(info)
        return info["params"]

    # ------------------------------------------------------------ toolsets
    def versions(self, name: str) -> list[int]:
        return sorted(int(p.stem.removeprefix("toolset_v")) for p in (self.dir / name).glob("toolset_v*.json"))

    def latest(self, name: str) -> int | None:
        v = self.versions(name)
        return v[-1] if v else None

    def toolset(self, name: str, version: int | None = None) -> dict:
        self.info(name)
        version = version if version is not None else self.latest(name)
        p = self.dir / name / f"toolset_v{version}.json"
        if version is None or not p.exists():
            raise ValueError(f"dataset {name} has no toolset v{version}; versions: {self.versions(name)}")
        return json.loads(p.read_text())

    def state(self, name: str) -> dict:
        """What a toolset cut now would hold (without version, date and note)."""
        info = self.info(name)
        out = {"server": {"version": __version__, "commit": server_commit()}, "instructions": instructions_version()}
        for key, folder in DEFINITIONS.items():
            out[key] = self._definitions(self.root / folder, name)
        out["models"] = self._models(info["tasks"])
        out["params"] = info.get("params", {})
        return out

    def _definitions(self, folder: Path, name: str) -> dict[str, str]:
        """Definitions available to the dataset (its own and those of no dataset), each with a hash; the save time
        is left out so saving the same definition again is no change."""
        out = {}
        for p in sorted(folder.glob("*.json")):
            d = json.loads(p.read_text())
            if d.get("dataset") in (None, "", name):
                out[p.stem] = sha256_json({k: v for k, v in d.items() if k != "saved"})
        return out

    def _models(self, tasks: list[str]) -> dict[str, str]:
        return {f"{t}/{p.stem}": sha256_file(p) for t in tasks for p in sorted((self.root / t / "models").glob("*.pt"))}

    def pending(self, name: str) -> dict:
        """Changes since the newest toolset that the next stamp would cut a version for."""
        latest = self.latest(name)
        return diff(self.toolset(name, latest) if latest else {}, self.state(name))

    def cut(self, name: str, note: str) -> tuple[dict, bool]:
        """Snapshot the current state as the next version; (toolset, True), or (newest toolset, False) when nothing
        changed since it."""
        with self._lock:
            latest = self.latest(name)
            state = self.state(name)
            if latest is not None:
                newest = self.toolset(name, latest)
                if not diff(newest, state):
                    return newest, False
            version = (latest or 0) + 1
            rec = {"dataset": name, "version": version, "parent": latest, "created": now(), "note": note, **state}
            p = self.dir / name / f"toolset_v{version}.json"
            with open(p, "x") as f:  # "x": an existing version is never overwritten
                json.dump(rec, f, indent=1)
            p.chmod(0o444)
        return rec, True

    def current(self, name: str) -> int:
        """The toolset version in force, cutting one first when the tools changed since the newest."""
        with self._lock:
            latest = self.latest(name)
            changes = self.pending(name)
            if latest is None or changes:
                rec, _ = self.cut(name, "auto: " + (summary(changes) if latest else "first toolset"))
                return rec["version"]
            return latest

    def stamp(self, name: str | None) -> dict:
        """{dataset, toolset, tool} (and "via": the calling recipe) for an edit or export."""
        return _stamp(name, self.current(name)) if name else unstamped()

    # ------------------------------------------------------------ releases
    def releases(self, name: str) -> list[dict]:
        p = self.dir / name / "releases.json"
        return json.loads(p.read_text()) if p.exists() else []

    def record_release(self, name: str, version: int, path: Path, note: str = "") -> dict:
        """Register release v<version> in folder `path` with the toolset in force, and name that toolset in the
        release's version.json (created if missing)."""
        if not path.is_dir():
            raise ValueError(f"{path} is not a folder: make the release first (see the versioning standard)")
        with self._lock:
            releases = self.releases(name)
            done = next((r for r in releases if r["version"] == version), None)
            if done:
                raise ValueError(f"release v{version} of {name} is recorded already (toolset v{done['toolset']}); "
                                 "a release never changes: make a new one")
            toolset = self.current(name)
            rec = {"version": version, "path": str(path), "toolset": toolset, "note": note, "recorded": now()}
            (self.dir / name / "releases.json").write_text(json.dumps(releases + [rec], indent=1))
            vj = path / "version.json"
            meta = json.loads(vj.read_text()) if vj.exists() else {"version": version}
            meta["toolset"] = {"dataset": name, "version": toolset}
            vj.write_text(json.dumps(meta, indent=1))
        return rec
