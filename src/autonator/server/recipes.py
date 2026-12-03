"""Recipes: pipelines the agent saves as new tools (compositions of existing tools, persisted as JSON)."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from mcp.server.mcpserver import Context

from autonator.server.core import JOBS, TOOLS, logged, mcp, store, tool


def _fill(v, params):
    """Replace "{name}" (whole string: keeps the parameter's type) or {name} inside strings."""
    if isinstance(v, str):
        m = re.fullmatch(r"\{(\w+)\}", v)
        if m and m.group(1) in params:
            return params[m.group(1)]
        return v.format(**params) if "{" in v else v
    if isinstance(v, list):
        return [_fill(x, params) for x in v]
    if isinstance(v, dict):
        return {k: _fill(x, params) for k, x in v.items()}
    return v


def _wait(text: str, poll=20):
    m = re.search(r"job (\d+)", text)
    if not m:
        return text
    jid = int(m.group(1))
    while JOBS[jid]["state"] not in ("done", "failed"):
        time.sleep(poll)
    j = JOBS[jid]
    if j["state"] == "failed":
        raise RuntimeError(f"job {jid} failed: {j.get('error')}")
    return f"{text} -> job {jid} done"


def _run_recipe(rec: dict, args: dict) -> str:
    params = {k: v.get("default") for k, v in rec.get("params", {}).items()}
    params.update(args or {})
    missing = [k for k, v in params.items() if v is None and rec["params"][k].get("required")]
    if missing:
        raise ValueError(f"missing parameters: {missing}")
    out = []
    for i, st in enumerate(rec["steps"], 1):
        fn = TOOLS[st["tool"]]
        res = fn(**_fill(st.get("args", {}), params))
        text = "\n".join(x for x in (res if isinstance(res, list) else [res]) if isinstance(x, str))
        if st.get("wait"):
            text = _wait(text)
        out.append(f"step {i} {st['tool']}: {text[:400]}")
    return "\n".join(out)


def _recipe_dir() -> Path:
    d = store().root / "_recipes"
    d.mkdir(exist_ok=True)
    return d


def _register_recipe(rec: dict):
    name = f"recipe_{rec['name']}"
    pdoc = "; ".join(f"{k}: {v.get('description', '')} (default {v.get('default')!r})" for k, v in rec.get("params", {}).items())

    def fn(args: dict | None = None) -> str:
        return _run_recipe(rec, args or {})
    fn.__name__ = name
    try:
        mcp.remove_tool(name)
    except Exception:
        pass
    scope = f", dataset {rec['dataset']}" if rec.get("dataset") else ""
    mcp.add_tool(logged(fn), name=name, description=f"[recipe, family {rec.get('family', '-')}{scope}] {rec['description']}"
                 f"\nParameters (pass as args): {pdoc}")


@mcp.tool()
async def save_recipe(name: str, description: str, steps: list[dict], params: dict[str, dict] | None = None,
                      family: str = "", dataset: str | None = None, ctx: Context | None = None) -> str:
    """Save a working pipeline as a new tool named recipe_<name>. steps: [{"tool": existing tool name, "args":
    {...}, "wait": true for background jobs (train_model, apply_model) to finish before the next step}].
    Arguments may refer to parameters as "{param}". params: {param: {"description", "default", "required"}}.
    family: the image family it is meant for (e.g. "EM", "H&E"). dataset: the dataset it is made for (it then
    belongs to that dataset's toolset only); None: available to every dataset, part of each one's toolset.
    Saving or changing a recipe changes the toolsets it belongs to: the next edit there cuts a new version.
    Recipes can only call existing tools. The tool persists across restarts; run it directly or with
    run_recipe."""
    if dataset is not None:
        store().datasets.info(dataset)
    for st in steps:
        if st.get("tool") not in TOOLS or st["tool"].startswith(("save_recipe", "recipe_")):
            raise ValueError(f"unknown or not allowed tool {st.get('tool')!r}")
    rec = {"name": name, "description": description, "steps": steps, "params": params or {}, "family": family,
           "dataset": dataset, "saved": time.time()}
    (_recipe_dir() / f"{name}.json").write_text(json.dumps(rec, indent=1))
    _register_recipe(rec)
    if ctx is not None:
        try:
            await ctx.notify_tools_changed()
        except Exception:
            pass
    return f"saved recipe {name} as tool recipe_{name} ({len(steps)} steps)"


@mcp.tool()
async def remove_recipe(name: str, ctx: Context | None = None) -> str:
    """Retire a recipe (its file is moved to _recipes/retired/)."""
    p = _recipe_dir() / f"{name}.json"
    (p.parent / "retired").mkdir(exist_ok=True)
    p.rename(p.parent / "retired" / f"{name}_{int(time.time())}.json")
    mcp.remove_tool(f"recipe_{name}")
    if ctx is not None:
        try:
            await ctx.notify_tools_changed()
        except Exception:
            pass
    return f"removed recipe {name}"


@tool
def list_recipes(family: str | None = None, dataset: str | None = None) -> str:
    """Saved recipes with their parameters (for clients that do not refresh their tool list, use run_recipe).
    family: only this image family; dataset: only recipes available to this dataset (its own and those of no
    dataset)."""
    out = []
    for p in sorted(_recipe_dir().glob("*.json")):
        r = json.loads(p.read_text())
        if family and r.get("family") != family:
            continue
        if dataset and r.get("dataset") not in (None, "", dataset):
            continue
        scope = f", dataset {r['dataset']}" if r.get("dataset") else ""
        out.append(f"{r['name']} [{r.get('family', '-')}{scope}]: {r['description']} | params {list(r.get('params', {}))} | "
                   f"steps {[st['tool'] for st in r['steps']]}")
    return "\n".join(out) or "no recipes"


@tool
def run_recipe(name: str, args: dict | None = None) -> str:
    """Run a saved recipe by name (same as calling recipe_<name>)."""
    return _run_recipe(json.loads((_recipe_dir() / f"{name}.json").read_text()), args or {})


def load_saved_recipes() -> int:
    """Register every saved recipe as a tool (at startup); returns how many."""
    paths = sorted(_recipe_dir().glob("*.json"))
    for p in paths:
        _register_recipe(json.loads(p.read_text()))
    return len(paths)
