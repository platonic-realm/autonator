"""Read-only web view: tasks with critic scores, a plane viewer, datasets with their toolsets and releases, the
activity log (filtered by dataset, toolset and tool) and critic rounds."""
from __future__ import annotations

import html
import json
import time
from pathlib import Path

from starlette.responses import HTMLResponse, Response

from autonator import render
from autonator.datasets import diff, summary
from autonator.server.core import STATE, get_task, mcp, store, view_image
from autonator.server.critics import round_summary


def _page(title, body):
    return HTMLResponse(f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font-family:sans-serif;margin:16px;max-width:1500px}} td,th{{padding:3px 8px;vertical-align:top;
border-bottom:1px solid #ddd;font-size:13px}} img{{max-width:100%}} pre{{white-space:pre-wrap;margin:0}}
a{{color:#035}}</style></head><body><p><a href="/">tasks</a> · <a href="/datasets">datasets</a> ·
<a href="/log">activity log</a></p>{body}</body></html>""")


@mcp.custom_route("/", methods=["GET"])
async def web_index(request):
    rows = []
    for n in store().names():
        t = get_task(n)
        rows.append(f"<tr><td><a href='/task/{n}'>{n}</a></td><td>{_dataset_link(t.spec.dataset)}</td>"
                    f"<td>{dict(zip(t.spatial, t.shape))}</td>"
                    f"<td>{html.escape(json.dumps(t.spec.classes))}</td><td>{len(t.edits())}</td>"
                    f"<td><pre>{html.escape(round_summary(n))}</pre></td></tr>")
    return _page("autonator", "<h2>Tasks</h2><table><tr><th>task</th><th>dataset</th><th>shape</th><th>classes</th>"
                 "<th>edits</th><th>critic rounds</th></tr>" + "".join(rows) + "</table>")


def _dataset_link(name: str | None) -> str:
    return f"<a href='/dataset/{html.escape(name)}'>{html.escape(name)}</a>" if name else ""


def _stamp(e: dict) -> str:
    p = e.get("provenance") or {}
    return f"v{p['toolset']} {html.escape(p.get('tool') or '')}" if p.get("toolset") else html.escape(p.get("tool") or "")


@mcp.custom_route("/task/{name}", methods=["GET"])
async def web_task(request):
    n = request.path_params["name"]
    t = get_task(n)
    q = request.query_params
    axis = q.get("axis", t.spatial[0] if len(t.shape) == 3 else "")
    ai = t.spatial.index(axis) if axis else None
    index = int(q.get("index", t.shape[ai] // 2 if ai is not None else 0))
    reg = q.get("region", "")
    layers = q.get("layers", "semantic")
    mx = t.shape[ai] - 1 if ai is not None else 0
    src = f"/render?task={n}&axis={axis}&index={index}&region={reg}&layers={layers}"
    form = (f"<form>axis <select name=axis>{''.join(f'<option {'selected' if a == axis else ''}>{a}</option>' for a in t.spatial) if ai is not None else ''}</select> "
            f"index <input name=index type=number value={index} min=0 max={mx} style='width:80px'> "
            f"<input type=range min=0 max={mx} value={index} oninput='this.form.index.value=this.value' style='width:300px'> "
            f"region r0,c0,r1,c1 <input name=region value='{html.escape(reg)}' style='width:160px'> "
            f"layers <select name=layers>{''.join(f'<option {'selected' if name == layers else ''}>{name}</option>' for name in ['semantic','instances','both','none'])}</select> "
            f"<button>show</button></form>")
    eds = "".join(f"<tr><td>{e['edit']}</td><td>{e['mode']}</td><td>{e['value']}</td><td>{e['changed_voxels']}</td>"
                  f"<td>{html.escape(str(e['box']))}</td><td>{html.escape(e['note'])}</td><td>{_stamp(e)}</td>"
                  f"<td>{'undone' if e.get('undone') else ''}</td></tr>"
                  for e in t.edits()[-50:][::-1])
    rounds = "".join(f"<li><a href='/critics/{n}/{int(rd.name.split('_')[1])}'>{rd.name}</a></li>"
                     for rd in sorted((t.root / 'critics').glob('round_*'))) if (t.root / "critics").exists() else ""
    member = f"<p>dataset {_dataset_link(t.spec.dataset)}</p>" if t.spec.dataset else ""
    return _page(n, f"<h2>{n}</h2>{member}<p>{html.escape(t.spec.notes)}</p>{form}<img src='{src}'>"
                 f"<h3>Critic rounds</h3><pre>{html.escape(round_summary(n))}</pre><ul>{rounds}</ul>"
                 f"<h3>Last edits</h3><table><tr><th>#</th><th>mode</th><th>value</th><th>voxels</th><th>box</th>"
                 f"<th>note</th><th>toolset, tool</th><th></th></tr>{eds}</table>")


@mcp.custom_route("/render", methods=["GET"])
async def web_render(request):
    q = request.query_params
    t = get_task(q["task"])
    axis = q.get("axis") or None
    index = int(q["index"]) if axis else None
    region = [int(v) for v in q["region"].split(",")] if q.get("region") else None
    im = view_image(t, axis, index, region, q.get("layers", "semantic"), "fill", True)
    return Response(render.jpeg(im), media_type="image/jpeg")


@mcp.custom_route("/datasets", methods=["GET"])
async def web_datasets(request):
    ds = store().datasets
    rows = []
    for name in ds.names():
        info, pending = ds.info(name), ds.pending(name)
        rows.append(f"<tr><td>{_dataset_link(name)}</td><td>{html.escape(info['description'])}</td>"
                    f"<td>{len(info['tasks'])}</td><td>v{ds.latest(name)}</td><td>{len(ds.releases(name))}</td>"
                    f"<td>{html.escape(summary(pending)) if pending else ''}</td></tr>")
    return _page("datasets", "<h2>Datasets</h2><table><tr><th>dataset</th><th>description</th><th>tasks</th>"
                 "<th>toolset</th><th>releases</th><th>changes not yet cut</th></tr>" + "".join(rows) + "</table>")


@mcp.custom_route("/dataset/{name}", methods=["GET"])
async def web_dataset(request):
    ds = store().datasets
    name = request.path_params["name"]
    info = ds.info(name)
    e = html.escape
    tasks = "".join(f"<li><a href='/task/{e(t)}'>{e(t)}</a></li>" for t in info["tasks"])
    toolsets, previous = [], {}
    for v in ds.versions(name):
        ts = ds.toolset(name, v)
        changes = diff(previous, ts)
        toolsets.append(f"<tr><td>v{v}</td><td>{e(ts['created'])}</td><td>{e(ts['note'])}</td>"
                        f"<td>{e(summary(changes))}</td><td><a href='/log?dataset={e(name)}&toolset={v}'>calls</a>"
                        f"</td><td><details><summary>contents</summary><pre>{e(json.dumps(ts, indent=1))}</pre>"
                        f"</details></td></tr>")
        previous = ts
    releases = "".join(f"<tr><td>v{r['version']}</td><td>v{r['toolset']}</td><td>{e(r['path'])}</td>"
                       f"<td>{e(r['note'])}</td><td>{e(r['recorded'])}</td></tr>" for r in ds.releases(name))
    pending = ds.pending(name)
    return _page(name, f"<h2>{e(name)}</h2><p>{e(info['description'])}</p>"
                 f"<p>parameters <code>{e(json.dumps(info.get('params', {})))}</code></p>"
                 + (f"<p>changes not yet cut (the next edit cuts them): {e(summary(pending))}</p>" if pending else "")
                 + "<h3>Toolsets</h3><table><tr><th>version</th><th>cut</th><th>note</th><th>changes from previous</th>"
                 f"<th></th><th></th></tr>{''.join(toolsets[::-1])}</table>"
                 "<h3>Releases</h3><table><tr><th>release</th><th>toolset</th><th>path</th><th>note</th>"
                 f"<th>recorded</th></tr>{releases}</table><h3>Tasks</h3><ul>{tasks}</ul>")


def _log_filter(q) -> dict:
    """The log filters given in the query: dataset, toolset (a number) and tool."""
    f = {k: q.get(k) for k in ("dataset", "tool") if q.get(k)}
    toolset = str(q.get("toolset") or "").strip().removeprefix("v")
    if toolset.isdigit():  # anything else is no filter, not an error page
        f["toolset"] = int(toolset)
    return f


@mcp.custom_route("/log", methods=["GET"])
async def web_log(request):
    q = request.query_params
    p = STATE.log_dir / "calls.jsonl"
    wanted = _log_filter(q)
    recs = [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
    recs = [r for r in recs if all(r.get(k) == v for k, v in wanted.items())][-int(q.get("n", 100)):]
    form = ("<form>" + "".join(f"{k} <input name={k} value='{html.escape(str(wanted.get(k, '')))}' style='width:140px'> "
                               for k in ("dataset", "toolset", "tool")) + "<button>filter</button></form>")
    rows = []
    for r in recs[::-1]:
        ims = "".join(f"<a href='/logimg/{i}'><img src='/logimg/{i}' style='max-height:160px'></a> " for i in r.get("images", []))
        rows.append(f"<tr><td>{r['id']}</td><td>{time.strftime('%H:%M:%S', time.localtime(r['time']))}</td>"
                    f"<td><b>{r['tool']}</b> {_dataset_link(r.get('dataset'))}"
                    f"{' v' + str(r['toolset']) if r.get('toolset') else ''}<pre>{html.escape(json.dumps(r['args'])[:800])}</pre></td>"
                    f"<td>{r['seconds']} s</td><td><pre>{html.escape(r.get('error') or r.get('text', '')[:1200])}</pre>{ims}</td></tr>")
    return _page("log", "<h2>Activity log</h2>" + form + "<table>" + "".join(rows) + "</table>")


@mcp.custom_route("/logimg/{name}", methods=["GET"])
async def web_logimg(request):
    p = STATE.log_dir / "img" / Path(request.path_params["name"]).name
    return Response(p.read_bytes(), media_type="image/jpeg")


@mcp.custom_route("/critics/{name}/{round}", methods=["GET"])
async def web_critics(request):
    t = get_task(request.path_params["name"])
    rd = t.root / "critics" / f"round_{int(request.path_params['round']):03d}"
    items = json.loads((rd / "items.json").read_text())
    scores = [json.loads(x) for x in (rd / "scores.jsonl").read_text().splitlines()] if (rd / "scores.jsonl").exists() else []
    rows = []
    for it in items:
        ims = "".join(f"<img src='/criticimg/{t.spec.name}/{rd.name}/item{it['item']:02d}_{v}.jpg' style='max-height:260px'> "
                      for v in it["views"])
        sc = "".join(f"<p><b>{html.escape(s['critic'])}</b>: outline {s['outline']}, classes {s['classes']}, "
                     f"completeness {s['completeness']}<br>{html.escape(s['reasons'])}</p>" for s in scores if s["item"] == it["item"])
        rows.append(f"<tr><td>{it['item']}<br>{it['center']}</td><td>{ims}</td><td>{sc}</td></tr>")
    return _page(rd.name, f"<h2>{t.spec.name} {rd.name}</h2><pre>{html.escape(round_summary(t.spec.name, int(request.path_params['round'])))}</pre><table>{''.join(rows)}</table>")


@mcp.custom_route("/criticimg/{name}/{round}/{file}", methods=["GET"])
async def web_criticimg(request):
    t = get_task(request.path_params["name"])
    p = t.root / "critics" / Path(request.path_params["round"]).name / Path(request.path_params["file"]).name
    return Response(p.read_bytes(), media_type="image/jpeg")
