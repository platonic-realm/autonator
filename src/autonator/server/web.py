"""Read-only web view: tasks with critic scores, a plane viewer, the activity log and critic rounds."""
from __future__ import annotations

import html
import json
import time
from pathlib import Path

from starlette.responses import HTMLResponse, Response

from autonator import render
from autonator.server.core import STATE, get_task, mcp, store, view_image
from autonator.server.critics import round_summary


def _page(title, body):
    return HTMLResponse(f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font-family:sans-serif;margin:16px;max-width:1500px}} td,th{{padding:3px 8px;vertical-align:top;
border-bottom:1px solid #ddd;font-size:13px}} img{{max-width:100%}} pre{{white-space:pre-wrap;margin:0}}
a{{color:#035}}</style></head><body><p><a href="/">tasks</a> · <a href="/log">activity log</a></p>{body}</body></html>""")


@mcp.custom_route("/", methods=["GET"])
async def web_index(request):
    rows = []
    for n in store().names():
        t = get_task(n)
        rows.append(f"<tr><td><a href='/task/{n}'>{n}</a></td><td>{dict(zip(t.spatial, t.shape))}</td>"
                    f"<td>{html.escape(json.dumps(t.spec.classes))}</td><td>{len(t.edits())}</td>"
                    f"<td><pre>{html.escape(round_summary(n))}</pre></td></tr>")
    return _page("autonator", "<h2>Tasks</h2><table><tr><th>task</th><th>shape</th><th>classes</th><th>edits</th>"
                 "<th>critic rounds</th></tr>" + "".join(rows) + "</table>")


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
                  f"<td>{html.escape(str(e['box']))}</td><td>{html.escape(e['note'])}</td><td>{'undone' if e.get('undone') else ''}</td></tr>"
                  for e in t.edits()[-50:][::-1])
    rounds = "".join(f"<li><a href='/critics/{n}/{int(rd.name.split('_')[1])}'>{rd.name}</a></li>"
                     for rd in sorted((t.root / 'critics').glob('round_*'))) if (t.root / "critics").exists() else ""
    return _page(n, f"<h2>{n}</h2><p>{html.escape(t.spec.notes)}</p>{form}<img src='{src}'>"
                 f"<h3>Critic rounds</h3><pre>{html.escape(round_summary(n))}</pre><ul>{rounds}</ul>"
                 f"<h3>Last edits</h3><table><tr><th>#</th><th>mode</th><th>value</th><th>voxels</th><th>box</th>"
                 f"<th>note</th><th></th></tr>{eds}</table>")


@mcp.custom_route("/render", methods=["GET"])
async def web_render(request):
    q = request.query_params
    t = get_task(q["task"])
    axis = q.get("axis") or None
    index = int(q["index"]) if axis else None
    region = [int(v) for v in q["region"].split(",")] if q.get("region") else None
    im = view_image(t, axis, index, region, q.get("layers", "semantic"), "fill", True)
    return Response(render.jpeg(im), media_type="image/jpeg")


@mcp.custom_route("/log", methods=["GET"])
async def web_log(request):
    p = STATE.log_dir / "calls.jsonl"
    recs = [json.loads(x) for x in p.read_text().splitlines()][-int(request.query_params.get("n", 100)):] if p.exists() else []
    rows = []
    for r in recs[::-1]:
        ims = "".join(f"<a href='/logimg/{i}'><img src='/logimg/{i}' style='max-height:160px'></a> " for i in r.get("images", []))
        rows.append(f"<tr><td>{r['id']}</td><td>{time.strftime('%H:%M:%S', time.localtime(r['time']))}</td>"
                    f"<td><b>{r['tool']}</b><pre>{html.escape(json.dumps(r['args'])[:800])}</pre></td>"
                    f"<td>{r['seconds']} s</td><td><pre>{html.escape(r.get('error') or r.get('text', '')[:1200])}</pre>{ims}</td></tr>")
    return _page("log", "<h2>Activity log</h2><table>" + "".join(rows) + "</table>")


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
