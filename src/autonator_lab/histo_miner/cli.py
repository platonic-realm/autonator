"""autonator: annotation tools for an agent. Runs on the cluster; scripts/histo-miner/toolkit.sh wraps it from a workstation.

  autonator zoom SHEET N [N ...]          close-ups (plain and outlined) and measurements of numbered objects
  autonator measure SHEET [N ...]         measurements only, as text (all numbers if none given)
  autonator examples SPEC.json NAME       reference sheet from chosen objects (spec: [{sheet, n, class, note}])
  autonator grid IMAGE [--cls C] [--prompts P.json]   image with a percent grid (and region border, prompts)
  autonator segment PROMPTS.json CLS      SAM 2.1 region masks from prompts (GPU); re-renders existing sheets
  autonator sheets [IMAGES ...]           labelling sheets for windows.json (all, or windows of these images)
  autonator add REQUESTS.json            outline missed objects at points (SAM 2), {sheet: [[x%, y%, class]]}
  autonator unadd IMAGE ID [ID ...]       remove added objects
  autonator review LABELS.json [SHEETS]   the sheets with current labels drawn in (class colours, '12P')

Every written file is printed as a line 'FILE <path relative to the workspace>'.
"""
import argparse
import json
import os
import sys

from autonator_lab.histo_miner import toolkit as tk


def main(argv=None):
    ap = argparse.ArgumentParser(prog="autonator")
    ap.add_argument("--ws", default=os.environ.get("AUTONATOR_WS"))
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("zoom"); a.add_argument("sheet"); a.add_argument("n", nargs="+", type=int)
    a.add_argument("--field", type=float, default=30.0)
    a = sp.add_parser("measure"); a.add_argument("sheet"); a.add_argument("n", nargs="*", type=int)
    a = sp.add_parser("examples"); a.add_argument("spec"); a.add_argument("name"); a.add_argument("--title", default="")
    a = sp.add_parser("grid"); a.add_argument("image", nargs="+"); a.add_argument("--cls"); a.add_argument("--prompts")
    a.add_argument("--tag", default="grid")
    a = sp.add_parser("segment"); a.add_argument("prompts"); a.add_argument("cls")
    a = sp.add_parser("sheets"); a.add_argument("images", nargs="*")
    a.add_argument("--where", help="only windows with this key=value, e.g. split=Val")
    a = sp.add_parser("review"); a.add_argument("labels", help='json {"labels": {sheet: letters}}')
    a.add_argument("sheets", nargs="*", help="sheets to render (default: all in the labels file)")
    a = sp.add_parser("add"); a.add_argument("requests", help='json {sheet: [[x_pct, y_pct, "C"], ...]}')
    a = sp.add_parser("unadd"); a.add_argument("image"); a.add_argument("ids", nargs="+", type=int)
    args = ap.parse_args(argv)
    ws = tk.Workspace(args.ws)
    rel = lambda p: f"FILE {os.path.relpath(p, ws.root)}"

    if args.cmd == "zoom":
        if len(args.n) > 8:
            sys.exit("at most 8 numbers per call")
        p, texts = tk.zoom(ws, args.sheet, args.n, args.field)
        print("\n".join(texts)); print(rel(p))
    elif args.cmd == "measure":
        e = ws.numbering()[args.sheet]
        ns = args.n or list(range(1, len(e["ids"]) + 1))
        name, ids = ws.resolve(args.sheet, ns)
        rows = tk.measure(ws, name, ids)
        for n, i in zip(ns, ids):
            print(f"#{n}: {tk.describe(rows[i])}" if i in rows else f"#{n}: none")
    elif args.cmd == "examples":
        spec = json.load(open(args.spec))
        print(rel(tk.examples(ws, spec, args.title or args.name, args.name)))
    elif args.cmd == "grid":
        prompts = {p["image"]: p for p in json.load(open(args.prompts))} if args.prompts else {}
        for im in args.image:
            print(rel(tk.grid(ws, im, args.cls, prompts.get(im), tag=args.tag)))
    elif args.cmd == "segment":
        done = tk.segment(ws, json.load(open(args.prompts)), args.cls)
        for name, frac in done:
            print(f"{name}: {100 * frac:.1f}% {args.cls}")
            print(f"FILE regions/{name}__{args.cls}.png")
        # sheets already rendered for these images are re-rendered, so their region borders stay current
        imgs = {name for name, _ in done}
        num = ws.numbering()
        have = {v["window"] for v in num.values() if v["image"] in imgs}
        if have:
            wins = [w for w in json.loads((ws.root / "windows.json").read_text()) if w["name"] in have]
            num = tk.sheets(ws, wins)
            for k in sorted(k for k, v in num.items() if v["window"] in have):
                print(f"FILE sheets/{k}.jpg")
    elif args.cmd == "sheets":
        wins = json.loads((ws.root / "windows.json").read_text())
        if args.images:
            wins = [w for w in wins if w["image"] in set(args.images)]
        if args.where:
            k, v = args.where.split("=", 1)
            wins = [w for w in wins if str(w.get(k)) == v]
        num = tk.sheets(ws, wins)
        names = {w["name"] for w in wins}
        n = [k for k, v in num.items() if v["window"] in names]
        print(f"{len(n)} sheets, {sum(len(num[k]['ids']) for k in n)} objects")

    elif args.cmd == "review":
        labs = json.load(open(args.labels))["labels"]
        if args.sheets:
            labs = {k: v.replace(" ", "") for k, v in labs.items() if k in set(args.sheets)}
        else:
            labs = {k: v.replace(" ", "") for k, v in labs.items()}
        num = ws.numbering()
        wnames = {num[k]["window"] for k in labs}
        wins = [w for w in json.loads((ws.root / "windows.json").read_text()) if w["name"] in wnames]
        for p in tk.sheets(ws, wins, letters=labs):
            print(rel(p))

    elif args.cmd == "add":
        res, check = tk.add(ws, json.load(open(args.requests)))
        for r in res:
            print(f"{r['sheet']} ({r['point'][0]}, {r['point'][1]}) {r['class']}: {r['result']}")
        if check:
            print(rel(check))
    elif args.cmd == "unadd":
        tk.remove_added(ws, args.image, args.ids)
        print("removed", args.ids, "from", args.image)


if __name__ == "__main__":
    main()
