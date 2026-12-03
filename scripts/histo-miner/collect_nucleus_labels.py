"""Collect per-sheet labels from the labelling workflow journal and check counts against numbering.json.
collect_nucleus_labels.py <journal.jsonl> <numbering.json> <out json>"""
import json, re, sys
journal, numbering, out = sys.argv[1:4]
num = json.load(open(numbering)); got = {}
for line in open(journal):
    e = json.loads(line)
    if e.get("type") != "result":
        continue
    v = e.get("result") or e.get("value") or {}
    if isinstance(v, str):
        try: v = json.loads(v)
        except Exception: continue
    for sh in (v.get("sheets") or []) if isinstance(v, dict) else []:
        name = re.sub(r"\.jpg$", "", sh["sheet"].split("/")[-1])
        got[name] = re.sub(r"[^TSLPGX]", "", sh["labels"].upper())
ok = {k: v for k, v in got.items() if k in num and len(v) == len(num[k]["ids"])}
bad = sorted(k for k, v in got.items() if k in num and len(v) != len(num[k]["ids"]))
missing = sorted(k for k in num if len(num[k]["ids"]) and k not in got)
json.dump({"labels": ok, "bad_count": bad, "missing": missing}, open(out, "w"))
from collections import Counter
print("sheets ok", len(ok), "bad count", len(bad), "missing", len(missing), dict(Counter("".join(ok.values()))))
