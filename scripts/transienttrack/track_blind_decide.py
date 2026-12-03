"""Write eye-review decisions for division candidates in the form track_link.py reads (decisions/<video>_divisions_pos.json,
matched by kind, frame and positions; plus <video>_divisions.json keyed by candidate key). The review file lists the
accepted candidate ids of each video ("<video>: id id ..."); every other candidate of that video is rejected.
track_blind_decide.py <linked dir> <decisions dir> <review file>"""
import json, sys
from pathlib import Path

lk, dd, rev = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); dd.mkdir(parents=True, exist_ok=True)
for line in rev.read_text().splitlines():
    if ":" not in line or line.startswith("#"):
        continue
    v, ids = line.split(":", 1); v = v.strip(); acc = {int(x) for x in ids.split()}
    cands = json.load(open(lk / v / "division_candidates.json"))
    unknown = acc - {c["id"] for c in cands}
    assert not unknown, (v, unknown)
    pos = [dict(kind=c["kind"], frame=c["frame"], pos=c["pos"], dpos=c["dpos"], ok=c["id"] in acc) for c in cands]
    json.dump(pos, open(dd / f"{v}_divisions_pos.json", "w"))
    json.dump({c["key"]: c["id"] in acc for c in cands}, open(dd / f"{v}_divisions.json", "w"))
    print(v, len(cands), "candidates", len(acc), "accepted", flush=True)
