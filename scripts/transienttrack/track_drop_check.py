"""Why accepted division candidates are not applied: counts per reason. track_drop_check.py <linked> <decisions> <video>..."""
import json, sys
from pathlib import Path
import pandas as pd
lk, dd = Path(sys.argv[1]), Path(sys.argv[2]); tot = {}
for v in sys.argv[3:]:
    c = json.load(open(lk / v / "division_candidates.json")); d = json.load(open(dd / f"{v}_divisions.json"))
    tr = pd.read_csv(lk / v / "ctc_files" / "man_track.txt", sep=" ", names=["L", "B", "E", "P"])
    acc = [k for k in c if d.get(k["key"])]
    unkeyed = sum(1 for k in c if k["key"] not in d)
    tot.setdefault("candidates", 0); tot["candidates"] += len(c)
    tot.setdefault("not_in_decisions", 0); tot["not_in_decisions"] += unkeyed
    tot.setdefault("accepted", 0); tot["accepted"] += len(acc)
    tot.setdefault("accepted_kindB", 0); tot["accepted_kindB"] += sum(k["kind"] == "B" for k in acc)
    mothers = [k["mother"] for k in acc]
    tot.setdefault("dup_mother", 0); tot["dup_mother"] += len(mothers) - len(set(mothers))
    tot.setdefault("parents_in_output", 0); tot["parents_in_output"] += tr[tr.P > 0].P.nunique()
    tot.setdefault("accepted_before_f49", 0); tot["accepted_before_f49"] += sum(k["frame"] < 49 for k in acc)
print(tot)
