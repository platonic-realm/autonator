"""Per-video tables of the human annotations (from the pickled annotations.json) for calibration.
track_split_ann.py <stats dir> <out dir> <video name>..."""
import sys
from pathlib import Path
import pandas as pd
st, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
a = pd.read_pickle(st / "annotations.pkl"); v = pd.read_pickle(st / "videos.pkl")
for name in sys.argv[3:]:
    vid = int(v.loc[v.name == name, "id"].iloc[0])
    a[a.video_id == vid].to_pickle(out / f"{name}.pkl"); print(name, vid, (a.video_id == vid).sum())
