"""Assemble the agent's tracking annotations in the dataset's format: one annotations.json (COCO-video: info,
categories, videos, images, annotations with the same fields as the original) over the given videos, frames 1-234,
plus per video ctc_files/ (man_trackNNN.tif with real nucleus outlines, man_track.txt) and motm_NNN.csv, copied
from the linker output. track_assemble.py <linked dir> <out dir> <video>..."""
import json, shutil, sys
from pathlib import Path
import pandas as pd
lk, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
videos, images, anns = [], [], []
img_id, ann_id = 1, 1
for vid, v in enumerate(sys.argv[3:], 1):
    r = pd.DataFrame(json.load(open(lk / v / "annotation_rows.json")))
    videos.append(dict(id=vid, name=v, cells=int(r.cell_id.max()) if len(r) else 0, dose=None))
    div = {}
    for c, g in r.dropna(subset=["parent_label"]).groupby("parent_label"):
        f = int(g.time_step.min()); div.setdefault(f, []).append({str(int(c)): sorted(int(x) for x in g.cell_id.unique())})
    for f in range(1, 235):
        g = r[r.time_step == f]
        images.append(dict(id=img_id, video_id=vid, frame_id=f, width=1024, height=1024, file_name=f"{v}/images/{f:03d}.tif",
                           num_annotations=len(g), cells_alive=int((g.category_id == 1).sum()), dead_cells=int((g.category_id == 2).sum()),
                           divisions=div.get(f) or None))
        for a in g.itertuples():
            anns.append(dict(id=ann_id, image_id=img_id, video_id=vid, cell_id=int(a.cell_id),
                             parent_label=None if pd.isna(a.parent_label) else int(a.parent_label), category_id=int(a.category_id),
                             first_frame=int(a.first_frame), centroid=[round(x, 4) for x in a.centroid], bbox=[round(x, 4) for x in a.bbox],
                             area=int(a.area), iscrowd=0, time_of_death=None if pd.isna(a.time_of_death) else int(a.time_of_death),
                             time_of_division=None if pd.isna(a.time_of_division) else int(a.time_of_division), time_step=f))
            ann_id += 1
        img_id += 1
    (out / v).mkdir(exist_ok=True)
    shutil.copytree(lk / v / "ctc_files", out / v / "ctc_files", dirs_exist_ok=True)
    shutil.copy(lk / v / f"motm_{v}.csv", out / v / f"motm_{v}.csv")
    print(v, len(r), "annotations", flush=True)
info = dict(description="Cancer Cells Proliferation Behavior - agent annotation (autonator)", version="agent-1.0", year=2026,
            author="autonator agent", contributor="Bozek Lab", image_shape=[1024, 1024],
            notes="Nuclei from Cellpose-SAM outlines, tracks linked and every division reviewed by eye; divisions and deaths by "
                  "the literature definitions (docs/datasets/transienttrack/convention.md). Frames 1-234. area = nucleus outline area.")
json.dump(dict(info=info, categories=[dict(id=1, name="living_cell", supercategory="cell"), dict(id=2, name="dead_cell", supercategory="cell")],
               videos=videos, images=images, annotations=anns), open(out / "annotations.json", "w"))
print("annotations.json", len(images), "images", len(anns), "annotations")
