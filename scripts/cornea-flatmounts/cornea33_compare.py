"""Compare the frozen shape-tool outlines of the 33 author-annotated eyes with the author's own outlines.
cornea33_compare.py <eyes json> <frozen dir> <out json>
Author's outline: the LabelMe polygon in example_fur_Arash (first channel file found) or the Dataset cornea mask.
Ours: the shape curve saved by shape_save ([row, col]). Scores: IoU, Dice, and boundary distance (mean and 95th
percentile, px) between the two outlines."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from autonator_lab import paths

CORNEA = paths.CORNEA_DATA


def polygon_mask(xy: list, shape: tuple[int, int]) -> np.ndarray:
    im = Image.new("L", (shape[1], shape[0]), 0)
    ImageDraw.Draw(im).polygon([tuple(map(float, p)) for p in xy], fill=1)
    return np.array(im) > 0


def author_mask(eye: dict, shape: tuple[int, int]) -> np.ndarray | None:
    ann = CORNEA / "example_fur_Arash" / "annotation"
    cands = [ann / (Path(img).stem + ".json") for img in eye["images"]] + sorted(ann.glob(f"{eye['eye']}_C*.json"))
    for j in cands:  # the author may have drawn on a channel the eye's image list lacks; same specimen, same outline
        if j.exists():
            pts = [p for s in json.load(open(j))["shapes"] for p in s["points"]]
            return polygon_mask(pts, shape)
    for split in ("train", "val"):
        for img in eye["images"]:
            m = CORNEA / "Dataset" / split / "cornea" / (Path(img).stem + ".png")
            if m.exists():
                a = np.asarray(Image.open(m))
                return (a[..., :3].max(-1) if a.ndim == 3 else a) > 127  # alpha is opaque everywhere
    return None


def boundary_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ea = a & ~ndimage.binary_erosion(a)
    eb = b & ~ndimage.binary_erosion(b)
    db = ndimage.distance_transform_edt(~eb)
    da = ndimage.distance_transform_edt(~ea)
    return np.concatenate([db[ea], da[eb]])


def main():
    eyes = json.load(open(sys.argv[1]))
    frozen, out = Path(sys.argv[2]), Path(sys.argv[3])
    rows = []
    for e in eyes:
        f = frozen / f"{e['eye']}.json"
        img = e["images"][0]
        a = np.asarray(Image.open(img)) if img.endswith(".png") else None
        if a is None:
            import tifffile
            shape = tifffile.TiffFile(img).series[0].shape[-2:]
        else:
            shape = a.shape[:2]
        ours = polygon_mask([(c, r) for r, c in json.load(open(f))["curve"]], shape)
        auth = author_mask(e, shape)
        if auth is None:
            rows.append({"eye": e["eye"], "error": "no author outline"})
            continue
        inter, union = (ours & auth).sum(), (ours | auth).sum()
        d = boundary_dist(ours, auth)
        rows.append({"eye": e["eye"], "folder": e["folder"], "iou": round(float(inter / union), 4),
                     "dice": round(float(2 * inter / (ours.sum() + auth.sum())), 4),
                     "boundary_mean_px": round(float(d.mean()), 1), "boundary_p95_px": round(float(np.percentile(d, 95)), 1),
                     "area_ratio": round(float(ours.sum() / auth.sum()), 3)})
        print(rows[-1], flush=True)
    ok = [r for r in rows if "iou" in r]
    summary = {k: round(float(np.mean([r[k] for r in ok])), 4) for k in ("iou", "dice", "boundary_mean_px", "boundary_p95_px")}
    summary["median_iou"] = round(float(np.median([r["iou"] for r in ok])), 4)
    json.dump({"summary": summary, "eyes": rows}, open(out, "w"), indent=1)
    print(summary)


if __name__ == "__main__":
    main()
