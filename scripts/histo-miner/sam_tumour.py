"""Turn the agent's prompts into tumour masks with SAM 2.1. sam_tumour.py <prompts json> <out dir>
prompts: [{"slide", "tumour_present", "objects": [{"box": [x0,y0,x1,y1], "pos": [[x,y],...], "neg": [[x,y],...]}]}]
Coordinates are percent of image width/height. Each object is segmented on a crop around its box (20% margin);
the result is clipped to the tissue mask. Output <out>/<slide>.npz with 'objects' (int map) and 'mask' (bool)."""
import json, sys
from pathlib import Path
import numpy as np
import torch
from sam2.sam2_image_predictor import SAM2ImagePredictor
from scipy import ndimage
from autonator_lab.histo_miner import data, tumseg

prompts = {p["slide"]: p for p in json.load(open(sys.argv[1]))}; out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
pred = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-large")
for name, path in data.slides():
    p = prompts.get(name)
    if p is None:
        continue
    img = tumseg.load(path); H, W = img.shape[:2]; tissue = tumseg.tissue_mask(img)
    objs = np.zeros((H, W), np.int32)
    for k, o in enumerate(p.get("objects", []) if p.get("tumour_present", True) else [], 1):
        x0, y0, x1, y1 = [v / 100 for v in o["box"]]
        x0, x1 = sorted((x0 * W, x1 * W)); y0, y1 = sorted((y0 * H, y1 * H))
        mx, my = 0.2 * (x1 - x0) + 20, 0.2 * (y1 - y0) + 20
        cx0, cy0 = int(max(0, x0 - mx)), int(max(0, y0 - my)); cx1, cy1 = int(min(W, x1 + mx)), int(min(H, y1 + my))
        if cx1 - cx0 < 8 or cy1 - cy0 < 8:
            continue
        crop = img[cy0:cy1, cx0:cx1]
        pts = [(x / 100 * W - cx0, y / 100 * H - cy0, 1) for x, y in o.get("pos", [])] + \
              [(x / 100 * W - cx0, y / 100 * H - cy0, 0) for x, y in o.get("neg", [])]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred.set_image(crop)
            m, sc, _ = pred.predict(point_coords=np.array([[a, b] for a, b, _ in pts]) if pts else None,
                                    point_labels=np.array([c for _, _, c in pts]) if pts else None,
                                    box=np.array([x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0]), multimask_output=False)
        mm = (m[0] > 0) & tissue[cy0:cy1, cx0:cx1]
        mm = ndimage.binary_opening(mm, iterations=2)
        cc, nc = ndimage.label(mm)
        if nc:
            sizes = ndimage.sum(np.ones_like(cc), cc, range(1, nc + 1))
            mm = np.isin(cc, [i + 1 for i, a in enumerate(sizes) if a >= 0.02 * sizes.max()])
        mm = ndimage.binary_fill_holes(mm) & tissue[cy0:cy1, cx0:cx1]
        region = objs[cy0:cy1, cx0:cx1]
        region[mm & (region == 0)] = k
    np.savez_compressed(out / f"{name}.npz", objects=objs, mask=objs > 0)
    print(name, "objects", objs.max(), f"tumour {100 * (objs > 0).mean():.1f}%", flush=True)
