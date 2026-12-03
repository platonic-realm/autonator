"""CellViT++ SAM-H on whole NucSeg regions: nucleus instances only (its class outputs are not used).

Regions are brought to ~0.25 um/px (20x regions upscaled x2), processed in 1024 px windows (stride 768),
and each nucleus is kept from the window where its centroid is farthest from the border.
"""
from __future__ import annotations

import sys

import numpy as np
import torch
from skimage.transform import resize

from autonator_lab import paths

CV = paths.CELLVIT_REPO
sys.path.insert(0, str(CV))
from cellvit.models.cell_segmentation.cellvit_sam import CellViTSAM  # noqa: E402
from cellvit.models.cell_segmentation.postprocessing import DetectionCellPostProcessor  # noqa: E402
from cellvit.utils.tools import unflatten_dict  # noqa: E402

WIN, STRIDE = 1024, 768


class CellViT:
    def __init__(self, device="cuda"):
        ck = torch.load(CV / "checkpoints/Checkpoints/SAM/CellViT-SAM-H-x40-AMP.pth", map_location="cpu", weights_only=False)
        conf = unflatten_dict(ck["config"], ".")
        self.model = CellViTSAM(model_path=None, num_nuclei_classes=conf["data"]["num_nuclei_classes"],
                                num_tissue_classes=conf["data"]["num_tissue_classes"], vit_structure="SAM-H",
                                regression_loss=conf["model"].get("regression_loss", False))
        print(self.model.load_state_dict(ck["model_state_dict"]))
        self.model.to(device).eval()
        self.post = DetectionCellPostProcessor(nr_types=6, magnification=40)

    @torch.no_grad()
    def window(self, img: np.ndarray):
        x = torch.from_numpy(img).float().div(255).sub(0.5).div(0.5).permute(2, 0, 1)[None].cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            p = self.model(x)
        p = {k: v.float() for k, v in p.items()}
        p["nuclei_binary_map"] = torch.softmax(p["nuclei_binary_map"], 1).permute(0, 2, 3, 1)
        p["nuclei_type_map"] = torch.softmax(p["nuclei_type_map"], 1).permute(0, 2, 3, 1)
        p["hv_map"] = p["hv_map"].permute(0, 2, 3, 1)
        inst, cells = self.post.post_process_batch(p)
        return inst[0].numpy().astype(np.int32), [(k, np.asarray(c["centroid"], float)) for k, c in cells[0].items()]

    def region(self, img: np.ndarray) -> np.ndarray:
        """img: H x W x 3 at ~0.25 um/px. Returns an instance label map (H x W)."""
        H, W = img.shape[:2]
        ph, pw = max(WIN, H), max(WIN, W)
        ph = ph if ph == WIN else WIN + int(np.ceil((ph - WIN) / STRIDE)) * STRIDE
        pw = pw if pw == WIN else WIN + int(np.ceil((pw - WIN) / STRIDE)) * STRIDE
        padded = np.pad(img, ((0, ph - H), (0, pw - W), (0, 0)), mode="reflect")
        cand, wins = [], {}
        for y0 in range(0, ph - WIN + 1, STRIDE):
            for x0 in range(0, pw - WIN + 1, STRIDE):
                inst, cells = self.window(padded[y0:y0 + WIN, x0:x0 + WIN])
                wins[(y0, x0)] = inst
                for lid, (cx, cy) in cells:  # postprocessor centroid is (x, y)
                    if y0 + cy >= H or x0 + cx >= W:
                        continue
                    d = min(cy if y0 > 0 else 1e9, WIN - cy if y0 + WIN < ph else 1e9,
                            cx if x0 > 0 else 1e9, WIN - cx if x0 + WIN < pw else 1e9)
                    cand.append((d, y0, x0, lid))
        lab = np.zeros((ph, pw), np.int32)
        cand.sort(key=lambda t: -t[0])
        n = 0
        for d, y0, x0, lid in cand:
            m = wins[(y0, x0)] == lid
            sub = lab[y0:y0 + WIN, x0:x0 + WIN]
            area = m.sum()
            if area == 0 or (sub[m] > 0).sum() > 0.3 * area:
                continue
            n += 1
            sub[m & (sub == 0)] = n
        return lab[:H, :W]


def to_native(lab: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if lab.shape == shape:
        return lab
    return resize(lab, shape, order=0, preserve_range=True, anti_aliasing=False).astype(np.int32)
