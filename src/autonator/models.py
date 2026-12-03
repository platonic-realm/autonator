"""Segmentation backends: SAM 2.1 (image and video/stack propagation) and SAM 3 (text prompts) through
transformers, Cellpose-SAM for cell and nucleus instances, plus classic filters. Models load on first use and stay
on the GPU.

torch, transformers and cellpose are imported only when a model is first used, so the server (and its tests)
run without them for everything that needs no model. Model ids can be changed with environment variables, e.g.
to point at a local copy on a node without internet access.
"""
from __future__ import annotations

import os
import threading

import numpy as np

GPU = threading.Lock()  # one model call at a time
_cache: dict[str, object] = {}
SAM2_ID = os.environ.get("AUTONATOR_SAM2_MODEL", "facebook/sam2.1-hiera-large")
SAM3_ID = os.environ.get("AUTONATOR_SAM3_MODEL", "facebook/sam3")


def _torch():
    import torch
    return torch


def device() -> str:
    return "cuda" if _torch().cuda.is_available() else "cpu"


def load(kind: str):
    """(model, processor) for "sam2", "sam2video" or "sam3"; ("cellpose", None) for Cellpose-SAM."""
    if kind not in _cache:
        if kind == "cellpose":
            from cellpose import models as cellpose_models
            _cache[kind] = (cellpose_models.CellposeModel(gpu=device() == "cuda"), None)
            return _cache[kind]
        import transformers as t
        torch = _torch()
        if kind == "sam2":
            _cache[kind] = (t.Sam2Model.from_pretrained(SAM2_ID).to(device()).eval(),
                            t.Sam2Processor.from_pretrained(SAM2_ID))
        elif kind == "sam2video":
            _cache[kind] = (t.Sam2VideoModel.from_pretrained(SAM2_ID).to(device(), dtype=torch.bfloat16).eval(),
                            t.Sam2VideoProcessor.from_pretrained(SAM2_ID))
        elif kind == "sam3":
            _cache[kind] = (t.Sam3Model.from_pretrained(SAM3_ID).to(device()).eval(),
                            t.Sam3Processor.from_pretrained(SAM3_ID))
        else:
            raise ValueError(kind)
    return _cache[kind]


def _rgb(img: np.ndarray) -> np.ndarray:
    return np.repeat(img[..., None], 3, -1) if img.ndim == 2 else img[..., :3]


def sam2_image(img: np.ndarray, points: list[list[float]] | None, labels: list[int] | None,
               box: list[float] | None, multimask: bool = True) -> list[tuple[np.ndarray, float]]:
    """img: HxW uint8 (contrast-stretched) or HxWx3. points [[x, y]] in img pixels, labels 1/0, box [x0,y0,x1,y1].
    Returns masks with SAM's predicted IoU, best first."""
    torch = _torch()
    model, proc = load("sam2")
    kw = {}
    if points:
        kw["input_points"] = [[[list(map(float, p)) for p in points]]]
        kw["input_labels"] = [[[int(v) for v in labels]]]
    if box:
        kw["input_boxes"] = [[list(map(float, box))]]
    with GPU, torch.inference_mode():
        inputs = proc(images=_rgb(img), return_tensors="pt", **kw).to(device())
        out = model(**inputs, multimask_output=multimask)
        masks = proc.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0][0]
        scores = out.iou_scores[0, 0].float().cpu().numpy()
    res = [(masks[i].numpy().astype(bool), float(scores[i])) for i in range(masks.shape[0])]
    return sorted(res, key=lambda t: -t[1])


def sam2_propagate(frames: np.ndarray, prompts: dict[int, dict], reverse_too: bool = True) -> np.ndarray:
    """frames: N x H x W uint8 (a stack of planes). prompts: {frame: {"points", "labels", "box", "mask"}} for one
    object. Returns N x H x W bool masks, propagated forward (and backward) from the prompted frames."""
    torch = _torch()
    model, proc = load("sam2video")
    video = [_rgb(f) for f in frames]
    out = np.zeros(frames.shape, bool)
    with GPU, torch.inference_mode():
        sess = proc.init_video_session(video=video, inference_device=device(), dtype=torch.bfloat16)
        for fi, p in sorted(prompts.items()):
            kw = {}
            if p.get("mask") is not None:
                kw["input_masks"] = p["mask"].astype(np.float32)
            else:
                if p.get("points"):
                    kw["input_points"] = [[[list(map(float, q)) for q in p["points"]]]]
                    kw["input_labels"] = [[[int(v) for v in p["labels"]]]]
                if p.get("box"):
                    kw["input_boxes"] = [[list(map(float, p["box"]))]]
            proc.add_inputs_to_inference_session(inference_session=sess, frame_idx=int(fi), obj_ids=1, **kw)
        for rev in ([False, True] if reverse_too else [False]):
            for o in model.propagate_in_video_iterator(sess, reverse=rev):
                m = proc.post_process_masks([o.pred_masks], original_sizes=[frames.shape[1:]], binarize=True)[0]
                out[o.frame_idx] |= m[0, 0].cpu().numpy().astype(bool)
    return out


def sam3_text(img: np.ndarray, text: str, threshold=0.5) -> list[tuple[np.ndarray, float]]:
    """Every instance of a concept described by a short noun phrase. Needs access to the gated facebook/sam3."""
    torch = _torch()
    model, proc = load("sam3")
    with GPU, torch.inference_mode():
        inputs = proc(images=_rgb(img), text=text, return_tensors="pt").to(device())
        out = model(**inputs)
        res = proc.post_process_instance_segmentation(out, threshold=threshold, mask_threshold=0.5,
                                                     target_sizes=inputs.get("original_sizes").tolist())[0]
        return [(m.cpu().numpy().astype(bool), float(s)) for m, s in zip(res["masks"], res["scores"])]


def cellpose_instances(img: np.ndarray, diameter: float | None = None) -> np.ndarray:
    """Cellpose-SAM instance labels (0 background, 1..n objects) for a 2D plane, HxW or HxWx3 uint8."""
    model, _ = load("cellpose")
    with GPU:
        masks, _, _ = model.eval(img, diameter=diameter)
    return np.asarray(masks, np.int32)


def ridges(img: np.ndarray, sigma_px: float, dark: bool = True, smooth_px: float = 1.5) -> np.ndarray:
    """Ridge (thin line) response, 0..1: membranes, filaments, boundaries. dark=True for dark lines.
    smooth_px: Gaussian denoising before the filter (EM grain)."""
    from scipy.ndimage import gaussian_filter
    from skimage.filters import sato
    a = gaussian_filter(img.astype(np.float32), smooth_px) if smooth_px > 0 else img.astype(np.float32)
    r = sato(a, sigmas=[sigma_px], black_ridges=dark)
    hi = np.percentile(r, 99.9)
    return np.clip(r / max(hi, 1e-6), 0, 1)
