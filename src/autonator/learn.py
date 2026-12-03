"""Fine-tuning on the agent's labels: a small per-pixel head trained on frozen SAM 2.1 high-resolution features.

Why a head and not SAM's mask decoder: the decoder produces one blob per prompt, which suits organelles and
nuclei but not thin structures (membranes, filaments) or dense per-pixel classes. The head sees SAM's stride-4
and stride-8 feature maps (upsampled to the input resolution) plus the raw intensity and predicts a class per
pixel. Tiles of 256 x 256 pixels are upscaled to SAM's 1024 input, so stride-4 features are at native resolution.

Loss is computed only where labels are trustworthy: `valid` masks (e.g. near labelled structures, since an
example box may contain unlabelled objects); the ignore value is excluded as well.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from autonator import models

TILE = 256
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Head(nn.Module):
    """SAM features (513 channels) plus, optionally, a full-resolution branch on the raw planes (the plane and
    its neighbours, n_ctx channels) that sharpens thin structures SAM's stride-4 features blur."""

    def __init__(self, n_out: int, c_in: int = 256 + 256 + 1, width: int = 64, n_ctx: int = 0):
        super().__init__()
        self.n_ctx = n_ctx
        self.raw = nn.Sequential(
            nn.Conv2d(n_ctx, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=4, dilation=4), nn.GELU()) if n_ctx else None
        self.net = nn.Sequential(
            nn.Conv2d(c_in + (32 if n_ctx else 0), width, 1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, n_out, 1))

    def forward(self, x, ctx=None):
        if self.raw is not None:
            x = torch.cat([x, self.raw(ctx)], 1)
        return self.net(x)


@torch.inference_mode()
def features(tiles: np.ndarray) -> torch.Tensor:
    """tiles: N x 256 x 256 uint8 (contrast-stretched). Returns N x 513 x 256 x 256 float16 on the GPU:
    SAM 2.1 FPN levels 0 and 1 (level 1 upsampled) and the raw intensity."""
    model, _ = models.load("sam2")
    dev = models.device()
    out = []
    with models.GPU:
        for i in range(0, len(tiles), 4):
            x = torch.from_numpy(tiles[i:i + 4]).float().div(255).unsqueeze(1).to(dev)
            big = F.interpolate(x.repeat(1, 3, 1, 1), size=1024, mode="bilinear", align_corners=False)
            big = (big - MEAN.to(dev)) / STD.to(dev)
            fpn = model.vision_encoder(big, return_dict=True).fpn_hidden_states
            f0 = fpn[0]                                                     # stride 4 -> 256 x 256
            f1 = F.interpolate(fpn[1], size=f0.shape[-2:], mode="bilinear", align_corners=False)
            out.append(torch.cat([f0, f1, x * 2 - 1], 1).half())
    return torch.cat(out)


def train(tiles: np.ndarray, targets: np.ndarray, valid: np.ndarray, n_classes: int, steps: int = 1500,
          val_frac: float = 0.15, log=None, context: np.ndarray | None = None, dice: bool = False,
          width: int = 64) -> tuple[Head, dict]:
    """tiles N x 256 x 256 uint8; targets N x 256 x 256 int (0 background, 1..n_classes-1 classes);
    valid N x 256 x 256 bool; context: optional N x D x 256 x 256 uint8 raw planes (the plane and its
    neighbours) for the full-resolution branch; dice adds a soft Dice term per class. Returns the trained head
    and a training record."""
    dev = models.device()
    rng = np.random.default_rng(0)
    order = rng.permutation(len(tiles))
    nv = max(1, int(round(val_frac * len(tiles)))) if len(tiles) > 4 else 0
    vi, ti = order[:nv], order[nv:]
    feats = features(tiles)
    y = torch.from_numpy(np.where(valid, targets, -100).astype(np.int64)).to(dev)
    counts = np.bincount(targets[valid].ravel(), minlength=n_classes).astype(float)
    w = torch.tensor((counts.sum() / np.maximum(counts, 1)) ** 0.5, dtype=torch.float32, device=dev)
    w = w / w.mean()
    ctx = torch.from_numpy(context).half().div(127.5).sub(1).to(dev) if context is not None else None
    head = Head(n_classes, width=width, n_ctx=context.shape[1] if context is not None else 0).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    rec = {"train_loss": [], "val_loss": [], "tiles": len(tiles), "val_tiles": int(nv), "class_pixels": counts.tolist()}
    t0 = time.time()
    for s in range(steps):
        b = rng.choice(ti, size=min(8, len(ti)), replace=False)
        x, t = feats[b].float(), y[b]
        c = ctx[b].float() if ctx is not None else None
        for d in (-1, -2):  # flips: no preferred direction
            if rng.random() < 0.5:
                x, t = x.flip(d), t.flip(d)
                c = c.flip(d) if c is not None else None
        with models.GPU:
            logits = head(x, c)
            loss = F.cross_entropy(logits, t, weight=w, ignore_index=-100)
            if dice:
                pr = torch.softmax(logits, 1)
                ok = (t >= 0).float()
                for k in range(1, n_classes):
                    g = (t == k).float() * ok
                    pk = pr[:, k] * ok
                    loss = loss + 1 - (2 * (pk * g).sum() + 1) / (pk.sum() + g.sum() + 1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if s % 100 == 0 or s == steps - 1:
            rec["train_loss"].append([s, float(loss)])
            if nv:
                with torch.no_grad(), models.GPU:
                    vl = float(np.mean([F.cross_entropy(head(feats[[j]].float(), ctx[[j]].float() if ctx is not None else None),
                                                        y[[j]], weight=w, ignore_index=-100).item() for j in vi]))
                rec["val_loss"].append([s, vl])
            if log:
                log(s, rec)
    rec["seconds"] = round(time.time() - t0, 1)
    del feats
    torch.cuda.empty_cache()
    return head.eval(), rec


@torch.inference_mode()
def predict(head: Head, plane: np.ndarray, context: np.ndarray | None = None) -> np.ndarray:
    """plane: H x W uint8 (contrast-stretched), any size; context: D x H x W raw planes if the head has a raw
    branch. Returns n_classes x H x W probabilities, from overlapping 256-pixel tiles (centre-weighted)."""
    H, W = plane.shape
    ph, pw = max(H, TILE), max(W, TILE)
    pad = np.pad(plane, ((0, ph - H), (0, pw - W)), mode="reflect")
    step = TILE * 3 // 4
    ys = sorted(set(list(range(0, ph - TILE + 1, step)) + [ph - TILE]))
    xs = sorted(set(list(range(0, pw - TILE + 1, step)) + [pw - TILE]))
    tiles = np.stack([pad[y:y + TILE, x:x + TILE] for y in ys for x in xs])
    f = features(tiles)
    if head.n_ctx:
        cp = np.pad(context, ((0, 0), (0, ph - H), (0, pw - W)), mode="reflect")
        cts = torch.from_numpy(np.stack([cp[:, y:y + TILE, x:x + TILE] for y in ys for x in xs])).float().div(127.5).sub(1).to(f.device)
    win = torch.from_numpy(np.outer(np.hanning(TILE) + 1e-3, np.hanning(TILE) + 1e-3)).float()
    acc, wsum = None, np.zeros((ph, pw), np.float32)
    k = 0
    for y in ys:
        for x in xs:
            with models.GPU:
                p = torch.softmax(head(f[[k]].float(), cts[[k]] if head.n_ctx else None), 1)[0].cpu() * win
            if acc is None:
                acc = np.zeros((p.shape[0], ph, pw), np.float32)
            acc[:, y:y + TILE, x:x + TILE] += p.numpy()
            wsum[y:y + TILE, x:x + TILE] += win.numpy()
            k += 1
    return (acc / wsum)[:, :H, :W]


def save(head: Head, path, meta: dict):
    # written aside and renamed: toolsets hash the weights, and must never see half a file
    tmp = Path(f"{path}.tmp")
    torch.save({"state": head.state_dict(), "n_out": head.net[-1].out_channels, "n_ctx": head.n_ctx,
                "width": head.net[0].out_channels, "meta": meta}, tmp)
    os.replace(tmp, path)


def load(path) -> tuple[Head, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    head = Head(ck["n_out"], width=ck.get("width", 64), n_ctx=ck.get("n_ctx", 0))
    head.load_state_dict(ck["state"])
    return head.to(models.device()).eval(), ck["meta"]
