"""End-to-end fine-tuning on the agent's labels, for structures frozen SAM features cannot resolve.

Two models, both predicting a class per pixel on a plane from the plane and its neighbours (2.5D):
  "sam_lora": SAM 2.1 image encoder with LoRA adapters in its attention layers (the only trained encoder
              weights), its stride-4/8 features, plus a full-resolution branch on the raw planes, and a small head.
  "unet":     a small 2.5D U-Net trained from scratch (reference; fast).
Training samples 256 x 256 tiles on the fly from labelled stacks, with flips, 90-degree rotations, contrast and
noise augmentation; loss = cross-entropy + soft Dice, only where `valid`.
"""
from __future__ import annotations

import math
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


# ---------------------------------------------------------------- models
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.a = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.a.t() @ self.b.t()) * self.scale


class RawBranch(nn.Sequential):
    def __init__(self, c_in, w=32):
        super().__init__(nn.Conv2d(c_in, w, 3, padding=1), nn.GELU(),
                         nn.Conv2d(w, w, 3, padding=2, dilation=2), nn.GELU(),
                         nn.Conv2d(w, w, 3, padding=4, dilation=4), nn.GELU())


class SamLora(nn.Module):
    def __init__(self, n_out: int, n_ctx: int, r: int = 16):
        super().__init__()
        import copy
        sam, _ = models.load("sam2")
        self.enc = copy.deepcopy(sam.vision_encoder).float()
        for p in self.enc.parameters():
            p.requires_grad = False
        n = 0
        for name, mod in list(self.enc.named_modules()):
            for cname, child in list(mod.named_children()):
                if isinstance(child, nn.Linear) and ("attn" in name or "attention" in name) and cname in ("qkv", "proj", "q_proj", "k_proj", "v_proj", "o_proj"):
                    setattr(mod, cname, LoRALinear(child, r))
                    n += 1
        self.n_lora = n
        self.raw = RawBranch(n_ctx)
        self.head = nn.Sequential(nn.Conv2d(256 + 256 + 32, 96, 1), nn.GELU(),
                                  nn.Conv2d(96, 96, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(96, n_out, 1))
        self.n_ctx = n_ctx

    def forward(self, ctx):  # ctx: B x D x 256 x 256 in [-1, 1]; centre plane is the middle channel
        c = ctx[:, ctx.shape[1] // 2:ctx.shape[1] // 2 + 1]
        big = F.interpolate((c + 1) / 2, size=1024, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
        big = (big - MEAN.to(big.device)) / STD.to(big.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fpn = self.enc(big, return_dict=True).fpn_hidden_states
        f0 = fpn[0].float()
        f1 = F.interpolate(fpn[1].float(), size=f0.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(torch.cat([f0, f1, self.raw(ctx)], 1))


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.GELU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.GELU())


class UNet(nn.Module):
    def __init__(self, n_out: int, n_ctx: int, w: int = 32):
        super().__init__()
        ch = [w, 2 * w, 4 * w, 8 * w]
        self.down = nn.ModuleList([_block(n_ctx, ch[0])] + [_block(ch[i], ch[i + 1]) for i in range(3)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in range(3)])
        self.dec = nn.ModuleList([_block(2 * ch[i], ch[i]) for i in range(3)])
        self.out = nn.Conv2d(ch[0], n_out, 1)
        self.n_ctx = n_ctx

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for i in (2, 1, 0):
            x = self.dec[i](torch.cat([self.up[i](x), skips[i]], 1))
        return self.out(x)


# ---------------------------------------------------------------- data
class Stacks:
    """Labelled training stacks: planes along the first axis. image uint8 (contrast-stretched), target int64
    (0 background, k class), valid bool. Tiles are drawn around labelled pixels most of the time."""

    def __init__(self, items: list[tuple[np.ndarray, np.ndarray, np.ndarray]], d: int, rng, p_labelled: float = 0.85):
        self.items, self.d, self.rng, self.p_labelled = items, d, rng, p_labelled
        self.planes = [(k, i) for k, (img, tgt, val) in enumerate(items) for i in range(len(img)) if (tgt[i] > 0).sum() > 50]

    def sample(self, n):
        X, Y = [], []
        for _ in range(n):
            k, i = self.planes[self.rng.integers(len(self.planes))]
            img, tgt, val = self.items[k]
            H, W = img.shape[1:]
            ctx = np.stack([img[min(max(j, 0), len(img) - 1)] for j in range(i - self.d, i + self.d + 1)])
            t = np.where(val[i], tgt[i], -100)
            if H < TILE or W < TILE:
                py, px = max(0, TILE - H), max(0, TILE - W)
                ctx = np.pad(ctx, ((0, 0), (0, py), (0, px)), mode="reflect")
                t = np.pad(t, ((0, py), (0, px)), constant_values=-100)
                H, W = t.shape
            ys, xs = np.nonzero(t > 0)
            if len(ys) and self.rng.random() < self.p_labelled:
                c = self.rng.integers(len(ys))
                y0 = int(np.clip(ys[c] - self.rng.integers(TILE), 0, H - TILE))
                x0 = int(np.clip(xs[c] - self.rng.integers(TILE), 0, W - TILE))
            else:
                y0, x0 = int(self.rng.integers(H - TILE + 1)), int(self.rng.integers(W - TILE + 1))
            c_, t_ = ctx[:, y0:y0 + TILE, x0:x0 + TILE], t[y0:y0 + TILE, x0:x0 + TILE]
            r = int(self.rng.integers(4))
            c_, t_ = np.rot90(c_, r, (1, 2)), np.rot90(t_, r)
            if self.rng.random() < 0.5:
                c_, t_ = c_[:, :, ::-1], t_[:, ::-1]
            if self.rng.random() < 0.5:
                c_ = c_[::-1]
            X.append(np.ascontiguousarray(c_))
            Y.append(np.ascontiguousarray(t_))
        x = torch.from_numpy(np.stack(X)).float().div(127.5).sub(1)
        g = torch.empty(n, 1, 1, 1).uniform_(0.7, 1.4)  # contrast
        x = (x * g + torch.empty(n, 1, 1, 1).uniform_(-0.15, 0.15) + 0.05 * torch.randn_like(x)).clamp(-1.5, 1.5)
        return x, torch.from_numpy(np.stack(Y)).long()


# ---------------------------------------------------------------- training and prediction
def train(items, n_classes: int, kind: str = "sam_lora", d: int = 2, steps: int = 4000, batch: int = 4,
          lr: float | None = None, log=None, seed: int = 0, p_labelled: float = 0.85):
    dev = models.device()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    data = Stacks(items, d, rng, p_labelled)
    model = (SamLora(n_classes, 2 * d + 1) if kind == "sam_lora" else UNet(n_classes, 2 * d + 1)).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    lr = lr or (3e-4 if kind == "sam_lora" else 1e-3)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    counts = np.zeros(n_classes)
    for img, tgt, val in items:
        counts += np.bincount(tgt[val].ravel(), minlength=n_classes)[:n_classes]
    w = torch.tensor((counts.sum() / np.maximum(counts, 1)) ** 0.5, dtype=torch.float32, device=dev)
    w = w / w.mean()
    rec = {"kind": kind, "steps": steps, "planes": len(data.planes), "trainable": sum(p.numel() for p in params),
           "loss": [], "lora_layers": getattr(model, "n_lora", 0)}
    t0 = time.time()
    model.train()
    for s in range(steps):
        x, y = data.sample(batch)
        x, y = x.to(dev), y.to(dev)
        with models.GPU:
            logits = model(x)
            loss = F.cross_entropy(logits, y, weight=w, ignore_index=-100)
            pr, ok = torch.softmax(logits, 1), (y >= 0).float()
            for k in range(1, n_classes):
                g, pk = (y == k).float() * ok, pr[:, k] * ok
                loss = loss + 1 - (2 * (pk * g).sum() + 1) / (pk.sum() + g.sum() + 1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
        if s % 200 == 0 or s == steps - 1:
            rec["loss"].append([s, round(float(loss.detach()), 4)])
            if log:
                log(s, rec)
    rec["seconds"] = round(time.time() - t0, 1)
    model.eval()
    return model, rec


@torch.inference_mode()
def predict(model, stack: np.ndarray, i: int) -> np.ndarray:
    """stack: planes along axis 0 (uint8, contrast-stretched); predicts plane i. Returns n_classes x H x W."""
    d = model.n_ctx // 2
    ctx = np.stack([stack[min(max(j, 0), len(stack) - 1)] for j in range(i - d, i + d + 1)])
    _, H, W = ctx.shape
    ph, pw = max(H, TILE), max(W, TILE)
    cp = np.pad(ctx, ((0, 0), (0, ph - H), (0, pw - W)), mode="reflect")
    step = TILE * 3 // 4
    ys = sorted(set(list(range(0, ph - TILE + 1, step)) + [ph - TILE]))
    xs = sorted(set(list(range(0, pw - TILE + 1, step)) + [pw - TILE]))
    win = np.outer(np.hanning(TILE) + 1e-3, np.hanning(TILE) + 1e-3).astype(np.float32)
    acc, wsum = None, np.zeros((ph, pw), np.float32)
    dev = models.device()
    coords = [(y, x) for y in ys for x in xs]
    for b in range(0, len(coords), 8):
        cc = coords[b:b + 8]
        x = torch.from_numpy(np.stack([cp[:, y:y + TILE, x:x + TILE] for y, x in cc])).float().div(127.5).sub(1).to(dev)
        with models.GPU:
            p = torch.softmax(model(x), 1).float().cpu().numpy()
        if acc is None:
            acc = np.zeros((p.shape[1], ph, pw), np.float32)
        for (y, x_), pk in zip(cc, p):
            acc[:, y:y + TILE, x_:x_ + TILE] += pk * win
            wsum[y:y + TILE, x_:x_ + TILE] += win
    return (acc / wsum)[:, :H, :W]


def save(model, path, meta):
    state = {k: v for k, v in model.state_dict().items() if not (k.startswith("enc.") and "lora" not in k
                                                                 and not k.endswith((".a", ".b")))}
    tmp = Path(f"{path}.tmp")  # renamed when complete: toolsets hash the weights
    torch.save({"kind": "sam_lora" if isinstance(model, SamLora) else "unet", "n_out": _n_out(model),
                "n_ctx": model.n_ctx, "state": state, "meta": meta}, tmp)
    os.replace(tmp, path)


def _n_out(model):
    return model.head[-1].out_channels if isinstance(model, SamLora) else model.out.out_channels


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = SamLora(ck["n_out"], ck["n_ctx"]) if ck["kind"] == "sam_lora" else UNet(ck["n_out"], ck["n_ctx"])
    model.load_state_dict(ck["state"], strict=False)
    return model.to(models.device()).eval(), ck["meta"]
