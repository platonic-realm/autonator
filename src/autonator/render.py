"""Rendering views for the agent and the web page: one plane of a region, contrast-stretched, with label
overlays, a scale bar and tick marks in absolute voxel coordinates (so prompts can be read off directly)."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

PALETTE = [(255, 0, 255), (0, 220, 255), (255, 200, 0), (0, 230, 0), (255, 60, 60), (120, 120, 255),
           (255, 140, 0), (200, 255, 120)]


def font(size=12, bold=False):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def stretch(a: np.ndarray, lo_pct=0.5, hi_pct=99.5) -> np.ndarray:
    """Per-view contrast stretch to 0..255 (EM and fluorescence are often low contrast)."""
    a = a.astype(np.float32)
    if a.ndim == 3:  # channels last: stretch each channel, show up to 3
        a = a[..., :3]
        out = np.stack([stretch(a[..., i], lo_pct, hi_pct) for i in range(a.shape[-1])], -1)
        return out if out.shape[-1] == 3 else np.repeat(out[..., :1], 3, -1)
    lo, hi = np.percentile(a, [lo_pct, hi_pct])
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)


def class_colors(classes: dict[str, int]) -> dict[int, tuple]:
    return {v: PALETTE[i % len(PALETTE)] for i, (_, v) in enumerate(sorted(classes.items(), key=lambda t: t[1]))}


def compose(img: np.ndarray, layers: list[tuple[np.ndarray, dict[int, tuple], str]], origin: tuple[int, int],
            axes: tuple[str, str], px_size: float, unit: str, title: str, target_px=900, raw_too=True,
            rgb=False, grid: int = 0) -> Image.Image:
    """img: 2D (or HxWx3 if rgb) plane; layers: (label plane, {value: colour}, "fill"|"outline").
    origin: absolute (row, col) of img[0, 0] in voxel coordinates along `axes`."""
    base = img if rgb else np.repeat(img[..., None], 3, -1)
    H, W = base.shape[:2]
    f, shrink = _factors(H, W, target_px)

    def scale(a, nearest):
        im = Image.fromarray(a)
        size = (int(W * f / shrink), int(H * f / shrink))
        return np.array(im.resize(size, Image.NEAREST if nearest else Image.BILINEAR))

    raw = scale(base, False)
    ov = raw.copy()
    for lab, colors, style in layers:
        L = scale(lab.astype(np.int32) if lab.dtype != np.int32 else lab, True)
        for v, c in colors.items():
            m = L == v
            if not m.any():
                continue
            if style == "outline":
                m = m & ~ndimage.binary_erosion(m)
                ov[m] = c
            else:
                ov[m] = (0.45 * ov[m] + 0.55 * np.array(c)).astype(np.uint8)
    panels = [raw, ov] if raw_too else [ov]
    M, gap = 40, 14
    h, w = raw.shape[:2]
    canvas = Image.new("RGB", (len(panels) * (w + gap) + M, h + M + 34), "white")
    for i, p in enumerate(panels):
        canvas.paste(Image.fromarray(p), (M + i * (w + gap), M))
    d = ImageDraw.Draw(canvas)
    fn = font(11)
    d.text((4, 4), title, fill="black", font=font(13, True))
    k = f / shrink  # display px per voxel
    step = _nice_step(max(H, W) / 8)
    for i in range(len(panels)):
        x0 = M + i * (w + gap)
        for v in range(int(np.ceil(origin[1] / step) * step), origin[1] + W + 1, step):
            X = x0 + (v - origin[1]) * k
            d.line([(X, M - 5), (X, M)], fill="black")
            d.text((X - 10, M - 18), str(v), fill="black", font=fn)
        if i == 0:
            for v in range(int(np.ceil(origin[0] / step) * step), origin[0] + H + 1, step):
                Y = M + (v - origin[0]) * k
                d.line([(M - 5, Y), (M, Y)], fill="black")
                d.text((2, Y - 6), str(v), fill="black", font=fn)
    if grid:  # labelled grid lines every `grid` voxels, for reading coordinates off the image
        gf = font(10)
        for i in range(len(panels)):
            x0 = M + i * (w + gap)
            for v in range(int(np.ceil(origin[1] / grid) * grid), origin[1] + W + 1, grid):
                X = x0 + (v - origin[1]) * k
                d.line([(X, M), (X, M + h)], fill=(255, 255, 0) if v % (5 * grid) == 0 else (120, 120, 0), width=1)
            for v in range(int(np.ceil(origin[0] / grid) * grid), origin[0] + H + 1, grid):
                Y = M + (v - origin[0]) * k
                d.line([(x0, Y), (x0 + w, Y)], fill=(255, 255, 0) if v % (5 * grid) == 0 else (120, 120, 0), width=1)
                d.text((x0 + 2, Y + 1), str(v), fill=(255, 255, 0), font=gf)
            for v in range(int(np.ceil(origin[1] / grid) * grid), origin[1] + W + 1, grid):
                d.text((x0 + (v - origin[1]) * k + 2, M + 2), str(v), fill=(255, 255, 0), font=gf)
    bar = _nice_step(max(W * px_size / 6, 1e-9), units=True)
    bl = bar / px_size * k
    d.rectangle([M, M + h + 8, M + bl, M + h + 12], fill="black")
    d.text((M + bl + 6, M + h + 4), f"{bar:g} {unit}", fill="black", font=fn)
    d.text((M + bl + 80, M + h + 4), f"rows = {axes[0]}, columns = {axes[1]}; ticks in voxels; "
                                     f"{'left raw, right overlay' if raw_too else 'overlay'}", fill="black", font=fn)
    return canvas


def _factors(H: int, W: int, target_px: int) -> tuple[int, float]:
    f = max(1, int(target_px // max(H, W))) if max(H, W) < target_px else 1
    shrink = max(H, W) / target_px if max(H, W) > 2 * target_px else 1.0
    return f, shrink


def panel_geometry(H: int, W: int, target_px: int = 900, panel: int = 1) -> tuple[float, float, float]:
    """Where compose() puts voxel (0, 0) of the region in a panel, and display px per voxel: (x0, y0, k)."""
    f, shrink = _factors(H, W, target_px)
    k = f / shrink
    w = int(W * f / shrink)
    M, gap = 40, 14
    return M + panel * (w + gap), M, k


def _nice_step(x: float, units=False) -> float:
    if x <= 0:
        return 1
    e = 10 ** np.floor(np.log10(x))
    for m in (1, 2, 5, 10):
        if m * e >= x:
            s = m * e
            return s if units else max(1, int(s))
    return 10 * e


def png(im: Image.Image) -> bytes:
    b = io.BytesIO()
    im.save(b, format="PNG", optimize=True)
    return b.getvalue()


def jpeg(im: Image.Image, q=88) -> bytes:
    b = io.BytesIO()
    im.convert("RGB").save(b, format="JPEG", quality=q)
    return b.getvalue()
