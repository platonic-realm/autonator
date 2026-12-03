"""Time-lapse: segmented video (MP4; animated GIF when OpenCV is not installed), mask frames, trajectories and a
lineage tree. Labels are object ids that stay the same across frames (track ids). Divisions come from a track
table in the Cell Tracking Challenge format ("id first_frame last_frame parent" per line) when one is given;
without it every track is drawn without a parent."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from autonator import render
from autonator.preview import draw
from autonator.preview.sources import Item


def read_track_table(path: Path) -> dict[int, tuple[int, int, int]]:
    """{track id: (first frame, last frame, parent id or 0)} from a CTC man_track.txt / res_track.txt file."""
    table = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            track, first, last, parent = map(int, line.split()[:4])
            table[track] = (first, last, parent)
    return table


def tracks_from_labels(centroids: dict[int, list]) -> dict[int, tuple[int, int, int]]:
    return {track: (pts[0][0], pts[-1][0], 0) for track, pts in centroids.items()}


def render_item(item: Item, out: Path, seed: int, tracks: dict | None = None, target: int = 720,
                fps: int = 6) -> list[str]:
    d = out / item.name
    d.mkdir(parents=True, exist_ok=True)
    T, Y, X = (int(n) for n in item.labels.shape)
    picks = sorted({0, T // 2, T - 1})
    limits = draw.contrast_limits(np.stack([np.asarray(item.image[t]) for t in picks]), item.channels_last)
    colours = draw.label_colours(np.stack([np.asarray(item.labels[t]) for t in picks]), None, seed)
    scale = draw.fit(Y, X, target)

    centroids: dict[int, list] = {}  # track id -> [(frame, row, col)]
    frames = []
    for t in range(T):
        lab = np.asarray(item.labels[t]).astype(np.int64)
        rgb = draw.to_rgb(np.asarray(item.image[t]), limits)
        ids = [int(v) for v in np.unique(lab) if v]
        for track, (r, c) in zip(ids, ndimage.center_of_mass(lab > 0, lab, ids)):
            centroids.setdefault(track, []).append((t, float(r), float(c)))
        raw, small = draw.resized(rgb, lab, scale)
        frame = Image.fromarray(draw.overlay(raw, small, colours))
        pen = ImageDraw.Draw(frame)
        for track in ids:
            _, r, c = centroids[track][-1]
            pen.text((c * scale - 6, r * scale - 7), str(track), fill=draw.colour_of(colours, track),
                     font=render.font(12, True), stroke_width=1, stroke_fill=(0, 0, 0))
        frames.append(draw.caption(frame, f"{item.name}  frame {t + 1} / {T}"))
    tracks = tracks or tracks_from_labels(centroids)

    files = [f"{item.name}/{write_video(frames, d / 'segmented', fps)}"]
    rows = []
    for t in np.linspace(0, T - 1, min(4, T)).astype(int):
        raw, lab = draw.resized(draw.to_rgb(np.asarray(item.image[t]), limits),
                                np.asarray(item.labels[t]).astype(np.int64), draw.fit(Y, X, target * 2 // 3))
        masks = np.zeros_like(raw)
        for v in np.unique(lab):
            if v:
                masks[lab == v] = draw.colour_of(colours, int(v))
        rows.append(draw.row([draw.caption(Image.fromarray(raw), f"frame {t + 1}: image"),
                              draw.caption(Image.fromarray(masks), "masks (colour = track id)")]))
    draw.with_legend(draw.column(rows), f"{item.name}: mask frames", []).save(d / "mask_frames.png")
    files.append(f"{item.name}/mask_frames.png")

    last = np.asarray(draw.resized(draw.to_rgb(np.asarray(item.image[T - 1]), limits), None, scale)[0]) // 2
    trajectories = Image.fromarray(last.astype(np.uint8))
    pen = ImageDraw.Draw(trajectories)
    for track, pts in centroids.items():
        colour = draw.colour_of(colours, track)
        line = [(c * scale, r * scale) for _, r, c in pts]
        if len(line) > 1:
            pen.line(line, fill=colour, width=2)
        x0, y0 = line[0]
        pen.ellipse([x0 - 3, y0 - 3, x0 + 3, y0 + 3], fill=colour)
        parent = tracks.get(track, (0, 0, 0))[2]
        if parent in centroids:  # the mother's last position to the daughter's first
            _, r, c = centroids[parent][-1]
            pen.line([(c * scale, r * scale), (x0, y0)], fill=(255, 255, 255), width=1)
    draw.with_legend(trajectories, f"{item.name}: trajectories (dot = start)",
                     [("division link", (255, 255, 255))]).save(d / "trajectories.png")
    files.append(f"{item.name}/trajectories.png")

    lineage_image(tracks, colours, T, f"{item.name}: lineage ({len(tracks)} tracks)").save(d / "lineage.png")
    files.append(f"{item.name}/lineage.png")
    return files


def write_video(frames: list[Image.Image], stem: Path, fps: int) -> str:
    """MP4 through OpenCV if it is installed, else an animated GIF. Returns the file name."""
    w, h = frames[0].width // 2 * 2, frames[0].height // 2 * 2  # even sizes for the codec
    try:
        import cv2
    except ImportError:
        frames[0].save(stem.with_suffix(".gif"), save_all=True, append_images=frames[1:], duration=int(1000 / fps),
                       loop=0)
        return stem.with_suffix(".gif").name
    writer = cv2.VideoWriter(str(stem.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(np.ascontiguousarray(np.asarray(f.convert("RGB"))[:h, :w, ::-1]))
    writer.release()
    return stem.with_suffix(".mp4").name


def lineage_image(tracks: dict[int, tuple[int, int, int]], colours: dict, n_frames: int, title: str,
                  width: int = 1000) -> Image.Image:
    """One horizontal line per track from its first to its last frame; grey links from mother to daughters."""
    order: list[int] = []

    def place(track):
        order.append(track)
        for child in sorted(k for k, (_, _, p) in tracks.items() if p == track):
            place(child)

    for root in sorted(k for k, (_, _, p) in tracks.items() if p == 0 or p not in tracks):
        place(root)
    step = max(3, min(14, 1400 // max(len(order), 1)))
    left, top = 50, 10
    height = top + step * len(order) + 40
    im = Image.new("RGB", (width, height), "white")
    pen = ImageDraw.Draw(im)
    x = lambda t: left + t * (width - left - 20) / max(n_frames - 1, 1)  # noqa: E731
    y = {track: top + step * i + step / 2 for i, track in enumerate(order)}
    for track, (first, last, parent) in tracks.items():
        if parent in tracks:
            pen.line([(x(tracks[parent][1]), y[parent]), (x(first), y[track])], fill=(150, 150, 150), width=1)
        pen.line([(x(first), y[track]), (x(last), y[track])], fill=draw.colour_of(colours, track),
                 width=max(1, step - 2))
    tick = max(1, round(n_frames / 10))
    for t in range(0, n_frames, tick):
        pen.line([(x(t), height - 36), (x(t), height - 30)], fill="black")
        pen.text((x(t) - 6, height - 28), str(t + 1), fill="black", font=render.font(11))
    pen.text((left, height - 14), "frame", fill="black", font=render.font(11))
    return draw.with_legend(im, title, [("division", (150, 150, 150))])
