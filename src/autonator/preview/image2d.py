"""2D images: raw | overlay with outlines, and a legend."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from autonator.preview import draw
from autonator.preview.sources import Item


def render_item(item: Item, out: Path, seed: int, target: int = 900) -> list[str]:
    image = np.asarray(item.image[(slice(None),) * 2])
    labels = np.asarray(item.labels[(slice(None),) * 2])
    colours = draw.label_colours(labels, item.classes, seed)
    rgb = draw.to_rgb(image)
    scale = draw.fit(*labels.shape, target)
    raw, lab = draw.resized(rgb, labels, scale)
    panels = [draw.caption(Image.fromarray(raw), "image"),
              draw.caption(Image.fromarray(draw.overlay(raw, lab, colours)), "annotation")]
    im = draw.with_legend(draw.row(panels), f"{item.name}  ({labels.shape[0]} x {labels.shape[1]} px)",
                          draw.legend_entries(colours, item.classes))
    name = f"{item.name}.png"
    im.save(out / name)
    return [name]
