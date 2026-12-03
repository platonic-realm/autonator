"""Preview renderer: a random sample of annotated items, drawn with the fixed minimum views of their data family,
written to a preview/ folder with index.html and the seed used (see docs/standards/preview.md).

  python -m autonator.preview --family 2d --images raw/ --labels annotations/ --axes yx --out preview
  python -m autonator.preview --family volume --tasks-root tasks/ --task block1 --out preview
"""
from __future__ import annotations

import html
import json
import random
import time
from pathlib import Path

from autonator.preview import image2d, large, timelapse, volume
from autonator.preview.sources import Item

FAMILIES = {"2d": image2d, "volume": volume, "timelapse": timelapse, "large": large}
FAMILY_TITLES = {"2d": "2D images", "volume": "3D volumes", "timelapse": "time-lapse", "large": "very large images"}


def build_preview(items: list[Item], family: str, out: Path, seed: int = 0, n: int = 12, source: str = "",
                  tracks: dict[str, dict] | None = None) -> dict:
    """Draw a seeded random sample of n items (all if there are fewer) into out/, with index.html and
    preview.json (family, seed, sample, files). tracks: {item name: track table} for time-lapse lineage."""
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {sorted(FAMILIES)}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    by_name = {it.name: it for it in items}
    chosen = sorted(random.Random(seed).sample(sorted(by_name), min(n, len(by_name))))
    files = {}
    for name in chosen:
        kw = {"tracks": (tracks or {}).get(name)} if family == "timelapse" else {}
        files[name] = FAMILIES[family].render_item(by_name[name], out, seed, **kw)
    record = {"family": family, "seed": seed, "sampled": len(chosen), "of": len(by_name), "source": source,
              "created": time.strftime("%Y-%m-%d %H:%M:%S"), "items": files}
    (out / "preview.json").write_text(json.dumps(record, indent=1))
    (out / "index.html").write_text(index_html(record))
    return record


def index_html(record: dict) -> str:
    sections = []
    for name, files in record["items"].items():
        media = []
        for f in files:
            src = html.escape(f)
            if f.endswith(".mp4"):
                media.append(f"<video src='{src}' controls loop muted></video>")
            else:
                media.append(f"<a href='{src}'><img src='{src}' alt='{src}'></a>")
        sections.append(f"<section><h2>{html.escape(name)}</h2>{''.join(media)}</section>")
    title = f"Preview: {FAMILY_TITLES[record['family']]}"
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>
<style>body{{font-family:sans-serif;margin:16px;max-width:1600px}} img,video{{max-width:100%;margin:4px 0;
display:block}} section{{border-top:1px solid #ccc;margin-top:12px}}</style></head><body>
<h1>{title}</h1>
<p>{record['sampled']} of {record['of']} items, drawn at random with seed <b>{record['seed']}</b>
(re-run with the same seed and input to get the same sample). Source: {html.escape(record['source'])}.
Made {record['created']}.</p>
{''.join(sections)}
</body></html>
"""
