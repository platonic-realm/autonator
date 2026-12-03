"""Local viewer/editor for cornea outlines (runs on a workstation, numpy + PIL only).
  cornea_view.py show EYE [--poly FILE.json] [--crop X0 Y0 X1 Y1]   render the eye (contrast-stretched) with the current
      outline (cyan) and, if given, a candidate outline (yellow, full-resolution [[x, y], ...]); grid labels in
      full-resolution pixels; prints the output jpg path
  cornea_view.py list [FOLDER]                                     eye names (optionally of one folder)
  cornea_view.py current EYE                                       print the current outline in full-resolution pixels
Files: scratch/cornea_fix/ (images/, final2_polygons_x4.json, stack_x4.json); output in scratch/cornea_fix/views/."""
import json, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from autonator_lab import paths
D = paths.CORNEA_VIEW_DIR
F = json.load(open(D / "final2_polygons_x4.json")); S = F["scale_to_full"]; meta = json.load(open(D / "stack_x4.json"))
idx = json.load(open(D / "index.json"))["eyes"]


def full_shape(eye):
    return idx[eye]["full_shape"]


def current(eye):
    return [[x * S, y * S] for x, y in F["polygons"][eye]]


def show(eye, poly=None, crop=None):
    img = np.array(Image.open(D / "images" / f"{eye}.png").convert("L")).astype(np.float32)
    lo, hi = np.percentile(img, [0.5, 99.5]); img = (np.clip((img - lo) / max(hi - lo, 1), 0, 1) ** 0.7 * 255).astype(np.uint8)
    H, W = full_shape(eye); k = img.shape[1] / W  # display px per full-res px
    im = Image.fromarray(img).convert("RGB"); d = ImageDraw.Draw(im)
    def P(pts): return [(x * k, y * k) for x, y in pts]
    c = P(current(eye)); d.line(c + [c[0]], fill=(0, 220, 255), width=2)
    if poly:
        p = P(poly); d.line(p + [p[0]], fill=(255, 230, 0), width=2)
    step = 250 if crop else 500
    f = ImageFont.load_default()
    for v in range(0, max(H, W), step):
        d.line([(v * k, 0), (v * k, im.height)], fill=(90, 90, 0)); d.line([(0, v * k), (im.width, v * k)], fill=(90, 90, 0))
        d.text((v * k + 2, 2), str(v), fill=(255, 255, 0), font=f); d.text((2, v * k + 2), str(v), fill=(255, 255, 0), font=f)
    if crop:
        x0, y0, x1, y1 = crop; im = im.crop((int(x0 * k), int(y0 * k), int(x1 * k), int(y1 * k)))
        im = im.resize((1200, int(1200 * im.height / max(im.width, 1))))
    else:
        im.thumbnail((1400, 1400))
    (D / "views").mkdir(exist_ok=True); out = D / "views" / f"{eye}{'_crop' if crop else ''}{'_cand' if poly else ''}.jpg"
    im.save(out, quality=88); print(out)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "list":
        print("\n".join(k for k in F["polygons"] if len(a) < 2 or k.startswith(a[1] + "__")))
    elif a[0] == "current":
        print(json.dumps([[round(x), round(y)] for x, y in current(a[1])]))
    else:
        poly = json.load(open(a[a.index("--poly") + 1])) if "--poly" in a else None
        crop = [float(v) for v in a[a.index("--crop") + 1:a.index("--crop") + 5]] if "--crop" in a else None
        show(a[1], poly, crop)
