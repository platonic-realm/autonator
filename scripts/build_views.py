"""Build the two result views on Lyn: dataset/ (original files + the agent's annotations, in each dataset's own
format) and preview/ (a random sample per dataset, drawn for easy checking).
  build_views.py dataset <dataset> <out root>
  build_views.py preview <dataset> <out root>
dataset: cornea_vessels, gbm, mitochondria, tracking, histopathology
The dataset view must be built before its preview; previews read only from <out root>/dataset."""
import csv
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from autonator_lab import paths

P = paths.LAB_ROOT
SEED = 7
FONT = ImageFont.load_default(size=22) if hasattr(ImageFont, "load_default") else None


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(src, dst)


def stretch(a: np.ndarray, lo: float = 1, hi: float = 99.7) -> np.ndarray:
    a = a.astype(np.float32)
    l, h = np.percentile(a, [lo, hi])
    return np.clip((a - l) / max(h - l, 1e-6), 0, 1)


def legend(img: Image.Image, items: list[tuple[str, tuple]], title: str = "") -> Image.Image:
    """Add a white header with a title and coloured legend entries above the image."""
    h = 44
    out = Image.new("RGB", (img.width, img.height + h), "white")
    out.paste(img, (0, h))
    d = ImageDraw.Draw(out)
    x = 10
    if title:
        d.text((x, 10), title, fill="black", font=FONT)
        x += int(d.textlength(title, font=FONT)) + 30
    for name, col in items:
        d.rectangle([x, 12, x + 22, 32], fill=col, outline="black")
        d.text((x + 30, 10), name, fill="black", font=FONT)
        x += 30 + int(d.textlength(name, font=FONT)) + 24
    return out


def outline(mask: np.ndarray, width: int = 1) -> np.ndarray:
    from scipy import ndimage
    m = mask.astype(bool)
    return m & ~ndimage.binary_erosion(m, iterations=width)


# ---------------------------------------------------------------------------------------------------- cornea, vessels
CORNEA = P / "data/cornea"
CV_SRC = P / "runs/views_src/cornea_vessels"  # the per-eye package from the workstation (agent JSONs and vessel masks)
CV_INDEX = P / "runs/views_src/cornea_index.json"


def channel_tag(stem: str, eye: str) -> str:
    return stem.replace(eye, "").strip("_-") or "C0001"


def dataset_cornea_vessels(out: Path) -> None:
    """<folder>/<eye>/: every channel image of the eye as received, <eye>_Cornea[_<ch>].json (LabelMe polygon, as
    example_fur_Arash) and <eye>_Vessels[_<ch>].png (RGBA mask, as Dataset/ground_trues) where a vessel mask exists."""
    eyes = json.load(open(CV_INDEX))["eyes"]
    n = nv = 0
    for e in eyes.values():
        src = CV_SRC / e["folder"] / e["eye"]
        if not src.exists():  # the author's own example eyes: no agent annotation yet
            continue
        d = out / e["folder"] / e["eye"]
        stems = [Path(r).stem for r in e["channels"].values()]
        multi = len(stems) > 1
        for rel in e["channels"].values():
            link_or_copy(CORNEA / rel, d / Path(rel).name)
        for j in src.glob("*_Cornea*.json"):
            link_or_copy(j, d / j.name)
        for m in src.glob("*_Vessels_mask*.png"):
            # the package holds the blood-vessel (C0001) mask; name it per channel when the eye has several images
            ch = m.stem.split("_Vessels_mask")[1].strip("_") or "C0001"
            link_or_copy(m, d / (f"{e['eye']}_Vessels_{ch}.png" if multi else f"{e['eye']}_Vessels.png"))
            nv += 1
        n += 1
    print(n, "eyes,", nv, "vessel masks")


def preview_cornea_vessels(root: Path, k: int = 30) -> None:
    """Random eyes: every channel image with the cornea outline (yellow) and the vessel mask (red, blood vessels;
    green, lymphatic vessels) drawn on the same image."""
    import tifffile
    src, out = root / "dataset/cornea_vessels", root / "preview/cornea_vessels"
    out.mkdir(parents=True, exist_ok=True)
    eyes = sorted(p for p in src.glob("*/*") if p.is_dir())
    random.Random(SEED).shuffle(eyes)
    for d in eyes[:k]:
        panels = []
        imgs = sorted([p for p in d.iterdir() if p.suffix.lower() in (".tif", ".png") and "_Vessels" not in p.name])
        for ip in imgs:
            a = tifffile.imread(ip) if ip.suffix.lower() == ".tif" else np.array(Image.open(ip))
            if a.ndim == 3:
                a = a.max(-1) if a.shape[-1] <= 4 else a.max(0)
            ch = channel_tag(ip.stem, d.name) if len(imgs) > 1 else ""
            sc = 1400 / max(a.shape)
            g = (stretch(a) * 255).astype(np.uint8)
            rgb = np.stack([g] * 3, -1)
            vm = next(iter(sorted(d.glob(f"{d.name}_Vessels{'_' + ch if ch else ''}.png"))), None)
            if vm is not None:
                v = np.array(Image.open(vm))
                v = (v[..., :3].max(-1) > 127) if v.ndim == 3 else v > 127  # white vessels on black, alpha opaque
                col = np.array((255, 40, 40) if (ch or "C0001") == "C0001" else (40, 255, 40), np.float32)
                rgb[v] = (0.45 * rgb[v] + 0.55 * col).astype(np.uint8)
            im = Image.fromarray(rgb).resize((round(a.shape[1] * sc), round(a.shape[0] * sc)), Image.BILINEAR)
            jp = d / f"{d.name}_Cornea{'_' + ch if ch else ''}.json"
            if not jp.exists():
                jp = next(iter(sorted(d.glob(f"{d.name}_Cornea*.json"))), None)
            if jp is not None:
                for s in json.load(open(jp))["shapes"]:
                    pts = [(x * sc, y * sc) for x, y in s["points"]]
                    ImageDraw.Draw(im).line(pts + pts[:1], fill=(255, 230, 0), width=4)
            ImageDraw.Draw(im).text((12, 12), ip.name, fill=(255, 255, 255), font=FONT)
            panels.append(im)
        W = sum(p.width for p in panels) + 10 * (len(panels) - 1)
        can = Image.new("RGB", (W, max(p.height for p in panels)), "white")
        x = 0
        for p in panels:
            can.paste(p, (x, 0)); x += p.width + 10
        items = [("cornea", (255, 230, 0))]
        vs = [p.stem.split("_Vessels")[1].strip("_") or "C0001" for p in d.glob("*_Vessels*.png")]
        if "C0001" in vs:
            items.append(("blood vessels", (255, 40, 40)))
        if any(v != "C0001" for v in vs):
            items.append(("lymphatic vessels", (40, 255, 40)))
        legend(can, items, f"{d.parent.name} / {d.name}").save(out / f"{d.name}.png")
    print("cornea previews:", min(k, len(eyes)))


# ---------------------------------------------------------------------------------------------------------------- GBM
GBM_FULL = P / "data/gbm/delivery3d_v4/full_tif"
GBM_RAW = P / "data/gbm/ds_test_unlabeled/ds_test_unlabeled"


def dataset_gbm(out: Path) -> None:
    """One TIFF per volume as ds_train: Z x C x Y x X, channels nephrin, collagen IV, WGA (as received), GBM label."""
    raw = {p.stem.replace(" ", "_"): p.name for p in GBM_RAW.glob("*.tif")}
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(GBM_FULL.glob("*_gbm.tif")):
        key = f.name[:-len("_gbm.tif")]
        name = raw.get(key, key + ".tif")
        link_or_copy(f, out / name)
        n += 1
    print(n, "GBM volumes")


def preview_gbm(root: Path, k: int = 10) -> None:
    """Random volumes: three slices and an x-z section, stains as colour, GBM label as a yellow outline."""
    import tifffile
    src, out = root / "dataset/gbm", root / "preview/gbm"
    out.mkdir(parents=True, exist_ok=True)
    vols = sorted(src.glob("*.tif"))
    random.Random(SEED).shuffle(vols)
    for f in vols[:k]:
        a = tifffile.imread(f)  # Z C Y X
        Z = a.shape[0]
        lab = a[:, -1] > 0
        def rgb(stains):  # nephrin red, collagen IV green, WGA blue
            return (np.stack([stretch(stains[i]) for i in range(3)], -1) * 255).astype(np.uint8)
        tiles = []
        for z in (Z // 4, Z // 2, 3 * Z // 4):
            im = rgb(a[z, :3])
            im[outline(lab[z], 2)] = (255, 255, 0)
            t = Image.fromarray(im).resize((700, 700), Image.BILINEAR)
            ImageDraw.Draw(t).text((10, 10), f"z {z}/{Z}", fill="white", font=FONT)
            tiles.append(t)
        y = a.shape[2] // 2
        xz = rgb(a[:, :3, y].transpose(1, 0, 2))  # Z x X
        xl = outline(lab[:, y], 1)
        xz[xl] = (255, 255, 0)
        zs = max(4.0, 240 / (Z * 2120 / a.shape[3]))  # z stretch so the section is at least 240 px tall
        xs = Image.fromarray(xz).resize((2120, round(Z * 2120 / a.shape[3] * zs)), Image.NEAREST)
        can = Image.new("RGB", (2120, 700 + 10 + xs.height + 30), "white")
        for i, t in enumerate(tiles):
            can.paste(t, (i * 710, 0))
        ImageDraw.Draw(can).text((10, 712), f"x-z section at y {y} (z stretched x{zs:.0f})", fill="black", font=FONT)
        can.paste(xs, (0, 740))
        legend(can, [("GBM", (255, 255, 0)), ("nephrin", (255, 0, 0)), ("collagen IV", (0, 255, 0)), ("WGA", (0, 0, 255))],
               f.stem[:60]).save(out / f"{f.stem.replace(' ', '_')}.png")
    print("GBM previews:", min(k, len(vols)))


# ------------------------------------------------------------------------------------------------------- mitochondria
MITO_SRC = P / "runs/views_src/jurkat_cristae_autonator"
MITO_ORIGIN = np.array([1380, 772, 1312])  # s0 (z, y, x) of the block


def dataset_mitochondria(out: Path) -> None:
    """The block as Zarr v3 (EM as received, membranes, instances, MitoEM 2.0 mitochondria) and one npz per
    mitochondrion in the format received. The expert's own files are left out (agent annotations only)."""
    out.mkdir(parents=True, exist_ok=True)
    for z in ("em.zarr", "membranes.zarr", "membrane_instances.zarr", "mitochondria.zarr"):
        if not (out / z).exists():
            shutil.copytree(MITO_SRC / z, out / z)
    rows = list(csv.DictReader(open(MITO_SRC / "cristae_labels/annotations.csv")))
    keep = [r for r in rows if "expert" not in r["annotator"].lower()]
    cl = out / "cristae_labels"
    cl.mkdir(exist_ok=True)
    for r in keep:
        if r["file"]:
            link_or_copy(MITO_SRC / "cristae_labels" / r["file"], cl / r["file"])
    with open(cl / "annotations.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(keep)
    print(len([r for r in keep if r["file"]]), "mitochondria files")


def preview_mitochondria(root: Path, k: int = 12) -> None:
    """Random mitochondria: 2D, the x-z plane through the centre (the plane the expert drew in) with the membranes
    in colour; 3D, a surface render of the membranes from three directions."""
    import zarr
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from skimage.measure import marching_cubes
    src = root / "dataset/mitochondria"
    o2, o3 = root / "preview/mitochondria/2d", root / "preview/mitochondria/3d"
    o2.mkdir(parents=True, exist_ok=True); o3.mkdir(parents=True, exist_ok=True)
    em = zarr.open_array(str(src / "em.zarr"), mode="r")
    files = sorted((src / "cristae_labels").glob("*.npz"))
    random.Random(SEED).shuffle(files)
    for f in files[:k]:
        z_ = np.load(f); lab = z_["labels"] > 0; s0 = z_["s0_start"] - MITO_ORIGIN
        Z, Y, X = lab.shape
        name = f.stem.replace("_autonator", "")
        # 2D: three x-z planes (constant y) through the object
        panels = []
        for y in (Y // 3, Y // 2, 2 * Y // 3):
            e = np.asarray(em[s0[0]:s0[0] + Z, s0[1] + y, s0[2]:s0[2] + X])
            g = (stretch(e, 0.5, 99.5) * 255).astype(np.uint8)
            rgb = np.stack([g] * 3, -1)
            m = lab[:, y, :]
            rgb[m] = (0.4 * rgb[m] + 0.6 * np.array([0, 255, 255])).astype(np.uint8)
            raw = Image.fromarray(np.stack([g] * 3, -1))
            pair = Image.new("RGB", (2 * X + 6, Z), "white")
            pair.paste(raw, (0, 0)); pair.paste(Image.fromarray(rgb), (X + 6, 0))
            s = 520 / max(Z, 1)
            pair = pair.resize((round(pair.width * s), 520), Image.NEAREST)
            ImageDraw.Draw(pair).text((8, 8), f"x-z plane, y {y}/{Y}", fill="yellow", font=FONT)
            panels.append(pair)
        can = Image.new("RGB", (max(p.width for p in panels), sum(p.height + 8 for p in panels)), "white")
        yy = 0
        for p in panels:
            can.paste(p, (0, yy)); yy += p.height + 8
        legend(can, [("membranes (outer, inner, cristae)", (0, 255, 255))], f"{name}: EM | annotation").save(o2 / f"{name}.png")
        # 3D surface at half resolution, voxel 3.44 x 4 x 4 nm
        sub = lab[::2, ::2, ::2]
        if sub.sum() < 50:
            continue
        def mesh(m, depth=False):
            v, fc, _, _ = marching_cubes(np.pad(m, 1).astype(np.float32), 0.5, spacing=(3.44 * 2, 8, 8))
            tri = v[fc][:, :, ::-1]  # x, y, z for matplotlib
            nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
            lum = 0.35 + 0.65 * np.abs(nrm @ np.array([0.5, 0.5, 0.7]) / np.linalg.norm([0.5, 0.5, 0.7]))
            base = np.array([0.1, 0.75, 0.8])
            if depth:  # cutaway: darker with distance from the cut plane, so the cristae read against the cut face
                dy = tri[:, :, 1].mean(1); dy = (dy.max() - dy) / max(np.ptp(dy), 1e-6)
                lum = lum * (1 - 0.75 * dy)
            return tri, np.clip(lum[:, None] * base, 0, 1), v.max(0).max()
        Yh = sub.shape[1] // 2
        cut = sub.copy(); cut[:, Yh:, :] = False  # half the mitochondrion, cut at mid y, to show the cristae
        views = [(sub, 20, 30, "whole"), (cut, 0, 90, "cut open at mid y, seen from the cut"),
                 (cut, 35, 60, "cut open, oblique")]
        fig = plt.figure(figsize=(16, 5.6))
        for i, (m, el, az, title) in enumerate(views):
            tri, cols, ext = mesh(m, depth=m is cut)
            ax = fig.add_subplot(1, 3, i + 1, projection="3d")
            ax.add_collection3d(Poly3DCollection(tri, facecolors=cols, edgecolors="none"))
            ax.set_xlim(0, ext); ax.set_ylim(0, ext); ax.set_zlim(0, ext)
            ax.view_init(el, az); ax.set_axis_off(); ax.set_title(title)
        fig.suptitle(f"{name}: membranes in 3D (outer, inner and cristae); cut views darker with depth", y=0.99)
        fig.tight_layout(); fig.savefig(o3 / f"{name}.png", dpi=110); plt.close(fig)
    # whole block: every mitochondrion's membranes, projected along y at 1/8 scale, coloured by mitochondrion
    files = sorted((src / "cristae_labels").glob("*.npz"))
    zz, xx = 4112 // 8 + 1, 4112 // 8 + 1
    proj = np.zeros((zz, xx), np.uint16)
    for i, f in enumerate(files, 1):
        z_ = np.load(f); lab = z_["labels"][::8, :, ::8].max(1) > 0; s0 = (z_["s0_start"] - MITO_ORIGIN) // 8
        sub = proj[s0[0]:s0[0] + lab.shape[0], s0[2]:s0[2] + lab.shape[1]]
        sub[lab[: sub.shape[0], : sub.shape[1]]] = i
    rng = np.random.default_rng(SEED)
    pal = rng.integers(60, 255, (len(files) + 1, 3)).astype(np.uint8); pal[0] = 0
    big = Image.fromarray(pal[proj]).resize((proj.shape[1] * 2, proj.shape[0] * 2), Image.NEAREST)
    legend(big, [], "all mitochondria, projected along y (x-z view)").save(
        root / "preview/mitochondria/block_overview.png")
    print("mito previews:", min(k, len(files)))


# --------------------------------------------------------------------------------------------------------- tracking
TR_RAW = P / "data/tracking/raw"
TR_OURS = P / "data/tracking/delivery_pilot3"


def dataset_tracking(out: Path) -> None:
    """As the dataset: annotations.json (COCO-video) at the top and per video NNN/images (as received),
    NNN/ctc_files (man_trackNNN.tif, man_track.txt) and NNN/motm_NNN.csv. Videos with agent tracks only."""
    out.mkdir(parents=True, exist_ok=True)
    link_or_copy(TR_OURS / "annotations.json", out / "annotations.json")
    n = 0
    for v in sorted(p for p in TR_OURS.iterdir() if p.is_dir()):
        for f in (TR_RAW / v.name / "images").iterdir():
            link_or_copy(f, out / v.name / "images" / f.name)
        for f in (v / "ctc_files").iterdir():
            link_or_copy(f, out / v.name / "ctc_files" / f.name)
        link_or_copy(v / f"motm_{v.name}.csv", out / v.name / f"motm_{v.name}.csv")
        n += 1
    print(n, "videos")


def tracks_table(vdir: Path) -> dict[int, tuple[int, int, int]]:
    t = {}
    for line in open(vdir / "ctc_files/man_track.txt"):
        L, B, E, Pp = map(int, line.split())
        t[L] = (B, E, Pp)
    return t


def id_colours(n: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    c = rng.integers(70, 256, (n + 1, 3)).astype(np.uint8); c[0] = 0
    return c


def preview_tracking(root: Path, k: int = 3) -> None:
    """Random videos, four views: segmented video (MP4, outlines coloured by cell id, ids, divisions and deaths
    marked), label-mask frames, trajectories, lineage tree."""
    import cv2
    import tifffile
    from scipy import ndimage
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    src, out = root / "dataset/tracking", root / "preview/tracking"
    vids = sorted(p for p in src.iterdir() if p.is_dir())
    random.Random(SEED).shuffle(vids)
    ann = json.load(open(src / "annotations.json"))
    for v in vids[:k]:
        o = out / v.name; o.mkdir(parents=True, exist_ok=True)
        T = tracks_table(v)
        col = id_colours(max(T))
        vid_id = int(v.name)
        dead = {a["cell_id"]: a["time_of_death"] for a in ann["annotations"]
                if a["video_id"] == vid_id and a.get("time_of_death") is not None}
        frames = sorted((v / "images").glob("*.tif"))
        masks = sorted((v / "ctc_files").glob("man_track*.tif"))
        def raw_rgb(i):
            a = tifffile.imread(frames[i]).astype(np.float32)  # Y X 3 reporters
            return (np.stack([stretch(a[..., c], 1, 99.8) for c in range(3)], -1) * 255).astype(np.uint8)
        cent = {}  # cell -> list of (t, y, x)
        wr = cv2.VideoWriter(str(o / f"segmented_{v.name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 6, (1024, 1024))
        div_parents = {P_ for (_, _, P_) in T.values() if P_}
        for i, mf in enumerate(masks):
            lab = tifffile.imread(mf)
            rgb = raw_rgb(i)
            ol = outline(lab > 0, 1) | (lab != np.roll(lab, 1, 0)) & (lab > 0) | (lab != np.roll(lab, 1, 1)) & (lab > 0)
            rgb[ol] = col[lab[ol]]
            img = rgb[..., ::-1].copy()
            ids = np.unique(lab)[1:]
            for L, (cy, cx) in zip(ids, ndimage.center_of_mass(lab > 0, lab, ids)):
                cy, cx = int(cy), int(cx)
                cent.setdefault(int(L), []).append((i, cy, cx))
                txt = str(L)
                c = tuple(int(x) for x in col[L][::-1])
                if dead.get(int(L)) is not None and i + 1 >= dead[int(L)]:
                    txt += " dead"; c = (60, 60, 255)
                if int(L) in div_parents and T[int(L)][1] == i + 1:
                    cv2.circle(img, (cx, cy), 26, (255, 255, 255), 2); txt += " divides"
                cv2.putText(img, txt, (cx - 10, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 1, cv2.LINE_AA)
            cv2.putText(img, f"video {v.name}  frame {i + 1}/{len(masks)}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (255, 255, 255), 2, cv2.LINE_AA)
            wr.write(img)
        wr.release()
        # label-mask frames: raw | filled masks, four frames
        rows = []
        for i in np.linspace(0, len(masks) - 1, 4).astype(int):
            lab = tifffile.imread(masks[i])
            r = Image.fromarray(raw_rgb(i)).resize((512, 512)); m = Image.fromarray(col[lab]).resize((512, 512), Image.NEAREST)
            row = Image.new("RGB", (1034, 512), "white"); row.paste(r, (0, 0)); row.paste(m, (522, 0))
            ImageDraw.Draw(row).text((8, 8), f"frame {i + 1}", fill="white", font=FONT)
            rows.append(row)
        can = Image.new("RGB", (1034, 4 * 522), "white")
        for j, r in enumerate(rows):
            can.paste(r, (0, j * 522))
        legend(can, [], f"video {v.name}: image | nucleus masks (colour = cell id)").save(o / "masks_frames.png")
        # trajectories over the last frame
        last = Image.fromarray(raw_rgb(len(frames) - 1) // 2)
        d = ImageDraw.Draw(last)
        for L, pts in cent.items():
            c = tuple(int(x) for x in col[L])
            d.line([(x, y) for _, y, x in pts], fill=c, width=2)
            _, y0, x0 = pts[0]
            d.ellipse([x0 - 3, y0 - 3, x0 + 3, y0 + 3], fill=c)
            Pp = T[L][2]
            if Pp in cent:  # link mother's end to daughter's start
                _, ym, xm = cent[Pp][-1]
                d.line([(xm, ym), (x0, y0)], fill=(255, 255, 255), width=1)
        legend(last, [("division link", (255, 255, 255))], f"video {v.name}: trajectories (colour = cell id, dot = start)").save(o / "trajectories.png")
        # lineage tree
        fig, ax = plt.subplots(figsize=(14, max(6, len(T) * 0.09)))
        order = []
        def place(L):
            order.append(L)
            for d_ in sorted(x for x, (_, _, p) in T.items() if p == L):
                place(d_)
        for L in sorted(x for x, (_, _, p) in T.items() if p == 0 or p not in T):
            place(L)
        row = {L: i for i, L in enumerate(order)}
        for L, (B, E, Pp) in T.items():
            c = col[L] / 255
            ax.plot([B, E], [row[L], row[L]], color=c, lw=2)
            if Pp in T:
                ax.plot([T[Pp][1], B], [row[Pp], row[L]], color="0.5", lw=0.8)
            if L in dead:
                ax.plot([dead[L]], [row[L]], "x", color="red", ms=6)
        ax.invert_yaxis(); ax.set_xlabel("frame (30 min)"); ax.set_yticks([])
        ax.set_title(f"video {v.name}: lineage ({len(T)} tracks; grey = division, red x = death)")
        ax.set_xlim(0, len(masks) + 1)
        fig.tight_layout(); fig.savefig(o / "lineage.png", dpi=100); plt.close(fig)
    print("tracking previews:", min(k, len(vids)))


# ------------------------------------------------------------------------------------------------- histopathology
HM = P / "data/histominer"
NUC_RUN3 = P / "runs/v3/annotation_pilot_nomerge"  # Val: run 3 (best recipe)
NUC_RUN2 = P / "runs/frozen-v2/nuclei"  # Train: run 2 until run 3 covers it
TUM_RUN2 = P / "runs/frozen-v2/tumour"


def dataset_histopathology(out: Path) -> None:
    """NucSeg_OriginalFormat/{Train,Val}/{RawImages,InstanceMaps,ClassMaps} (npy, int32 maps as received) and
    TumSeg/{Train,Val}/{images,annotations} (png, 0/1 as received)."""
    nuc = HM / "nucseg/NucSeg_OriginalFormat"
    n = 0
    for split, src in (("Val", NUC_RUN3), ("Train", NUC_RUN2)):
        for f in sorted((nuc / split / "RawImages").glob("*.npy")):
            o = out / "NucSeg_OriginalFormat" / split
            link_or_copy(f, o / "RawImages" / f.name)
            for kind in ("InstanceMaps", "ClassMaps"):
                dst = o / kind / f.name
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    np.save(dst, np.load(src / split / kind / f.name).astype(np.int32))
            n += 1
    tum = HM / "tumseg/TumSeg"
    m = 0
    for split in ("Train", "Val"):
        for f in sorted((tum / split / "images").glob("*.tif")):
            o = out / "TumSeg" / split
            link_or_copy(f, o / "images" / f.name)
            dst = o / "annotations" / (f.stem + ".png")
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray((np.load(TUM_RUN2 / f"{f.stem}.npy") > 0).astype(np.uint8)).save(dst)
            m += 1
    print(n, "NucSeg tiles,", m, "TumSeg slides")


HM_CLASSES = {1: ("granulocyte", (255, 140, 0)), 2: ("lymphocyte", (0, 90, 255)), 3: ("plasma cell", (200, 0, 200)),
              4: ("stromal", (0, 200, 0)), 5: ("tumour", (255, 0, 0))}


def preview_histopathology(root: Path, k: int = 24, kt: int = 10) -> None:
    """Random NucSeg tiles: image | nuclei outlined in their class colour | filled class map; random TumSeg slides:
    tumour region outlined."""
    import tifffile
    src, out = root / "dataset/histopathology", root / "preview/histopathology"
    (out / "nuclei").mkdir(parents=True, exist_ok=True); (out / "tumour").mkdir(parents=True, exist_ok=True)
    leg = [(n, c) for n, c in HM_CLASSES.values()]
    for split, kk in (("Val", k * 2 // 3), ("Train", k // 3)):
        d = src / "NucSeg_OriginalFormat" / split
        tiles = sorted((d / "RawImages").glob("*.npy"))
        random.Random(SEED).shuffle(tiles)
        for f in tiles[:kk]:
            raw = np.load(f)
            inst = np.load(d / "InstanceMaps" / f.name); cls = np.load(d / "ClassMaps" / f.name)
            ol = raw.copy(); fill = (raw * 0.35).astype(np.uint8)
            for i in np.unique(inst)[1:]:
                m = inst == i
                c = int(np.bincount(cls[m]).argmax())
                if c in HM_CLASSES:
                    col = np.array(HM_CLASSES[c][1])
                    ol[outline(m, 1)] = col
                    fill[m] = (0.3 * fill[m] + 0.7 * col).astype(np.uint8)
            can = np.concatenate([raw, np.full((256, 6, 3), 255, np.uint8), ol, np.full((256, 6, 3), 255, np.uint8), fill], 1)
            im = Image.fromarray(can).resize((can.shape[1] * 3, 768), Image.NEAREST)
            run = "run 3" if split == "Val" else "run 2"
            legend(im, leg, f"{split} ({run}) {f.stem}").save(out / "nuclei" / f"{split}_{f.stem}.png")
    slides = sorted((src / "TumSeg").glob("*/images/*.tif"))
    random.Random(SEED).shuffle(slides)
    for f in slides[:kt]:
        a = tifffile.imread(f)
        if a.ndim == 3 and a.shape[0] in (3, 4):
            a = a.transpose(1, 2, 0)
        a = a[..., :3].astype(np.uint8)
        m = np.array(Image.open(f.parent.parent / "annotations" / (f.stem + ".png"))) > 0
        rgb = a.copy()
        rgb[outline(m, 6)] = (0, 255, 0)
        sc = 1500 / max(rgb.shape[:2])
        im = Image.fromarray(rgb).resize((round(rgb.shape[1] * sc), round(rgb.shape[0] * sc)), Image.BILINEAR)
        legend(im, [("tumour region (run 2)", (0, 255, 0))], f"TumSeg {f.parent.parent.name} {f.stem}").save(out / "tumour" / f"{f.stem}.png")
    print("histopathology previews done")


if __name__ == "__main__":
    mode, name, root = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    fn = globals()[f"{mode}_{name}"]
    fn(root / "dataset" / name) if mode == "dataset" else fn(root)
