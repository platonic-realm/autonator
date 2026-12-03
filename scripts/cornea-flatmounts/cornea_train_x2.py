"""Cornea model at 1/8 scale (stack_x2), 512 px tiles, trained only on the user's examples; held-out eyes from
every folder; compares with the 1/16 model on the same held-out eyes (IoU of the largest component, holes
filled). cornea_train_x2.py <out dir> [with-naive]"""
import json, sys
from pathlib import Path
import numpy as np, zarr
from scipy import ndimage
from autonator import finetune
from autonator_lab import paths

finetune.TILE = 512
W = paths.CORNEA_WORK; out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
meta = json.load(open(W / "stack_x2.json")); st = zarr.open_array(str(W / "stack_x2.zarr"), mode="r")
lab = np.load(W / "stack_x2_examples.npy", mmap_mode="r")
agent = np.load(W / "stack_x2_agent_naive.npy", mmap_mode="r") if len(sys.argv) > 2 else None
NAIVE = [156, 166, 186, 206, 226, 246, 266, 286]
ex = meta["with_example"] + (NAIVE if agent is not None else [])
by_folder = {}
for i in ex:
    by_folder.setdefault(meta["planes"][i].split("__")[0], []).append(i)
hold = [v[len(v) // 2] for v in by_folder.values()]
if agent is not None:
    hold = [h for h in hold if h not in NAIVE] + [186, 266]  # two naive eyes held out
train = [i for i in ex if i not in hold]
print("held out", [meta["planes"][i] for i in hold], flush=True)


def plane(i):
    h, w = meta["shapes"][meta["planes"][i]]
    full = np.asarray(st[i]).astype(np.float32); lo, hi = np.percentile(full, [0.5, 99.5])
    return np.clip((full[:h, :w] - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8), (h, w)


items = []
def label(i, h, w):
    src = agent if (agent is not None and i in NAIVE) else lab
    return np.asarray(src[i, :h, :w]) == 1


for i in train:
    img, (h, w) = plane(i); g = label(i, h, w)
    items.append((img[None], g[None].astype(np.int64), np.ones_like(g)[None]))
net, rec = finetune.train(items, 2, kind="unet", d=0, steps=16000, batch=4, p_labelled=0.5,
                          log=lambda s, r: print(s, r["loss"][-1], flush=True))
finetune.save(net, out / "cornea_x2_unet.pt", {"tile": 512, "held_out": hold})


def tta(net_, img):
    ps = []
    for k in range(4):
        for fl in (False, True):
            a = np.rot90(img, k); a = a[:, ::-1] if fl else a
            q = finetune.predict(net_, np.ascontiguousarray(a)[None], 0)[1]; q = q[:, ::-1] if fl else q
            ps.append(np.rot90(q, -k))
    return np.mean(ps, 0)


def largest(m):
    L, n = ndimage.label(m)
    return ndimage.binary_fill_holes(L == (np.argmax(ndimage.sum(m, L, range(1, n + 1))) + 1)) if n else m


old, _ = finetune.load(paths.CORNEA_X16_MODEL)
res = []
for i in hold:
    img, (h, w) = plane(i); g = label(i, h, w)
    m2 = largest(tta(net, img) >= 0.5)
    finetune.TILE = 256
    small = img[::2, ::2]; m1 = largest(tta(old, small) >= 0.5)
    finetune.TILE = 512
    m1 = np.kron(m1, np.ones((2, 2), bool))[:h, :w]; m1 = np.pad(m1, ((0, h - m1.shape[0]), (0, w - m1.shape[1])))
    iou = lambda a: (a & g).sum() / max((a | g).sum(), 1)
    res.append((meta["planes"][i], round(float(iou(m1)), 3), round(float(iou(m2)), 3)))
    np.save(out / f"pred_{i}.npy", m2)
for r in res:
    print("held-out", r[0], "1/16 model IoU", r[1], "| 1/8 model IoU", r[2])
print("mean 1/16 %.3f | 1/8 %.3f" % tuple(np.mean([r[1:] for r in res], 0)))
json.dump(res, open(out / "eval.json", "w"))
