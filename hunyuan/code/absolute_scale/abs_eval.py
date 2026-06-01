"""
绝对尺度模块 独立干净评估: 类别均值基线 vs 模型B(冻结Hunyuan DINOv2+Head)。
口径完全对齐 hunyuan_scale.py: scale_dataset_clean.csv, grouped split(seed42,val0.15),
val变换Resize294+CenterCrop294, 特征=DINOv2 cls token(value_range 0,1), y=log(max_dim_m)。
输出: 整体 baseline vs model (rel_med/rel_mean/logmae) + 逐类别 + 厚/扁分组。GPU2。
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["HY3DGEN_MODELS"] = "/root/autodl-tmp/cv"
import sys, csv, math, random, json, numpy as np, torch, torch.nn as nn
from collections import defaultdict
from PIL import Image
import torchvision.transforms as T
sys.path.insert(0, "./hy3dshape")
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

DATA = "/root/autodl-tmp/cv/abo/scale_dataset_clean.csv"
CKPT_B = "/root/autodl-tmp/cv/scale_module/runs/hy_B_frozen/best.pt"
OUT = "/root/autodl-tmp/cv/abo/phase1/abs_eval.json"
dev = "cuda"


def split(rows, val_frac=0.15, seed=42):
    groups = defaultdict(list)
    for r in rows:
        groups[r.get("group_id") or r["3dmodel_id"]].append(r)
    glist = []
    for gid, rs in groups.items():
        cats = [x["category"] for x in rs]
        glist.append((gid, max(sorted(set(cats)), key=cats.count), rs))
    by = defaultdict(list)
    for g in glist:
        by[g[1]].append(g)
    rng = random.Random(seed)
    tr, va = [], []
    for c, gs in by.items():
        rng.shuffle(gs)
        total = sum(len(g[2]) for g in gs)
        target = max(1, int(total * val_frac))
        nval = 0
        for gid, cat, rs in gs:
            if nval < target:
                va += rs
                nval += len(rs)
            else:
                tr += rs
    return tr, va


class Head(nn.Module):
    def __init__(self, d=1024):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def stats(ys, ps):
    rel = np.abs(np.exp(ps) - np.exp(ys)) / np.exp(ys)
    return dict(n=len(ys), logmae=float(np.abs(ys - ps).mean()),
                rel_med=float(np.median(rel)), rel_mean=float(rel.mean()))


rows = [r for r in csv.DictReader(open(DATA))]
for r in rows:
    r["y"] = math.log(float(r["max_dim_m"]))
    dims = sorted([float(r["dim_h_m"]), float(r["dim_l_m"]), float(r["dim_w_m"])], reverse=True)
    r["r3"] = dims[2] / dims[0]
tr, va = split(rows)
gm = float(np.mean([r["y"] for r in tr]))
cm = defaultdict(list)
for r in tr:
    cm[r["category"]].append(r["y"])
cm = {c: float(np.mean(v)) for c, v in cm.items()}
ys = np.array([r["y"] for r in va])
base = np.array([cm.get(r["category"], gm) for r in va])
print(f"train {len(tr)} val {len(va)}", flush=True)
print("[baseline cat-mean] ", stats(ys, base), flush=True)

print("loading Hunyuan DINOv2 encoder...", flush=True)
pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("/root/autodl-tmp/cv/Hunyuan3D-2.1")
enc = pipe.conditioner.main_image_encoder
enc.model = enc.model.float().to(dev)
try:
    del pipe.model, pipe.vae
except Exception:
    pass
torch.cuda.empty_cache()
head = Head(1024).to(dev)
head.load_state_dict(torch.load(CKPT_B, map_location=dev)["head"])
head.eval()
tf = T.Compose([T.Resize(294), T.CenterCrop(294), T.ToTensor()])

preds = []
with torch.no_grad():
    for i, r in enumerate(va):
        try:
            img = Image.open(r["image"]).convert("RGB")
            x = tf(img).unsqueeze(0).to(dev)
            feat = enc(x, value_range=(0, 1))[:, 0].float()
            preds.append(float(head(feat)))
        except Exception as e:
            preds.append(gm)
            print("img fail", r["3dmodel_id"], repr(e)[:50], flush=True)
        if (i + 1) % 150 == 0:
            print(f"  {i+1}/{len(va)}", flush=True)
preds = np.array(preds)
print("[model B  ]         ", stats(ys, preds), flush=True)

# 厚/扁分组
r3 = np.array([r["r3"] for r in va])
thick = r3 >= 0.2
flat = ~thick
res = {"overall": {"baseline": stats(ys, base), "modelB": stats(ys, preds)}}
print(f"\n-- 厚物体(min/max>=0.2, n={thick.sum()}) --", flush=True)
print("  baseline", stats(ys[thick], base[thick]), flush=True)
print("  modelB  ", stats(ys[thick], preds[thick]), flush=True)
print(f"-- 扁物体(min/max<0.2, n={flat.sum()}) --", flush=True)
print("  baseline", stats(ys[flat], base[flat]), flush=True)
print("  modelB  ", stats(ys[flat], preds[flat]), flush=True)
res["thick"] = {"baseline": stats(ys[thick], base[thick]), "modelB": stats(ys[thick], preds[thick])}
res["flat"] = {"baseline": stats(ys[flat], base[flat]), "modelB": stats(ys[flat], preds[flat])}

# 逐类别
cats = defaultdict(list)
for j, r in enumerate(va):
    cats[r["category"]].append(j)
print("\n=== 逐类别 rel_med (model vs baseline) ===", flush=True)
percat = {}
nbeat = 0
for c, idxs in sorted(cats.items(), key=lambda kv: -len(kv[1])):
    idxs = np.array(idxs)
    if len(idxs) < 3:
        continue
    mb = stats(ys[idxs], preds[idxs])["rel_med"]
    bb = stats(ys[idxs], base[idxs])["rel_med"]
    percat[c] = {"n": len(idxs), "model": mb, "baseline": bb}
    nbeat += mb < bb
    print(f"  {c[:24]:24s} n={len(idxs):3d}  model={mb:.3f}  baseline={bb:.3f}  {'win' if mb<bb else 'LOSE'}", flush=True)
res["percat"] = percat
print(f"\nmodel beats baseline in {nbeat}/{len(percat)} categories", flush=True)
json.dump(res, open(OUT, "w"), indent=2)
print(f"saved {OUT}\nDONE", flush=True)
