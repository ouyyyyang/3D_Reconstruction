"""
绝对尺度可视化: 米制坐标轴(轴=尺子)。
每类挑"误差接近该类中位"的代表性样本(诚实, 不挑离群)。
左=GT网格按预测最长边(米)缩放, 右=按真实最长边(米)缩放; 形状一致→唯一差别是整体大小→纯隔离绝对尺度。
共享坐标范围, 轴以米刻度, 标注尺寸+误差。预测=模型B(冻结Hunyuan DINOv2+Head)。
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["HY3DGEN_MODELS"] = "/root/autodl-tmp/cv"
import sys, csv, random
from collections import defaultdict
import numpy as np, torch, torch.nn as nn, trimesh
from PIL import Image
import torchvision.transforms as T
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
sys.path.insert(0, "./hy3dshape")
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

DATA = "/root/autodl-tmp/cv/abo/scale_dataset_clean.csv"
GLBROOT = "/root/autodl-tmp/cv/abo/glb"
CKPT_B = "/root/autodl-tmp/cv/scale_module/runs/hy_B_frozen/best.pt"
SAMPLE = "/root/autodl-tmp/cv/abo/sample_2000.csv"
OUT = "/root/autodl-tmp/cv/abo/phase1/abs_viz.png"
dev = "cuda"
WANT = ["CHAIR", "SOFA", "LAMP", "RUG", "TABLE", "WALL_ART"]
samplemap = {r["3dmodel_id"]: r for r in csv.DictReader(open(SAMPLE))}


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


rows = [r for r in csv.DictReader(open(DATA))]
tr, va = split(rows)
byc = defaultdict(list)
for r in va:
    mid = r["3dmodel_id"]
    if mid in samplemap and os.path.exists(os.path.join(GLBROOT, samplemap[mid]["path"])):
        byc[r["category"]].append(r)

print("load encoder+head...", flush=True)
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


@torch.no_grad()
def predict_max(imgpath):
    img = Image.open(imgpath).convert("RGB")
    x = tf(img).unsqueeze(0).to(dev)
    feat = enc(x, value_range=(0, 1))[:, 0].float()
    return float(np.exp(head(feat).item()))


def gtmax(r):
    return max(float(r["dim_h_m"]), float(r["dim_l_m"]), float(r["dim_w_m"]))


# 每类: 预测全部 → 取误差接近中位的代表
picks = []
for c in WANT:
    cand = byc.get(c, [])
    if not cand:
        continue
    scored = []
    for r in cand:
        try:
            p = predict_max(r["image"])
            scored.append((abs(p - gtmax(r)) / gtmax(r), p, r))
        except Exception:
            pass
    if not scored:
        continue
    scored.sort(key=lambda x: x[0])
    med = scored[len(scored) // 2]  # 中位误差代表
    picks.append(med)
    print(f"{c:10s} n={len(scored)} 类中位err={med[0]*100:.1f}% (pred={med[1]:.2f} gt={gtmax(med[2]):.2f})", flush=True)


def load_mesh(p):
    sc = trimesh.load(p, force="scene")
    return trimesh.util.concatenate([g for g in sc.geometry.values()])


def decimate(m, n=1500):
    if len(m.faces) <= n:
        return m
    try:
        return m.simplify_quadric_decimation(n)
    except Exception:
        idx = np.random.choice(len(m.faces), n, replace=False)
        return trimesh.Trimesh(vertices=m.vertices, faces=m.faces[idx], process=False)


def scaled_copy(m, target_longest):
    mm = m.copy()
    mm.apply_scale(target_longest / max(max(mm.extents), 1e-6))
    mm.apply_translation(-mm.centroid)
    return mm


def plot_mesh(ax, m, color, title, L):
    pc = Poly3DCollection(m.vertices[m.faces], alpha=0.6, facecolor=color, edgecolor="k", linewidths=0.05)
    ax.add_collection3d(pc)
    ax.set_xlim(-L, L)
    ax.set_ylim(-L, L)
    ax.set_zlim(-L, L)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title(title, fontsize=9)
    ax.view_init(elev=20, azim=45)


n = len(picks)
fig = plt.figure(figsize=(8, 3.2 * n))
for i, (err, pred, r) in enumerate(picks):
    cat = r["category"]
    gmx = gtmax(r)
    m = decimate(load_mesh(os.path.join(GLBROOT, samplemap[r["3dmodel_id"]]["path"])))
    L = max(pred, gmx) * 0.62
    axl = fig.add_subplot(n, 2, 2 * i + 1, projection="3d")
    plot_mesh(axl, scaled_copy(m, pred), "#4C9BE8", f"{cat}  PREDICTED\nlongest = {pred:.2f} m", L)
    axr = fig.add_subplot(n, 2, 2 * i + 2, projection="3d")
    plot_mesh(axr, scaled_copy(m, gmx), "#7BC47F", f"{cat}  GT (true)\nlongest = {gmx:.2f} m  |  err {err*100:.1f}%", L)

plt.suptitle("Absolute-scale module: predicted vs true metric size (same shape, axes in meters)", fontsize=11, y=1.002)
plt.tight_layout()
plt.savefig(OUT, dpi=120, bbox_inches="tight")
print("saved", OUT, "\nDONE", flush=True)
