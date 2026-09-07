#!/usr/bin/env python3
"""可视化微调前/后的 3D 建模差别：同一序列，冻结 VGGT vs 训练后 LoRA，
各自 VGGT→深度→反投影融合点云，并排渲染(多角度)。
"""
import sys, random
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "train"))
sys.path.insert(0, str(ROOT / "external" / "vggt"))
from zhfont import setup as _zh; _zh()   # 中文字体(macOS)
from model.vggt_scale_lora import VGGTScaleLoRA
from co3d_data import Co3dSeqs
from vggt.utils.geometry import unproject_depth_map_to_point_map
from safetensors.torch import load_file
from peft import set_peft_model_state_dict

ADAPTER = ROOT / "outputs/lora_run_real/lora_adapter/adapter_model.safetensors"
SCALEHEAD = ROOT / "outputs/lora_run_real/scale_head.pt"
NV = 6


def cloud(model, imgs, dev):
    with torch.no_grad():
        pr = model(imgs.to(dev))
    depth = pr["depth_cal"].squeeze(0).detach().float().cpu().numpy()       # (S,H,W,1)
    extr = pr["extrinsic"].squeeze(0).detach().float().cpu().numpy()        # (S,3,4)
    intr = pr["intrinsic"].squeeze(0).detach().float().cpu().numpy()        # (S,3,3)
    conf = pr["depth_conf"].squeeze(0).detach().float().cpu().numpy()       # (S,H,W)
    pts = unproject_depth_map_to_point_map(depth, extr, intr)               # (S,H,W,3)
    cols = np.transpose(imgs.numpy(), (0, 2, 3, 1))                         # (S,H,W,3)
    thr = np.percentile(conf, 50)
    P, C = [], []
    for s in range(depth.shape[0]):
        m = (conf[s] > thr) & np.isfinite(pts[s]).all(-1) & (depth[s, ..., 0] > 0)
        P.append(pts[s][m]); C.append(np.clip(cols[s][m], 0, 1))
    return np.concatenate(P), np.concatenate(C)


def render(ax, P, C, title):
    # 去离群 + 居中归一(只比结构)
    c = np.median(P, 0); P = P - c
    s = np.percentile(np.linalg.norm(P, axis=1), 95) + 1e-9
    keep = np.linalg.norm(P, axis=1) < s * 1.5
    P, C = P[keep], C[keep]
    n = min(30000, len(P)); idx = np.random.choice(len(P), n, replace=False)
    ax.scatter(P[idx, 0], P[idx, 1], P[idx, 2], s=0.6, c=C[idx])
    ax.set_title(title, fontsize=11); ax.set_axis_off()


def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    val = Co3dSeqs(ROOT / "data/3d_cv/CO3D_DIR", ROOT / "data/3d_cv/CO3D_ANNO_3cat",
                   split="test", res=224)
    b = val.sample(NV, rng=random.Random(7)); imgs = b["images"]

    model = VGGTScaleLoRA().to(dev).eval()
    Pb, Cb = cloud(model, imgs, dev)
    print(f"[viz] 冻结点云 {len(Pb)} 点", flush=True)
    sd = load_file(str(ADAPTER)); set_peft_model_state_dict(model.vggt, sd)
    model.scale.load_state_dict(torch.load(SCALEHEAD, map_location="cpu"))
    model = model.to(dev).eval()
    Pt, Ct = cloud(model, imgs, dev)
    print(f"[viz] 训练后点云 {len(Pt)} 点", flush=True)

    fig = plt.figure(figsize=(12, 8))
    for r, (az, el) in enumerate([(0, 90), (60, 20)]):
        for cc, (P, C, name) in enumerate([(Pb, Cb, "原版VGGT(baseline)"), (Pt, Ct, "LoRA trained")]):
            ax = fig.add_subplot(2, 2, r * 2 + cc + 1, projection="3d")
            render(ax, P, C, name + f"  v{r}")
            ax.view_init(elev=el, azim=az)
    fig.suptitle("微调前/后 3D 建模对比 (held-out hydrant; 同输入)", y=0.99)
    fig.tight_layout()
    out = ROOT / "outputs/lora_run_real/recon_compare.png"
    fig.savefig(out, dpi=120); plt.close(fig)
    print(f"[viz] saved {out}")


if __name__ == "__main__":
    main()
