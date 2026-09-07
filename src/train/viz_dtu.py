#!/usr/bin/env python3
"""DTU 尺度实验可视化对比：held-out scan 上 RGB | GT米制深度 | 原版预测(baseline) | 训练后预测。
三个深度图共用同一毫米色标 → 直观看出原版预测(baseline)尺度≈0(全暗)、训练后对上 GT 米制。"""
import sys, random
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "train"))
from zhfont import setup as _zh; _zh()   # 中文字体(macOS)
from model.vggt_scale_lora import VGGTScaleLoRA
from dtu_data import DtuSeqs
from safetensors.torch import load_file
from peft import set_peft_model_state_dict

ADAPTER = ROOT / "outputs/dtu_scale/lora_adapter/adapter_model.safetensors"
SCALEHEAD = ROOT / "outputs/dtu_scale/scale_head.pt"
N = 3


def pred(model, imgs, dev):
    with torch.no_grad():
        pr = model(imgs.to(dev))
    return pr["depth_cal"].squeeze(0).squeeze(-1).cpu().numpy()   # (S,H,W)


def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    all_scans = sorted(p.name for p in (ROOT/"data/3d_cv/DTU_MVS/Depths").glob("scan*_train"))
    val = DtuSeqs(res=224, scans=all_scans[16:])         # held-out
    imgs, dep, _, _, scan, sel = val.sample(N, rng=random.Random(2))
    gt = dep.numpy()                                     # (N,H,W) 米制 mm
    rgb = imgs.permute(0, 2, 3, 1).numpy()

    model = VGGTScaleLoRA().to(dev).eval()
    pf = pred(model, imgs, dev)                          # 冻结(尺度≈VGGT原始小值)
    sd = load_file(str(ADAPTER)); set_peft_model_state_dict(model.vggt, sd)
    model.scale.load_state_dict(torch.load(SCALEHEAD, map_location="cpu"))
    model = model.to(dev).eval()
    pt = pred(model, imgs, dev)                          # 训练后(米制)

    fig, ax = plt.subplots(N, 4, figsize=(14, 3.4 * N))
    cols = ["DTU RGB", "GT深度(mm)", "原版预测(baseline)", "训练后预测"]
    for i in range(N):
        m = gt[i] > 0
        vmin, vmax = np.percentile(gt[i][m], [2, 98])    # 共用毫米色标
        ax[i, 0].imshow(np.clip(rgb[i], 0, 1))
        ax[i, 1].imshow(np.where(m, gt[i], np.nan), cmap="turbo", vmin=vmin, vmax=vmax)
        im = ax[i, 2].imshow(pf[i], cmap="turbo", vmin=vmin, vmax=vmax)
        ax[i, 3].imshow(pt[i], cmap="turbo", vmin=vmin, vmax=vmax)
        rf = float(pf[i][m].mean()) / float(gt[i][m].mean())
        rt = float(pt[i][m].mean()) / float(gt[i][m].mean())
        for j in range(4):
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(cols[j], fontsize=12)
        ax[i, 2].set_xlabel(f"scale比={rf:.4f}")
        ax[i, 3].set_xlabel(f"scale比={rt:.3f}")
    fig.suptitle(f"DTU 尺度实验 ({scan} held-out): 同一毫米色标 — 原版(baseline)全暗(尺度≈0) vs 训练后对上GT",
                 y=0.99)
    fig.tight_layout()
    out = ROOT / "outputs/dtu_scale/dtu_compare.png"
    fig.savefig(out, dpi=110); plt.close(fig)
    print(f"[viz] saved {out}", flush=True)


if __name__ == "__main__":
    main()
