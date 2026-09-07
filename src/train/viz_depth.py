#!/usr/bin/env python3
"""可视化对比：held-out 验证序列上 RGB | GT深度 | 冻结baseline预测 | 训练后预测。
每个深度图各自按分位归一化(只比结构,因绝对尺度差异大)。
"""
import sys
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
from co3d_data import Co3dSeqs
from safetensors.torch import load_file
from peft import set_peft_model_state_dict

ADAPTER = ROOT / "outputs/lora_run_real/lora_adapter/adapter_model.safetensors"
SCALEHEAD = ROOT / "outputs/lora_run_real/scale_head.pt"
NV = 4


def norm(d, m):
    d = d.copy().astype(np.float32)
    v = d[m]
    if v.size < 10:
        return np.zeros_like(d)
    lo, hi = np.percentile(v, [2, 98])
    o = np.clip((d - lo) / (hi - lo + 1e-9), 0, 1)
    o[~m] = np.nan
    return o


def predict(model, imgs, dev):
    with torch.no_grad():
        pr = model(imgs.to(dev))
    return pr["depth_cal"].squeeze(0).squeeze(-1).cpu().numpy()   # (S,H,W)


def main():
    import argparse, random
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=str(ROOT / "outputs/lora_run_real"),
                    help="adapter 目录(含 lora_adapter/、scale_head.pt)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    adir = Path(args.adapter)
    out = Path(args.out) if args.out else adir / "depth_compare.png"

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    val = Co3dSeqs(ROOT / "data/3d_cv/CO3D_DIR", ROOT / "data/3d_cv/CO3D_ANNO_3cat",
                   split="test", res=224)
    b = val.sample(NV, rng=random.Random(7))
    imgs = b["images"]
    gt = b["gt_depth"].squeeze(0).squeeze(-1).numpy()   # (S,R,R)，已 mask(只物体)

    model = VGGTScaleLoRA().to(dev).eval()
    base = predict(model, imgs, dev)
    sd = load_file(str(adir / "lora_adapter" / "adapter_model.safetensors"))
    set_peft_model_state_dict(model.vggt, sd)
    model.scale.load_state_dict(torch.load(adir / "scale_head.pt", map_location="cpu"))
    model = model.to(dev).eval()
    trained = predict(model, imgs, dev)

    rgb = imgs.permute(0, 2, 3, 1).numpy()
    rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-9)
    cols = ["RGB", "GT depth", "原版VGGT(baseline)", "训练后 LoRA"]
    fig, ax = plt.subplots(NV, 4, figsize=(13, 3.1 * NV))
    for i in range(NV):
        # 各自在自己的有效区域归一(完整深度,不加训练用的 mask)
        ax[i, 0].imshow(rgb[i])
        ax[i, 1].imshow(norm(gt[i], np.isfinite(gt[i]) & (gt[i] > 0)), cmap="turbo")
        ax[i, 2].imshow(norm(base[i], np.isfinite(base[i]) & (base[i] > 0)), cmap="turbo")
        ax[i, 3].imshow(norm(trained[i], np.isfinite(trained[i]) & (trained[i] > 0)), cmap="turbo")
        for j in range(4):
            ax[i, j].axis("off")
            if i == 0:
                ax[i, j].set_title(cols[j], fontsize=12)
    fig.suptitle(f"held-out hydrant: depth (GT物体区域内自归一) — {adir.name}", y=0.995)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110); plt.close(fig)
    print(f"[viz] saved {out}")


if __name__ == "__main__":
    main()
