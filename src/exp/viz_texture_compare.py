#!/usr/bin/env python3
"""定性图(对真值版，避免用 baseline 自身当答案的循环)：
纹理抹平后，给同一张"难图"，baselineVGGT vs M3 谁重建得更接近**数据集真值GT**？
每行一个 held-out DTU scan，4 列：
  ① 纹理抹平输入(L4) | ② 数据集真值GT深度 | ③ baselineVGGT 重建 | ④ M3 重建
③④都是从①重建的，已各自按中位数对齐到 GT 尺度(去掉尺度模糊干扰)，同一色标。
看 ③④ 谁更像 ②(真值)；左下角是对真值的尺度不变误差(越小越好)。
用法: python viz_texture_compare.py --adapter outputs/exp_v2/m3/adapter_last.pt --out outputs/exp_v2/texture_depth_compare_m3.png
"""
import argparse, sys
from pathlib import Path
import numpy as np
import torch
import robustness_common as rc
from texture_degrade import degrade, LEVELS

ROOT = Path(__file__).resolve().parents[2]
EPS = 1e-3


def turbo_masked(d, vmin, vmax, m):
    import matplotlib.cm as cm
    rgb = cm.turbo(np.clip((d - vmin) / (vmax - vmin + 1e-9), 0, 1))[..., :3]
    rgb[~m] = 0.12                                   # 无效区涂深灰
    return rgb


def si_err(pred, gt, m):
    d = np.log(np.clip(pred[m], EPS, None)) - np.log(np.clip(gt[m], EPS, None))
    return float((d ** 2).mean() - (d.mean() ** 2))   # 完全尺度不变(λ=1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="outputs/exp_v2/m3/adapter_last.pt")
    ap.add_argument("--out", default="outputs/exp_v2/texture_depth_compare_m3.png")
    ap.add_argument("--tuned_name", default="M3")
    args = ap.parse_args()
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    model = rc.load_wrapper(adapter_pt=args.adapter)
    # 用 DTU held-out 两个 scan（有干净米制真值，效果最清楚）
    rows = []
    for sc in rc.DTU_EVAL_SCANS[:2]:
        for imgs, gt, mask, name in rc.dtu_batches(1, 1, scans=[sc], seed=5):
            imgs = imgs.to(rc.DEV); deg = degrade(imgs, LEVELS)
            with model.vggt.disable_adapter():
                base = model(deg)["depth"][0, 0, ..., 0].cpu().numpy()
            m3 = model(deg)["depth"][0, 0, ..., 0].cpu().numpy()
            gtd = gt[0, 0, ..., 0].numpy(); m = gtd > 0
            ba = base * (np.median(gtd[m]) / np.median(base[m]))   # 对齐到 GT 尺度
            ma = m3 * (np.median(gtd[m]) / np.median(m3[m]))
            rows.append((name, deg[0].permute(1, 2, 0).cpu().numpy(), gtd, ba, ma, m,
                         si_err(ba, gtd, m), si_err(ma, gtd, m)))
            break

    fig, axes = plt.subplots(len(rows), 4, figsize=(15, 3.8 * len(rows)))
    if len(rows) == 1:
        axes = axes[None]
    titles = ["① 纹理抹平输入(L4)", "② 数据集真值 GT", "③ baselineVGGT 重建", f"④ {args.tuned_name} 重建"]
    for r, (name, rgbd, gtd, ba, ma, m, eb, em) in enumerate(rows):
        vmin, vmax = np.percentile(gtd[m], [3, 97])
        ims = [np.clip(rgbd, 0, 1), turbo_masked(gtd, vmin, vmax, m),
               turbo_masked(ba, vmin, vmax, m), turbo_masked(ma, vmin, vmax, m)]
        for c in range(4):
            axes[r, c].imshow(ims[c]); axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=12)
        axes[r, 0].set_ylabel(name, fontsize=10)
        axes[r, 2].set_xlabel(f"对真值误差 {eb:.4f}", fontsize=11)
        axes[r, 3].set_xlabel(f"对真值误差 {em:.4f}  ↓更小=更好", fontsize=11, color="green")
    fig.suptitle("纹理抹平后，给同一张难图：③ baselineVGGT vs ④ "
                 f"{args.tuned_name} 谁重建得更接近②真值？ {args.tuned_name} 误差更小=对纹理缺失更鲁棒(DTU held-out)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120); plt.close(fig)
    print(f"[viz] → {args.out}  err_base→{[round(r[6],4) for r in rows]} err_{args.tuned_name}→{[round(r[7],4) for r in rows]}")


if __name__ == "__main__":
    main()
