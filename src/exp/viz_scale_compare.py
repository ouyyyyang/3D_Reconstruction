#!/usr/bin/env python3
"""尺度模糊的诚实可视化（vs 原模型 baselineVGGT）。
展示三件事，不夸大：
  1) baselineVGGT 输出是无量纲的(形状对，尺度未知)——同一深度图按"自身尺度"看正常，
     按 GT 米制(mm)色标看几乎全黑(≈0 vs 数百 mm) = 尺度模糊。
  2) 乘一个全局常数即可标定到米制(在域内对上 GT)。
  3) **诚实的坑**：这个所需尺度跨所有 scan 近乎恒定(log std 0.053)，一个无视图像的
     常数预测器 held-out 误差 0.076 < 前作 ScaleHead 0.122 → "解尺度"实为记常数。
用法: python viz_scale_compare.py --out outputs/exp_v2/scale_ambiguity_compare.png
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
import robustness_common as rc

ROOT = Path(__file__).resolve().parents[2]


def dmap(d, vmin, vmax):
    import matplotlib.cm as cm
    return cm.turbo(np.clip((d - vmin) / (vmax - vmin + 1e-9), 0, 1))[..., :3]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/exp_v2/scale_ambiguity_compare.png")
    args = ap.parse_args()
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    model = rc.load_wrapper(adapter_pt=None)            # baselineVGGT(原型)
    scans = rc.DTU_EVAL_SCANS[:2]
    rows = []
    for sc in scans:
        for imgs, gt, mask, name in rc.dtu_batches(1, 1, scans=[sc], seed=3):
            raw = rc.predict_depth(model, imgs.to(rc.DEV), use_adapter=False)[0, 0, ..., 0].cpu().numpy()
            gtd = gt[0, 0, ..., 0].numpy(); m = gtd > 0
            fitted = float(np.median(gtd[m]) / np.median(raw[m]))
            rows.append((name, imgs[0].permute(1, 2, 0).numpy(), gtd, raw, fitted, m)); break

    # 读尺度分析结论
    sa = json.loads((ROOT / "outputs/exp_v2/scale_analysis.json").read_text())
    std = sa["log_scale_needed"]["all_std"]
    cp = sa["constant_predictor"]["heldout_abs_log_error"]

    fig, axes = plt.subplots(len(rows), 5, figsize=(18, 3.6 * len(rows)))
    if len(rows) == 1:
        axes = axes[None]
    titles = ["RGB", "GT depth (mm)", "baselineVGGT raw\n(自身尺度,形状对)",
              "baselineVGGT raw\n(放到GT mm色标→全黑=尺度未知)", "× 全局常数 → 标定到 mm"]
    for r, (name, rgb, gtd, raw, fitted, m) in enumerate(rows):
        vmin, vmax = np.percentile(gtd[m], [3, 97])           # GT mm 色标
        rmin, rmax = np.percentile(raw, [3, 97])              # raw 自身色标
        cal = raw * fitted
        ims = [np.clip(rgb, 0, 1), dmap(gtd, vmin, vmax), dmap(raw, rmin, rmax),
               dmap(raw, vmin, vmax), dmap(cal, vmin, vmax)]
        for c in range(5):
            axes[r, c].imshow(ims[c]); axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=10)
        axes[r, 0].set_ylabel(name, fontsize=9)
        axes[r, 4].set_xlabel(f"fitted scale ≈ {fitted:.0f}×", fontsize=9)
    fig.suptitle(
        f"尺度模糊（vs 原模型 baselineVGGT）：VGGT 输出无量纲——形状对、尺度未知；乘一个全局常数即可标到米制。"
        f"\n但该常数跨所有 DTU scan 近乎恒定 (log std={std:.3f})，无视图像的常数预测器 held-out 误差 {cp:.3f} "
        f"< 前作 ScaleHead 0.122 → 所谓'解尺度模糊'实为记数据集常数，非从图像推断（诚实结论）。",
        fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120); plt.close(fig)
    print(f"[viz-scale] → {args.out}")


if __name__ == "__main__":
    main()
