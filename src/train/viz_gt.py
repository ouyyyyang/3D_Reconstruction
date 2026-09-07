#!/usr/bin/env python3
"""看数据集 GT 质量：Co3D 与 DTU 的 (RGB + GT深度) 各抽几组。
不跑模型，纯读数据。GT 深度按分位归一着色，无效像素留白(看空洞/噪声)。"""
import sys, random
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "train"))
from zhfont import setup as _zh; _zh()   # 中文字体(macOS)
from co3d_data import Co3dSeqs
from dtu_data import DtuSeqs

N = 3


def dnorm(d):
    d = d.astype(np.float32); m = np.isfinite(d) & (d > 0)
    o = np.full_like(d, np.nan)
    if m.sum() > 10:
        lo, hi = np.percentile(d[m], [2, 98])
        o[m] = np.clip((d[m] - lo) / (hi - lo + 1e-9), 0, 1)
    return o


def main():
    # Co3D (训练集)
    co = Co3dSeqs(ROOT/"data/3d_cv/CO3D_DIR", ROOT/"data/3d_cv/CO3D_ANNO_3cat",
                  split="train", res=224)
    cb = co.sample(N, rng=random.Random(1))
    co_rgb = cb["images"].permute(0, 2, 3, 1).numpy()
    co_d = cb["gt_depth"].squeeze(0).squeeze(-1).numpy()      # (N,H,W)
    # DTU
    dt = DtuSeqs(res=224)
    di, dd, *_ = dt.sample(N, rng=random.Random(1))
    dt_rgb = di.permute(0, 2, 3, 1).numpy()
    dd = dd.numpy()

    fig, ax = plt.subplots(N, 4, figsize=(14, 3.3 * N))
    titles = ["Co3D RGB", "Co3D GT深度", "DTU RGB", "DTU GT深度(米制)"]
    for i in range(N):
        ax[i, 0].imshow(np.clip(co_rgb[i], 0, 1))
        ax[i, 1].imshow(dnorm(co_d[i]), cmap="turbo")
        ax[i, 2].imshow(np.clip(dt_rgb[i], 0, 1))
        ax[i, 3].imshow(dnorm(dd[i]), cmap="turbo")
        for j in range(4):
            ax[i, j].axis("off")
            if i == 0:
                ax[i, j].set_title(titles[j], fontsize=12)
        # 标注 GT 有效率
        cv = 100 * (np.isfinite(co_d[i]) & (co_d[i] > 0)).mean()
        dv = 100 * (dd[i] > 0).mean()
        ax[i, 1].set_xlabel(f"有效{cv:.0f}%"); ax[i, 1].axis("on"); ax[i, 1].set_xticks([]); ax[i, 1].set_yticks([])
        ax[i, 3].set_xlabel(f"有效{dv:.0f}%"); ax[i, 3].axis("on"); ax[i, 3].set_xticks([]); ax[i, 3].set_yticks([])
    fig.suptitle("数据集 GT 质量: Co3D vs DTU (深度图各自归一着色, 留白=无效/空洞)", y=0.99)
    fig.tight_layout()
    out = ROOT / "outputs/gt_quality.png"
    fig.savefig(out, dpi=110); plt.close(fig)
    print(f"[viz] saved {out}")


if __name__ == "__main__":
    main()
