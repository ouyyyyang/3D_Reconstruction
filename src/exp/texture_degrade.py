#!/usr/bin/env python3
"""纹理退化算子 T(img, level)（数据增强创新 / 纹理缺失实验核心）。

低频(结构)/高频(纹理)分解：deg = base + keep·(img-base)，base=高斯模糊。
随 level↑：保留的高频(纹理)↓、去饱和↑、全局对比↓、模糊σ↑。
目的：单调地"抹掉纹理、保住粗结构/轮廓"——经典特征匹配(SIFT)会迅速失效，
而 VGGT 的学习先验仍可从明暗/轮廓恢复几何。这是"VGGT 优于经典""且可微调增强"的实验载体。

输入/输出：torch.Tensor，(...,3,H,W)，值域[0,1]。
- degrade(img, level): 确定版（评测用），level∈{0..LEVELS}。
- random_degrade(img): 随机版（训练增强用），返回 (deg, level_float)。
"""
import torch
import torch.nn.functional as F

LEVELS = 4
# 各 level 的高频保留比例 / 去饱和 / 对比保留 / 模糊σ(像素)
_KEEP     = [1.00, 0.55, 0.30, 0.13, 0.00]
_DESAT    = [0.00, 0.25, 0.50, 0.75, 1.00]
_CONTRAST = [1.00, 0.88, 0.74, 0.58, 0.42]
_SIGMA    = [0.80, 1.20, 1.80, 2.60, 3.40]


def _gauss_kernel1d(sigma, device, dtype):
    radius = max(1, int(round(3.0 * sigma)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-(x ** 2) / (2 * sigma * sigma))
    return (k / k.sum()), radius


def gaussian_blur(img, sigma):
    """对 (...,3,H,W) 做可分离高斯模糊（reflect padding，逐通道）。"""
    shp = img.shape
    x = img.reshape(-1, shp[-3], shp[-2], shp[-1])  # (B,3,H,W)
    B, C = x.shape[0], x.shape[1]
    k, r = _gauss_kernel1d(sigma, x.device, x.dtype)
    kh = k.view(1, 1, -1, 1).repeat(C, 1, 1, 1)
    kw = k.view(1, 1, 1, -1).repeat(C, 1, 1, 1)
    x = F.pad(x, (0, 0, r, r), mode="reflect")
    x = F.conv2d(x, kh, groups=C)
    x = F.pad(x, (r, r, 0, 0), mode="reflect")
    x = F.conv2d(x, kw, groups=C)
    return x.reshape(shp)


def _luma(img):
    w = torch.tensor([0.299, 0.587, 0.114], device=img.device, dtype=img.dtype)
    shp = img.shape
    x = img.reshape(-1, 3, shp[-2], shp[-1])
    g = (x * w.view(1, 3, 1, 1)).sum(1, keepdim=True).expand(-1, 3, -1, -1)
    return g.reshape(shp)


def _apply(img, keep, desat, contrast, sigma):
    base = gaussian_blur(img, sigma)          # 低频结构
    detail = img - base                        # 高频纹理
    out = base + keep * detail                 # 抹纹理
    g = _luma(out)
    out = (1 - desat) * out + desat * g        # 去饱和
    dims = (-1, -2, -3)
    mean = out.mean(dim=dims, keepdim=True)
    out = mean + contrast * (out - mean)       # 降对比
    return out.clamp(0.0, 1.0)


def degrade(img, level):
    """确定性退化，level∈{0..LEVELS}。level=0 即恒等(近似)。"""
    level = int(max(0, min(LEVELS, level)))
    if level == 0:
        return img.clamp(0, 1)
    return _apply(img, _KEEP[level], _DESAT[level], _CONTRAST[level], _SIGMA[level])


def degrade_frac(img, t):
    """连续退化，t∈[0,1]，在离散表上线性插值（训练增强用）。"""
    t = float(max(0.0, min(1.0, t)))
    f = t * LEVELS
    i = int(f); j = min(i + 1, LEVELS); a = f - i
    keep = (1 - a) * _KEEP[i] + a * _KEEP[j]
    desat = (1 - a) * _DESAT[i] + a * _DESAT[j]
    contrast = (1 - a) * _CONTRAST[i] + a * _CONTRAST[j]
    sigma = (1 - a) * _SIGMA[i] + a * _SIGMA[j]
    if t < 1e-3:
        return img.clamp(0, 1)
    return _apply(img, keep, desat, contrast, sigma)


def random_degrade(img, rng=None, p_identity=0.25):
    """训练增强：以 p_identity 概率恒等(保住干净行为)，否则随机强度退化。
    返回 (deg_img, t)；t 为采用的退化强度[0,1]。"""
    import random as _r
    rng = rng or _r
    if rng.random() < p_identity:
        return img.clamp(0, 1), 0.0
    t = rng.uniform(0.15, 1.0)
    # 轻微随机抖动各参数，增加多样性
    jitter = 1.0 + rng.uniform(-0.1, 0.1)
    out = degrade_frac(img, min(1.0, t * jitter))
    return out, t


if __name__ == "__main__":
    import sys, numpy as np
    from pathlib import Path
    torch.manual_seed(0)
    x = torch.rand(2, 3, 64, 64)
    for L in range(LEVELS + 1):
        y = degrade(x, L)
        det = (x - gaussian_blur(x, _SIGMA[max(L,1)])).abs().mean()
        retained = (y - gaussian_blur(y, _SIGMA[max(L,1)])).abs().mean()
        assert y.shape == x.shape and float(y.min()) >= 0 and float(y.max()) <= 1
        print(f"L{L}: keep={_KEEP[L]:.2f} 高频残留(相对)~{float(retained/ (det+1e-9)):.2f} "
              f"range[{float(y.min()):.2f},{float(y.max()):.2f}]")
    yd, t = random_degrade(x)
    print(f"random_degrade t={t:.3f} shape={tuple(yd.shape)}")
    # 单调性：level↑ → 与原图差异↑（纹理被抹）
    diffs = [float((degrade(x, L) - x).abs().mean()) for L in range(LEVELS + 1)]
    mono = all(diffs[i] <= diffs[i+1] + 1e-6 for i in range(LEVELS))
    print("level→diff:", [round(d, 4) for d in diffs], "单调↑:", mono)

    # 可选：对真实 Dog 图存一张退化条
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        from PIL import Image
        p = sorted(Path("data/dog/data_image/Dog_RGB").glob("*.JPG"))
        if p:
            im = Image.open(p[0]).convert("RGB").resize((256, 192))
            t0 = torch.from_numpy(np.asarray(im)).permute(2,0,1).float()/255.
            fig, ax = plt.subplots(1, LEVELS+1, figsize=(3*(LEVELS+1), 3))
            for L in range(LEVELS+1):
                ax[L].imshow(degrade(t0, L).permute(1,2,0).numpy()); ax[L].axis("off")
                ax[L].set_title(f"L{L}")
            Path("outputs/exp_v2").mkdir(parents=True, exist_ok=True)
            fig.tight_layout(); fig.savefig("outputs/exp_v2/degrade_strip.png", dpi=110)
            print("退化条 → outputs/exp_v2/degrade_strip.png")
    except Exception as e:
        print("退化条跳过:", e)
    print("SELFTEST PASS" if mono else "SELFTEST CHECK")
