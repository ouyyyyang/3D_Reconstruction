#!/usr/bin/env python3
"""数据增强创新（叠加在 VGGT 内置 cojitter/color_jitter 之上）：
  1. 少视角采样 sample_views：从序列随机取 N∈{3,6,9,12}
  2. 视角丢弃 view_dropout：训练时随机丢一部分视角
  3. 域随机化 domain_randomize：模拟手机/弱纹理域（JPEG、模糊、曝光、低对比、
     随机低纹理 patch）—— 提升弱纹理鲁棒（任务书"纹理缺失"）

输入图张量约定：(S,3,H,W) float 0..1。
"""
import random
import torch
import torch.nn.functional as F


def sample_views(num_total, choices=(3, 6, 9, 12), rng=random):
    n = rng.choice([c for c in choices if c <= num_total] or [min(choices)])
    idx = sorted(rng.sample(range(num_total), min(n, num_total)))
    return idx


def view_dropout(idx, max_ratio=0.3, rng=random):
    if len(idx) <= 3:
        return idx
    k = rng.randint(0, int(len(idx) * max_ratio))
    if k == 0:
        return idx
    drop = set(rng.sample(range(len(idx)), k))
    keep = [v for i, v in enumerate(idx) if i not in drop]
    return keep if len(keep) >= 3 else idx


def _rand_patches_lowtexture(img, rng, max_patches=3):
    """随机贴几块低纹理(近均匀)patch，模拟弱纹理表面。img:(3,H,W)"""
    _, H, W = img.shape
    out = img.clone()
    for _ in range(rng.randint(0, max_patches)):
        ph, pw = rng.randint(H // 8, H // 3), rng.randint(W // 8, W // 3)
        y, x = rng.randint(0, H - ph), rng.randint(0, W - pw)
        base = out[:, y:y + ph, x:x + pw].mean(dim=(1, 2), keepdim=True)
        noise = (torch.randn(3, ph, pw, device=img.device) * 0.02)
        out[:, y:y + ph, x:x + pw] = (base + noise).clamp(0, 1)
    return out


def domain_randomize(images, rng=random, p=0.8):
    """images:(S,3,H,W). 逐视角概率性施加域随机化。"""
    S = images.shape[0]
    out = images.clone()
    for s in range(S):
        if rng.random() > p:
            continue
        im = out[s]
        # 曝光/对比
        im = (im * rng.uniform(0.7, 1.3)).clamp(0, 1)
        im = ((im - 0.5) * rng.uniform(0.6, 1.2) + 0.5).clamp(0, 1)
        # 高斯模糊（近似：下采样再上采样）
        if rng.random() < 0.4:
            sc = rng.choice([0.5, 0.7])
            h, w = im.shape[1], im.shape[2]
            im = F.interpolate(im[None], scale_factor=sc, mode="bilinear",
                               align_corners=False)
            im = F.interpolate(im, size=(h, w), mode="bilinear",
                               align_corners=False)[0]
        # JPEG 噪声（加性近似）
        if rng.random() < 0.4:
            im = (im + torch.randn_like(im) * rng.uniform(0.005, 0.03)).clamp(0, 1)
        # 弱纹理 patch
        if rng.random() < 0.5:
            im = _rand_patches_lowtexture(im, rng)
        out[s] = im
    return out


if __name__ == "__main__":
    rng = random.Random(0)
    idx = sample_views(20, rng=rng)
    print("sample_views(20) ->", idx)
    print("view_dropout ->", view_dropout(idx, rng=rng))
    x = torch.rand(4, 3, 64, 80)
    y = domain_randomize(x, rng=rng)
    ok = (y.shape == x.shape and torch.isfinite(y).all()
          and float(y.min()) >= 0 and float(y.max()) <= 1)
    print(f"domain_randomize shape={tuple(y.shape)} range=[{y.min():.3f},{y.max():.3f}]")
    print("SELFTEST", "PASS" if ok else "FAIL")
