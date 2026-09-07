#!/usr/bin/env python3
"""纹理鲁棒性实验共享件：模型加载（frozen / LoRA adapter，同一实例用
disable_adapter 取 frozen 目标）、数据批提供（Co3D/DTU/Dog）、si 深度误差。"""
import sys, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for p in [ROOT / "src", ROOT / "src" / "exp", ROOT / "src" / "train",
          ROOT / "external" / "vggt"]:
    sys.path.insert(0, str(p))
from model.vggt_scale_lora import VGGTScaleLoRA          # noqa
from vggt.utils.load_fn import load_and_preprocess_images  # noqa
from losses import si_log_loss                            # noqa
from texture_degrade import degrade                       # noqa

DEV = torch.device("cuda" if torch.cuda.is_available()
                   else ("mps" if torch.backends.mps.is_available() else "cpu"))

# DTU 训练/评测 scan 划分（held-out 用于纹理鲁棒性 & 尺度分析；训练绝不碰）
DTU_EVAL_SCANS = ["scan10_train", "scan11_train", "scan12_train", "scan13_train"]


def dtu_train_scans():
    from dtu_data import DTU
    alls = sorted(p.name for p in (DTU / "Depths").glob("scan*_train"))
    return [s for s in alls if s not in DTU_EVAL_SCANS]


def load_wrapper(adapter_pt=None, r=8, dev=DEV):
    """构造 VGGTScaleLoRA；若给 adapter_pt 则把可训练权重(LoRA+ScaleHead)载入。
    返回的实例：用 disable_adapter() 即得 frozen 基座；启用即 LoRA。"""
    m = VGGTScaleLoRA(r=r, lora=True, enable_point=False, enable_track=False)
    if adapter_pt and Path(adapter_pt).exists():
        sd = torch.load(adapter_pt, map_location="cpu")
        miss, unexp = m.load_state_dict(sd, strict=False)
        loaded = len(sd) - len(unexp)
        print(f"[load] adapter {adapter_pt}: 载入 {loaded}/{len(sd)} 张量 "
              f"(unexpected={len(unexp)})", flush=True)
    return m.to(dev).eval()


@torch.no_grad()
def frozen_depth(model, images):
    """同一实例禁用 LoRA → frozen 基座深度（干净输入目标）。"""
    with model.vggt.disable_adapter():
        return model(images)["depth"].detach()


@torch.no_grad()
def predict_depth(model, images, use_adapter=True):
    if use_adapter:
        return model(images)["depth"].detach()
    with model.vggt.disable_adapter():
        return model(images)["depth"].detach()


@torch.no_grad()
def predict_depth_extr(model, images, use_adapter=True):
    """返回 (depth(1,S,H,W,1), extrinsic(1,S,3,4))。"""
    if use_adapter:
        pr = model(images)
    else:
        with model.vggt.disable_adapter():
            pr = model(images)
    return pr["depth"].detach(), pr["extrinsic"].detach()


def pose_drift(extr_a, extr_b):
    """两组外参的平均漂移：旋转(Frobenius) + 平移(L2，VGGT 归一化单位)。"""
    a = extr_a.float().reshape(-1, 3, 4); b = extr_b.float().reshape(-1, 3, 4)
    rot = (a[:, :3, :3] - b[:, :3, :3]).flatten(1).norm(dim=1).mean()
    trans = (a[:, :3, 3] - b[:, :3, 3]).norm(dim=1).mean()
    return float(rot), float(trans)


# ---------- 数据批：统一产出 (images(N,3,R,R)[0,1], gt_depth(1,N,R,R,1)|None, mask(1,N,R,R)) ----------

def co3d_batches(n_batches, n_views, split="test", res=224, seed=0):
    from co3d_data import Co3dSeqs
    ds = Co3dSeqs("data/3d_cv/CO3D_DIR", "data/3d_cv/CO3D_ANNO_3cat", split=split, res=res)
    rng = random.Random(seed)
    for _ in range(n_batches):
        b = ds.sample(n_views, rng=rng)
        yield b["images"], b["gt_depth"], b["mask"], b["seq"]


def dtu_batches(n_batches, n_views, scans, res=224, seed=0):
    from dtu_data import DtuSeqs
    ds = DtuSeqs(res=res, scans=scans)
    rng = random.Random(seed)
    for _ in range(n_batches):
        imgs, deps, ext, intr, scan, sel = ds.sample(n_views, rng=rng)
        gt = deps[None, ..., None]                 # (1,N,R,R,1) mm
        mask = (deps > 0)[None]                    # (1,N,R,R)
        yield imgs, gt, mask, scan


def dog_images(n_views=4, res=224):
    paths = sorted((ROOT / "data/dog/data_image/Dog_RGB").glob("*.JPG"))
    idx = torch.linspace(0, len(paths) - 1, n_views).round().int().tolist()
    sel = [paths[i] for i in idx]
    imgs = load_and_preprocess_images([str(p) for p in sel])
    imgs = F.interpolate(imgs, size=(res, res), mode="bilinear", align_corners=False)
    return imgs, [p.name for p in sel]


def si_err(pred, gt, mask, dev=DEV, lam=1.0):
    """标量 si-log 深度误差（越小越好）。lam=1.0 → 完全尺度不变(去全局尺度,纯形状)。"""
    if not torch.is_tensor(gt):
        return float("nan")
    return float(si_log_loss(pred.to(dev), gt.to(dev), mask.to(dev), lam=lam))
