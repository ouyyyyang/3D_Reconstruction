#!/usr/bin/env python3
"""冒烟：验证 VGGTScaleLoRA 在 MPS 上 (1) 加载、(2) frozen 前向计时、
(3) disable_adapter 蒸馏路径可跑、(4) 一步蒸馏训练梯度流到 LoRA、(5) 峰值显存。
为训练/评测脚本标定时间与显存预算。"""
import sys, time, math
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "exp"))
sys.path.insert(0, str(ROOT / "src" / "train"))
sys.path.insert(0, str(ROOT / "external" / "vggt"))
from model.vggt_scale_lora import VGGTScaleLoRA           # noqa
from vggt.utils.load_fn import load_and_preprocess_images  # noqa
from losses import si_log_loss                             # noqa
from texture_degrade import degrade                        # noqa
import torch.nn.functional as F


def mem_gb():
    try:
        return torch.mps.driver_allocated_memory() / 1e9
    except Exception:
        return float("nan")


def main():
    V = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    R = int(sys.argv[2]) if len(sys.argv) > 2 else 224
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[sanity] dev={dev} views={V} res={R}", flush=True)

    t0 = time.time()
    model = VGGTScaleLoRA(r=8, lora=True, enable_point=False, enable_track=False).to(dev)
    model.eval()
    tr, tot = model.num_trainable()
    print(f"[sanity] 加载 {time.time()-t0:.1f}s  可训练 {tr:,}/{tot:,} "
          f"({100*tr/tot:.3f}%)  显存~{mem_gb():.1f}GB", flush=True)

    paths = sorted((ROOT / "data/dog/data_image/Dog_RGB").glob("*.JPG"))
    sel = [paths[i] for i in torch.linspace(0, len(paths)-1, V).round().int().tolist()]
    imgs = load_and_preprocess_images([str(p) for p in sel])
    imgs = F.interpolate(imgs, size=(R, R), mode="bilinear", align_corners=False).to(dev)
    print(f"[sanity] imgs={tuple(imgs.shape)}", flush=True)

    # (2) frozen 前向计时（disable_adapter + no_grad）
    for i in range(2):
        t0 = time.time()
        with torch.no_grad(), model.vggt.disable_adapter():
            pf = model(imgs)
        torch.mps.synchronize() if dev.type == "mps" else None
        print(f"[sanity] frozen fwd #{i} {time.time()-t0:.2f}s "
              f"depth={tuple(pf['depth'].shape)} mean={float(pf['depth'].mean()):.3f} "
              f"显存~{mem_gb():.1f}GB", flush=True)
    target = pf["depth"].detach()

    # (3)(4) 一步蒸馏训练：degraded 前向(grad) vs frozen-clean target
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    deg = degrade(imgs, 3)
    t0 = time.time()
    pr = model(deg)
    loss = si_log_loss(pr["depth"], target, torch.ones_like(target[..., 0], dtype=torch.bool))
    opt.zero_grad(); loss.backward()
    gnorm = math.sqrt(sum(float(p.grad.pow(2).sum())
                          for p in model.trainable_parameters() if p.grad is not None))
    opt.step()
    torch.mps.synchronize() if dev.type == "mps" else None
    print(f"[sanity] 蒸馏训练步 {time.time()-t0:.2f}s  loss={float(loss):.4f} "
          f"|grad|={gnorm:.3e}  峰值显存~{mem_gb():.1f}GB", flush=True)
    ok = gnorm > 0 and torch.isfinite(loss)
    print("SANITY", "PASS" if ok else "FAIL", flush=True)


if __name__ == "__main__":
    main()
