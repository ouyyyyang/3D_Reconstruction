#!/usr/bin/env python3
"""纹理不变性自蒸馏 LoRA 训练（模型改进核心 / 解纹理缺失）。

每步：clean → frozen(disable_adapter) 得目标深度；random_degrade(clean) → LoRA 前向；
  L = w_distill·si(pred_deg, frozen_clean) + w_gt·si(pred_deg, GT) + w_consist·跨视一致
采样含 level0(恒等) → 干净输入下 target=自身 → 结构性保住干净几何(根治前作跨域退化)。
只训 LoRA(冻 ScaleHead/DINO/camera)。数据=Co3D(train 3类)+DTU(train scans) 图像池。

用法:
  PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/train/train_texture_lora.py \
     --steps 2000 --n_views 3 --out outputs/exp_v2/m2 --max_seconds 14400
  # 对照 M1（无纹理增强：纯 clean+GT 监督）：加 --no_texture_aug
"""
import argparse, json, math, random, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in [ROOT / "src", ROOT / "src" / "exp", ROOT / "src" / "train", ROOT / "external" / "vggt"]:
    sys.path.insert(0, str(p))
from model.vggt_scale_lora import VGGTScaleLoRA
from losses import si_log_loss, scale_consistency
from texture_degrade import random_degrade
import robustness_common as rc


def make_sources(n_views, res):
    from co3d_data import Co3dSeqs
    from dtu_data import DtuSeqs
    co3d = Co3dSeqs("data/3d_cv/CO3D_DIR", "data/3d_cv/CO3D_ANNO_3cat", split="train", res=res)
    dtu = DtuSeqs(res=res, scans=rc.dtu_train_scans())
    def sample(rng):
        if rng.random() < 0.5:
            b = co3d.sample(n_views, rng=rng)
            return b["images"], b["gt_depth"], b["mask"], b["seq"]
        imgs, deps, ext, intr, scan, sel = dtu.sample(n_views, rng=rng)
        return imgs, deps[None, ..., None], (deps > 0)[None], f"dtu/{scan}"
    return sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--n_views", type=int, default=3)
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--w_distill", type=float, default=1.0)
    ap.add_argument("--w_gt", type=float, default=0.0,
                    help="M2纯蒸馏默认0(GT跨尺度+噪声有害)；M1 naive 传 1.0")
    ap.add_argument("--w_consist", type=float, default=0.3)
    ap.add_argument("--w_pose", type=float, default=0.0,
                    help="位姿保持：惩罚 adapter 相机外参偏离 frozen(治 M2 位姿漂移副作用)")
    ap.add_argument("--mode", choices=["distill", "naive"], default="distill",
                    help="distill=纹理蒸馏(M2,本方法); naive=纯clean+GT监督(M1,复现前作过拟合对照)")
    ap.add_argument("--ckpt_every", type=int, default=400)
    ap.add_argument("--max_seconds", type=float, default=1e9)
    ap.add_argument("--out", default="outputs/exp_v2/m2")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    assert args.res % 14 == 0

    dev = rc.DEV
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    print(f"[train-tex] dev={dev} mode={args.mode} steps={args.steps} "
          f"views={args.n_views} out={out}", flush=True)

    model = VGGTScaleLoRA(r=args.r, lora=True, enable_point=False, enable_track=False).to(dev)
    model.eval()
    for p in model.scale.parameters():       # 纹理实验冻结 ScaleHead，只训 LoRA
        p.requires_grad_(False)
    tr, tot = model.num_trainable()
    print(f"[train-tex] 可训练(仅LoRA) {tr:,}/{tot:,} ({100*tr/tot:.3f}%)", flush=True)

    sample = make_sources(args.n_views, args.res)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    rng = random.Random(args.seed)

    log = []
    t0 = time.time()
    for step in range(args.steps):
        images, gt, mask, name = sample(rng)
        images = images.to(dev)
        # frozen 干净目标（深度 + 外参）
        with torch.no_grad(), model.vggt.disable_adapter():
            fpr = model(images)
            frozen_clean = fpr["depth"].detach()
            frozen_extr = fpr["extrinsic"].detach()
        # M2 蒸馏=退化输入对齐 frozen 干净；M1 naive=干净输入纯 GT 监督(无蒸馏锚)
        if args.mode == "naive":
            deg, tdeg = images, 0.0
        else:
            deg, tdeg = random_degrade(images, rng=rng)
        pr = model(deg)
        pred = pr["depth"]
        ones = torch.ones_like(frozen_clean[..., 0], dtype=torch.bool)
        # 全部用 λ=1.0 完全尺度不变 → 只学形状/纹理不变性，不被 DTU mm vs 归一化尺度差污染
        L_distill = si_log_loss(pred, frozen_clean, ones, lam=1.0) if args.mode == "distill" else pred.new_tensor(0.0)
        L_gt = si_log_loss(pred, gt.to(dev), mask.to(dev), lam=1.0) if gt is not None else pred.new_tensor(0.0)
        L_consist = scale_consistency(pred, frozen_clean, ones)
        # 位姿保持：adapter 外参不偏离 frozen(可微张量)
        pe = pr["extrinsic"]
        L_pose = ((pe[..., :3, :3] - frozen_extr[..., :3, :3]).flatten(-2).norm(dim=-1).mean()
                  + (pe[..., :3, 3] - frozen_extr[..., :3, 3]).norm(dim=-1).mean()) \
                 if args.w_pose > 0 else pred.new_tensor(0.0)
        wd = args.w_distill if args.mode == "distill" else 0.0
        loss = wd * L_distill + args.w_gt * L_gt + args.w_consist * L_consist + args.w_pose * L_pose
        opt.zero_grad(); loss.backward()
        gnorm = math.sqrt(sum(float(p.grad.pow(2).sum())
                              for p in model.trainable_parameters() if p.grad is not None))
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        opt.step(); sched.step()
        log.append({"step": step, "loss": float(loss), "distill": float(L_distill),
                    "gt": float(L_gt), "consist": float(L_consist), "pose": float(L_pose),
                    "t": tdeg, "src": name})
        if step % 25 == 0 or step == args.steps - 1:
            el = time.time() - t0
            print(f"  step{step:04d} loss={float(loss):.4f} distill={float(L_distill):.4f} "
                  f"gt={float(L_gt):.4f} consist={float(L_consist):.4f} pose={float(L_pose):.4f} "
                  f"t={tdeg:.2f} |g|={gnorm:.2e} {el:.0f}s [{name}]", flush=True)
        if (step + 1) % args.ckpt_every == 0 or step == args.steps - 1:
            sd = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
            torch.save(sd, out / f"adapter_step{step+1}.pt")
            torch.save(sd, out / "adapter_last.pt")
            (out / "train_log.json").write_text(json.dumps(log, ensure_ascii=False))
            print(f"  [ckpt] step{step+1} → {out}/adapter_last.pt", flush=True)
        if time.time() - t0 > args.max_seconds:
            print(f"[train-tex] 达时间上限 {args.max_seconds}s，提前停于 step{step}", flush=True)
            sd = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
            torch.save(sd, out / "adapter_last.pt")
            (out / "train_log.json").write_text(json.dumps(log, ensure_ascii=False))
            break

    dt = time.time() - t0
    first = log[0]["loss"]; last = log[-1]["loss"]
    print(f"[train-tex] {dt:.0f}s  loss {first:.4f}→{last:.4f}  steps={len(log)}", flush=True)
    print("TRAIN_TEX", "DONE")


if __name__ == "__main__":
    main()
