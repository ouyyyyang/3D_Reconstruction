#!/usr/bin/env python3
"""LoRA+ScaleHead 训练循环 + Mac 冒烟。

冒烟逻辑（不需真数据，验证训练机制对不对）：
  目标深度 = 冻结模型初始深度 × 已知尺度 SCALE。
  正确的话：ScaleHead 应学到 log_s → ln(SCALE)，total loss 单调下降。
  → 同时验证：可训练参数(仅 LoRA+ScaleHead)拿到梯度、优化器更新、
    MPS 无 NaN、尺度学习机制成立（这正是"解尺度模糊"的核心机制）。

真训练时把"伪目标"换成 Co3D/DTU dataloader 即可（接口同：images/gt_depth/mask）。

用法：
  PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/train/train_lora.py \
      --views 2 --res 224 --steps 25 --scale_target 1.3
"""
import argparse, math, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "train"))
sys.path.insert(0, str(ROOT / "external" / "vggt"))
from model.vggt_scale_lora import VGGTScaleLoRA
from losses import ScaleGeoLoss
from vggt.utils.load_fn import load_and_preprocess_images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", type=int, default=2)
    ap.add_argument("--res", type=int, default=224)        # 14 的倍数
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--scale_target", type=float, default=1.3)
    ap.add_argument("--out", default="outputs/lora_smoke")
    ap.add_argument("--only_scale", action="store_true",
                    help="冻结 LoRA，只训 ScaleHead（隔离验证尺度机制）")
    ap.add_argument("--real", action="store_true",
                    help="用真实 Co3D 数据训练（替代伪目标冒烟）")
    args = ap.parse_args()
    assert args.res % 14 == 0, "res 必须是 14 的倍数"

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[train] device={dev} views={args.views} res={args.res} "
          f"steps={args.steps} scale_target={args.scale_target}", flush=True)

    model = VGGTScaleLoRA().to(dev)
    model.eval()                       # 冻结主干用 eval；只训 LoRA+ScaleHead
    if args.only_scale:
        for p in model.vggt.parameters():
            p.requires_grad_(False)    # 连 LoRA 也冻 → 只剩 ScaleHead 可训
        print("[train] only_scale: 已冻结 LoRA，仅训 ScaleHead", flush=True)
    tr, tot = model.num_trainable()
    print(f"[train] trainable {tr:,}/{tot:,} ({100*tr/tot:.2f}%)", flush=True)

    if args.real:
        from co3d_data import Co3dSeqs
        ds = Co3dSeqs("data/3d_cv/CO3D_DIR", "data/3d_cv/CO3D_ANNO_3cat",
                      split="train", res=args.res)
        # 绝对深度L1(强制各视角共用尺度=多视角聚合一致) + si(形状) + consist(跨视角一致)
        crit = ScaleGeoLoss(w_si=0.3, w_metric=1.0, w_pts=0.0,
                            w_consist=0.5, w_grad=0.1, metric_mode="l1")
        opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr)
        losses = []
        t0 = time.time()
        for step in range(args.steps):
            b = ds.sample(args.views)
            imgs = b["images"].to(dev)
            pr = model(imgs)
            total, log = crit(pr["depth_cal"], b["gt_depth"].to(dev),
                              b["mask"].to(dev), is_metric=True)
            opt.zero_grad(); total.backward()
            gnorm = math.sqrt(sum(float(p.grad.pow(2).sum())
                                  for p in model.trainable_parameters()
                                  if p.grad is not None))
            opt.step()
            losses.append(log["total"])
            if step % 5 == 0 or step == args.steps - 1:
                print(f"  step{step:02d} loss={log['total']:.4f} "
                      f"si={log['si']:.4f} consist={log['consist']:.4f} "
                      f"exp(log_s)={float(pr['log_s'].mean().exp()):.4f} "
                      f"|grad|={gnorm:.2e} [{b['seq']}]", flush=True)
        dt = time.time() - t0
        down = losses[-1] < losses[0] * 0.9
        print(f"[train-real] {dt:.1f}s loss {losses[0]:.4f}→{losses[-1]:.4f} "
              f"下降={down} 梯度非零={gnorm>0}", flush=True)
        outp = Path(args.out + "_real"); outp.mkdir(parents=True, exist_ok=True)
        try:
            model.vggt.save_pretrained(str(outp / "lora_adapter"))
        except Exception as e:
            print("save adapter 跳过:", e, flush=True)
        torch.save(model.scale.state_dict(), outp / "scale_head.pt")
        print(f"[train-real] 已存 {outp}")
        print("REAL", "PASS" if (down and gnorm > 0) else "CHECK")
        return

    paths = sorted((ROOT / "data/dog/data_image/Dog_RGB").glob("*.JPG"))
    sel = [paths[i] for i in
           torch.linspace(0, len(paths) - 1, args.views).round().int().tolist()]
    images = load_and_preprocess_images([str(p) for p in sel])
    images = F.interpolate(images, size=(args.res, args.res),
                           mode="bilinear", align_corners=False).to(dev)
    print(f"[train] images={tuple(images.shape)}", flush=True)

    # 伪目标：冻结初始深度 × SCALE（LoRA 初始恒等、ScaleHead 零初始 → 初始 depth=base）
    with torch.no_grad():
        p0 = model(images)
        base_depth = p0["depth"].detach()
        gt_depth = base_depth * args.scale_target
        mask = (base_depth[..., 0] > 0)
    print(f"[train] base_depth mean={float(base_depth.mean()):.4f} "
          f"target mean={float(gt_depth.mean()):.4f} "
          f"valid={float(mask.float().mean())*100:.1f}%", flush=True)

    crit = ScaleGeoLoss(w_si=0.0, w_metric=1.0, w_pts=0.0,
                        w_consist=0.0, w_grad=0.0)  # 冒烟只考尺度→米制项
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr)

    losses, scales = [], []
    t0 = time.time()
    for step in range(args.steps):
        pr = model(images)
        total, log = crit(pr["depth_cal"], gt_depth, mask, is_metric=True)
        opt.zero_grad()
        total.backward()
        # 检查梯度确实流到可训练参数
        gnorm = math.sqrt(sum(float(p.grad.pow(2).sum())
                              for p in model.trainable_parameters()
                              if p.grad is not None))
        opt.step()
        s_learned = float(pr["log_s"].mean().exp())
        losses.append(log["total"]); scales.append(s_learned)
        if step % 5 == 0 or step == args.steps - 1:
            print(f"  step{step:02d} loss={log['total']:.5f} "
                  f"exp(log_s)={s_learned:.4f} (目标 {args.scale_target}) "
                  f"|grad|={gnorm:.3e}", flush=True)

    dt = time.time() - t0
    down = losses[-1] < losses[0] * 0.7
    near = abs(scales[-1] - args.scale_target) < 0.15
    grad_ok = gnorm > 0
    print(f"[train] {dt:.1f}s  loss {losses[0]:.4f}→{losses[-1]:.4f}  "
          f"scale {scales[0]:.3f}→{scales[-1]:.3f}", flush=True)
    print(f"[train] loss下降>30%={down}  尺度逼近目标={near}  梯度非零={grad_ok}",
          flush=True)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    try:
        model.vggt.save_pretrained(str(out / "lora_adapter"))  # peft 适配器
    except Exception as e:
        print(f"[train] save adapter 跳过: {e}", flush=True)
    torch.save(model.scale.state_dict(), out / "scale_head.pt")
    ok = down and near and grad_ok
    print(f"[train] 已存 {out}")
    print("SMOKE", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
