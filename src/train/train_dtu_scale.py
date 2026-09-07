#!/usr/bin/env python3
"""DTU 米制尺度实验：训练前测 scale 比 → DTU 米制训练(LoRA+ScaleHead) → 训练后测。
直接给出"解尺度模糊"的前后量化对比。

scale 比 = mean(预测深度 depth_cal valid) / mean(GT 米制深度 valid)，≈1 即尺度正确。
baseline(ScaleHead 恒等, depth_cal=VGGT原始小尺度) 远 <1；训练后应 →≈1。
"""
import argparse, math, sys, time, random
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "train"))
from model.vggt_scale_lora import VGGTScaleLoRA
from losses import ScaleGeoLoss
from dtu_data import DtuSeqs


def scale_ratio(model, ds, dev, iters=8, seed=123):
    rng = random.Random(seed); rs = []
    with torch.no_grad():
        for _ in range(iters):
            imgs, dep, _, _, _, _ = ds.sample(3, rng=rng)
            pr = model(imgs.to(dev))
            pd = pr["depth_cal"].squeeze(0).squeeze(-1).cpu()   # (S,H,W)
            m = dep > 0                                          # (S,H,W)
            if m.sum() < 10:
                continue
            rs.append(float(pd[m].mean()) / float(dep[m].mean()))
    r = float(np.mean(rs))
    return r, abs(math.log(max(r, 1e-9)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--out", default="outputs/dtu_scale")
    args = ap.parse_args()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    all_scans = sorted(p.name for p in (ROOT/"data/3d_cv/DTU_MVS/Depths").glob("scan*_train"))
    tr_scans, va_scans = all_scans[:16], all_scans[16:]
    print(f"[dtu-scale] train {len(tr_scans)} scan, val {len(va_scans)} scan", flush=True)
    train_ds = DtuSeqs(res=args.res, scans=tr_scans)
    val_ds = DtuSeqs(res=args.res, scans=va_scans)

    model = VGGTScaleLoRA().to(dev).eval()
    r0, e0 = scale_ratio(model, val_ds, dev)
    print(f"[dtu-scale] 训练前 baseline: scale比={r0:.4f}  |log|尺度误差={e0:.3f}", flush=True)

    crit = ScaleGeoLoss(w_si=0.5, w_metric=2.0, w_pts=0.0, w_consist=0.2,
                        w_grad=0.0, metric_mode="global")
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr)
    rng = random.Random(0); t0 = time.time()
    for step in range(args.steps):
        imgs, dep, _, _, _, _ = train_ds.sample(args.views, rng=rng)
        imgs = imgs.to(dev)
        dep5 = dep[None, ..., None].to(dev)              # (1,S,H,W,1)
        mask = (dep5[..., 0] > 0)
        pr = model(imgs)
        total, log = crit(pr["depth_cal"], dep5, mask, is_metric=True)
        opt.zero_grad(); total.backward(); opt.step()
        if step % 50 == 0 or step == args.steps - 1:
            print(f"  step{step:04d} loss={log['total']:.4f} metric={log['metric']:.4f} "
                  f"si={log['si']:.4f} exp(log_s)={float(pr['log_s'].mean().exp()):.3f}", flush=True)

    r1, e1 = scale_ratio(model, val_ds, dev)
    print(f"[dtu-scale] {time.time()-t0:.0f}s", flush=True)
    print(f"[dtu-scale] 训练后: scale比={r1:.4f}  |log|尺度误差={e1:.3f}", flush=True)
    print(f"[dtu-scale] 尺度误差 {e0:.3f} → {e1:.3f}  "
          f"({'改善✅' if e1 < e0 else '未改善'}; 越接近0越米制正确)", flush=True)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    try:
        model.vggt.save_pretrained(str(out / "lora_adapter"))
    except Exception as e:
        print("save adapter skip:", e)
    torch.save(model.scale.state_dict(), out / "scale_head.pt")
    print("DTU_SCALE", "BETTER" if e1 < e0 else "NOT_BETTER")


if __name__ == "__main__":
    main()
