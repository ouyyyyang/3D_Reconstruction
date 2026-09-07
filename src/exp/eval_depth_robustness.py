#!/usr/bin/env python3
"""深度级纹理鲁棒性曲线（主定量）。对 level 0..4：
  dev_clean = si( model(degrade_L(img)) , frozen(clean_img) )  —— 偏离干净先验(越小越鲁棒)
  err_gt    = si( model(degrade_L(img)) , GT_depth )           —— 对真值的绝对误差
在 held-out Co3D(test) + held-out DTU scan 上求均值。frozen 目标恒用 disable_adapter。

用法:
  python eval_depth_robustness.py --tag frozen --out outputs/exp_v2/depth_frozen.json
  python eval_depth_robustness.py --adapter outputs/exp_v2/m2/adapter_best.pt --tag m2 --out outputs/exp_v2/depth_m2.json
"""
import argparse, json, sys
from pathlib import Path
import torch
import robustness_common as rc
from texture_degrade import degrade, LEVELS


def eval_dataset(model, batches, use_adapter, n_views):
    import numpy as np
    dev_acc = [[] for _ in range(LEVELS + 1)]
    gt_acc = [[] for _ in range(LEVELS + 1)]
    prot_acc = [[] for _ in range(LEVELS + 1)]
    ptrans_acc = [[] for _ in range(LEVELS + 1)]
    for images, gt, mask, name in batches:
        images = images.to(rc.DEV)
        # frozen 干净目标（深度 + 外参），恒用 disable_adapter
        with model.vggt.disable_adapter():
            fc_depth, fc_extr = rc.predict_depth_extr(model, images, use_adapter=False)
        ones = torch.ones_like(fc_depth[..., 0], dtype=torch.bool)
        for L in range(LEVELS + 1):
            deg = degrade(images, L)
            pred, pextr = rc.predict_depth_extr(model, deg, use_adapter=use_adapter)
            dev_acc[L].append(rc.si_err(pred, fc_depth, ones))      # 偏离干净先验(形状)
            r, t = rc.pose_drift(pextr, fc_extr)                    # 位姿漂移
            prot_acc[L].append(r); ptrans_acc[L].append(t)
            if gt is not None:
                gt_acc[L].append(rc.si_err(pred, gt, mask))         # vs GT(λ=1 纯形状)
    agg = lambda A: [float(np.mean([x for x in v if x == x])) if any(x == x for x in v) else None for v in A]
    return {"dev_clean": agg(dev_acc), "err_gt": agg(gt_acc),
            "pose_rot_drift": agg(prot_acc), "pose_trans_drift": agg(ptrans_acc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_batches", type=int, default=8)
    ap.add_argument("--n_views", type=int, default=3)
    args = ap.parse_args()
    use_adapter = args.adapter not in (None, "none", "")

    model = rc.load_wrapper(adapter_pt=args.adapter if use_adapter else None)
    print(f"[depth-robust] tag={args.tag} use_adapter={use_adapter}", flush=True)

    res = {"tag": args.tag, "n_batches": args.n_batches, "n_views": args.n_views,
           "levels": list(range(LEVELS + 1)), "datasets": {}}

    print("[depth-robust] Co3D(test, held-out instances)...", flush=True)
    res["datasets"]["co3d_test"] = eval_dataset(
        model, rc.co3d_batches(args.n_batches, args.n_views, split="test", seed=1),
        use_adapter, args.n_views)

    print("[depth-robust] DTU(held-out scans)...", flush=True)
    res["datasets"]["dtu_heldout"] = eval_dataset(
        model, rc.dtu_batches(args.n_batches, args.n_views, scans=rc.DTU_EVAL_SCANS, seed=2),
        use_adapter, args.n_views)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"[depth-robust] → {args.out}", flush=True)
    for dsn, d in res["datasets"].items():
        rnd = lambda a: [round(x, 4) if x is not None else None for x in a]
        print(f"  {dsn} dev_clean   ={rnd(d['dev_clean'])}")
        print(f"  {dsn} err_gt(λ=1) ={rnd(d['err_gt'])}")
        print(f"  {dsn} pose_trans  ={rnd(d['pose_trans_drift'])}")
        print(f"  {dsn} pose_rot    ={rnd(d['pose_rot_drift'])}")


if __name__ == "__main__":
    main()
