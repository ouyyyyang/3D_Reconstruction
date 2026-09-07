#!/usr/bin/env python3
"""跑一次 VGGT(frozen 或 LoRA) 在 Dog 上、给定退化 level → 存 frozen 格式 npz
(depth/depth_conf/extrinsic/intrinsic/images)，供 make_pointcloud / make_mesh_tsdf 复用。

用法: python recon_one.py --adapter <pt|none> --level 0 --n_views 4 --out <npz>
"""
import argparse, sys
from pathlib import Path
import numpy as np
import torch
import robustness_common as rc
from texture_degrade import degrade


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--n_views", type=int, default=4)
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    use_adapter = args.adapter not in (None, "none", "")

    model = rc.load_wrapper(adapter_pt=args.adapter if use_adapter else None)
    imgs, names = rc.dog_images(args.n_views, args.res)
    imgs = degrade(imgs.to(rc.DEV), args.level)

    if use_adapter:
        pr = model(imgs)
    else:
        with model.vggt.disable_adapter():
            pr = model(imgs)

    def npq(x):
        return x.detach().float().cpu().numpy().squeeze(0)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        extrinsic=npq(pr["extrinsic"]),       # (S,3,4)
        intrinsic=npq(pr["intrinsic"]),       # (S,3,3)
        depth=npq(pr["depth"]),               # (S,H,W,1)
        depth_conf=npq(pr["depth_conf"]),     # (S,H,W)
        images=imgs.detach().float().cpu().numpy(),  # (S,3,H,W) 退化后(喂给模型的)
        image_names=np.array(names),
    )
    print(f"[recon] adapter={use_adapter} level={args.level} → {out} "
          f"depth_mean={float(pr['depth'].mean()):.3f}", flush=True)


if __name__ == "__main__":
    main()
