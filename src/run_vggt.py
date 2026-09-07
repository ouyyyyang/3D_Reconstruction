#!/usr/bin/env python3
"""阶段1：VGGT 推理（Apple Silicon / MPS, float32）。
从图像目录均匀采样 num_views 张，跑 VGGT，保存 extrinsic/intrinsic/depth/conf/world_points + 预处理图像到 npz。
用法：
  .venv/bin/python src/run_vggt.py --image_dir data/dog/data_image/Dog_RGB \
      --out outputs/dog/vggt/pred.npz --num_views 8
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import torch

VGGT_REPO = Path(__file__).resolve().parents[1] / "external" / "vggt"
sys.path.insert(0, str(VGGT_REPO))
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

LOCAL_WEIGHTS = Path(__file__).resolve().parents[1] / "external" / "vggt-mps" / "models" / "vggt_model.pt"


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sample_views(image_dir, n):
    exts = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")
    imgs = sorted([p for p in Path(image_dir).iterdir() if p.suffix in exts])
    if not imgs:
        raise SystemExit(f"无图像: {image_dir}")
    if n >= len(imgs):
        return imgs
    idx = np.linspace(0, len(imgs) - 1, n).round().astype(int)
    return [imgs[i] for i in sorted(set(idx.tolist()))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num_views", type=int, default=8)
    args = ap.parse_args()

    dev = pick_device()
    print(f"[run_vggt] device={dev} float32", flush=True)

    paths = sample_views(args.image_dir, args.num_views)
    print(f"[run_vggt] 采样 {len(paths)} 视角: {[p.name for p in paths]}", flush=True)

    model = VGGT()
    if LOCAL_WEIGHTS.exists():
        print(f"[run_vggt] 加载本地权重 {LOCAL_WEIGHTS}", flush=True)
        sd = torch.load(LOCAL_WEIGHTS, map_location="cpu", weights_only=True)
        model.load_state_dict(sd)
    else:
        print("[run_vggt] 本地权重缺失，尝试 HF from_pretrained", flush=True)
        model = VGGT.from_pretrained("facebook/VGGT-1B")
    model = model.to(dev).eval()

    images = load_and_preprocess_images([str(p) for p in paths]).to(dev)  # (N,3,H,W) float32
    print(f"[run_vggt] images={tuple(images.shape)}", flush=True)

    t0 = time.time()
    with torch.no_grad():
        preds = model(images)
    print(f"[run_vggt] 推理完成 {time.time()-t0:.1f}s", flush=True)

    pose_enc = preds["pose_enc"]
    extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])

    def np_(x):
        return x.detach().float().cpu().numpy()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        extrinsic=np_(extrinsic).squeeze(0),          # (S,3,4)
        intrinsic=np_(intrinsic).squeeze(0),          # (S,3,3)
        depth=np_(preds["depth"]).squeeze(0),         # (S,H,W,1)
        depth_conf=np_(preds["depth_conf"]).squeeze(0),  # (S,H,W)
        world_points=np_(preds["world_points"]).squeeze(0),
        world_points_conf=np_(preds["world_points_conf"]).squeeze(0),
        images=np_(preds["images"]).squeeze(0),       # (S,3,H,W) 0..1
        image_names=np.array([p.name for p in paths]),
    )
    print(f"[run_vggt] 已保存 {out}  ({out.stat().st_size/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
