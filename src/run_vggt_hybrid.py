#!/usr/bin/env python3
"""诊断：训练后深度 + 原版(baseline)位姿 → 存 npz。
若用它重建变完整 → 证明"碎"是位姿漂移导致的。
用法：
  .venv/bin/python src/run_vggt_hybrid.py --image_dir <dir> --adapter outputs/lora_run2_real \
      --out outputs/dog/vggt/pred_hyd_hybrid.npz --num_views 4
"""
import argparse, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "train"))
sys.path.insert(0, str(ROOT / "external" / "vggt"))
from model.vggt_scale_lora import VGGTScaleLoRA
from vggt.utils.load_fn import load_and_preprocess_images
from safetensors.torch import load_file
from peft import set_peft_model_state_dict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_dir", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num_views", type=int, default=4)
    args = ap.parse_args()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    exts = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")
    paths = sorted([p for p in Path(args.image_dir).iterdir() if p.suffix in exts])
    idx = np.linspace(0, len(paths) - 1, args.num_views).round().astype(int)
    sel = [paths[i] for i in sorted(set(idx.tolist()))]
    images = load_and_preprocess_images([str(p) for p in sel]).to(dev)

    def np_(x):
        return x.detach().float().cpu().numpy()

    # 1) 原版(baseline) → 取位姿
    model = VGGTScaleLoRA().to(dev).eval()
    with torch.no_grad():
        pb = model(images)
    extr_b = np_(pb["extrinsic"]).squeeze(0)
    intr_b = np_(pb["intrinsic"]).squeeze(0)
    print("[hybrid] 取得 baseline 位姿", flush=True)

    # 2) 训练后 → 取深度
    sd = load_file(str(Path(args.adapter) / "lora_adapter" / "adapter_model.safetensors"))
    set_peft_model_state_dict(model.vggt, sd)
    model.scale.load_state_dict(torch.load(Path(args.adapter) / "scale_head.pt", map_location="cpu"))
    model = model.to(dev).eval()
    with torch.no_grad():
        pt = model(images)
    print("[hybrid] 取得 训练后 深度", flush=True)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        extrinsic=extr_b, intrinsic=intr_b,                 # baseline 位姿
        depth=np_(pt["depth_cal"]).squeeze(0),              # 训练后 深度
        depth_conf=np_(pt["depth_conf"]).squeeze(0),
        world_points=np_(pt["world_points"]).squeeze(0),
        world_points_conf=np_(pt["world_points_conf"]).squeeze(0),
        images=np_(pt["images"]).squeeze(0) if "images" in pt else np_(images),
        image_names=np.array([p.name for p in sel]),
    )
    print(f"[hybrid] 已存 {out}（训练后深度 + baseline位姿）", flush=True)


if __name__ == "__main__":
    main()
