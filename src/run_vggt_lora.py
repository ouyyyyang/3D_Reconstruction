#!/usr/bin/env python3
"""用 VGGTScaleLoRA(可选载入 LoRA adapter)在图像上推理，存成与 run_vggt.py
相同的 npz 格式，供 make_mesh_tsdf.py / make_pointcloud.py 复用。
不载 adapter = 冻结 baseline（LoRA 零初始恒等 + ScaleHead 零初始恒等）。
用法：
  .venv/bin/python src/run_vggt_lora.py --image_dir data/dog/data_image/Dog_RGB \
      --out outputs/dog/vggt/pred_dog_frozen.npz --num_views 4
  ... --adapter outputs/lora_run_real --out ..._trained.npz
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
    ap.add_argument("--out", required=True)
    ap.add_argument("--num_views", type=int, default=4)
    ap.add_argument("--adapter", default="", help="LoRA adapter 目录(含 lora_adapter/、scale_head.pt);空=冻结")
    args = ap.parse_args()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    exts = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")
    paths = sorted([p for p in Path(args.image_dir).iterdir() if p.suffix in exts])
    idx = np.linspace(0, len(paths) - 1, args.num_views).round().astype(int)
    sel = [paths[i] for i in sorted(set(idx.tolist()))]
    print(f"[run_lora] {len(sel)} 视角: {[p.name for p in sel]}  adapter={'有' if args.adapter else '无(冻结)'}", flush=True)

    model = VGGTScaleLoRA().to(dev).eval()
    if args.adapter:
        ad = Path(args.adapter)
        sd = load_file(str(ad / "lora_adapter" / "adapter_model.safetensors"))
        set_peft_model_state_dict(model.vggt, sd)
        model.scale.load_state_dict(torch.load(ad / "scale_head.pt", map_location="cpu"))
        model = model.to(dev).eval()

    images = load_and_preprocess_images([str(p) for p in sel]).to(dev)
    with torch.no_grad():
        pr = model(images)

    def np_(x):
        return x.detach().float().cpu().numpy()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        extrinsic=np_(pr["extrinsic"]).squeeze(0),
        intrinsic=np_(pr["intrinsic"]).squeeze(0),
        depth=np_(pr["depth_cal"]).squeeze(0),            # 用标定后深度
        depth_conf=np_(pr["depth_conf"]).squeeze(0),
        world_points=np_(pr["world_points"]).squeeze(0),
        world_points_conf=np_(pr["world_points_conf"]).squeeze(0),
        images=np_(pr["images"]).squeeze(0) if "images" in pr else np_(images),
        image_names=np.array([p.name for p in sel]),
    )
    print(f"[run_lora] 已存 {out}", flush=True)


if __name__ == "__main__":
    main()
