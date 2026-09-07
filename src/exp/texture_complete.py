#!/usr/bin/env python3
"""Milestone 2：diffusion 纹理补全。
载入 texture_project 产物(mesh + 完整色col_full + 缺纹理色col_part + 洞 has_part)。
在"最能看到洞的视角"渲染缺纹理 mesh(洞=灰) → SD inpainting 把洞补上 →
与"完整纹理(全部视角)渲染=GT外观"对比，洞区算 PSNR。
用法: python texture_complete.py --state outputs/exp_v2/texture_hyd_gt --prompt "a fire hydrant" --out outputs/exp_v2/texture_hyd_gt
"""
import argparse, sys
from pathlib import Path
import numpy as np
import torch
import open3d as o3d
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "exp"))
from texture_project import render
MODEL = str(ROOT / "external" / "sd-inpainting")


def psnr(a, b, m):
    a, b = a[m], b[m]
    mse = float(np.mean((a - b) ** 2)) + 1e-9
    return 10 * np.log10(1.0 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="outputs/exp_v2/texture_hyd_gt")
    ap.add_argument("--prompt", default="a fire hydrant, same color and material, photo")
    ap.add_argument("--adapter", default=None, help="可选 LoRA 权重目录(Milestone3)")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or args.state); out.mkdir(parents=True, exist_ok=True)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    st = np.load(Path(args.state) / "tex_state.npz")
    mesh = o3d.io.read_triangle_mesh(str(Path(args.state) / "mesh_full.ply"))
    mesh.compute_vertex_normals()
    col_full = st["col_full"]; col_part = st["col_part"]; has_part = st["has_part"]
    n = len(col_full)
    ind = np.zeros((n, 3)); ind[has_part] = [0.15, 0.7, 0.15]; ind[~has_part] = [0.9, 0.1, 0.1]

    # 选最能看到洞(红)的视角
    best_az, best_red = 0, -1
    for az in range(0, 360, 30):
        im = render(mesh, ind, az=az, el=-12)
        red = ((im[..., 0] > 0.55) & (im[..., 1] < 0.4) & (im[..., 2] < 0.4)).sum()
        if red > best_red:
            best_red, best_az = red, az
    print(f"[done] 选视角 az={best_az}, 该视角洞像素 {best_red}", flush=True)

    R = 512
    def r512(colors, hole_mask=None):
        im = render(mesh, colors, az=best_az, el=-12, hole_mask=hole_mask)
        return np.array(Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((R, R)))

    gt_img = r512(col_full)                                   # 完整纹理=GT外观
    hole_img = r512(col_part, hole_mask=has_part)             # 缺纹理(洞=灰)
    ind_img = r512(ind)
    mask2d = ((ind_img[..., 0] > 140) & (ind_img[..., 1] < 100) & (ind_img[..., 2] < 100)).astype(np.uint8) * 255
    # 膨胀一点让边缘融合
    import scipy.ndimage as ndi
    mask2d = (ndi.binary_dilation(mask2d > 0, iterations=4) * 255).astype(np.uint8)
    print(f"[done] 洞 mask 像素 {(mask2d>0).sum()}", flush=True)

    # SD inpainting
    from diffusers import StableDiffusionInpaintPipeline
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    pipe = StableDiffusionInpaintPipeline.from_pretrained(MODEL, torch_dtype=torch.float32, safety_checker=None).to(dev)
    pipe.set_progress_bar_config(disable=True)
    if args.adapter and Path(args.adapter).exists():
        pipe.load_lora_weights(args.adapter); print(f"[done] 载入 LoRA {args.adapter}", flush=True)
    g = torch.Generator(device=dev).manual_seed(0)
    comp = pipe(prompt=args.prompt, image=Image.fromarray(hole_img),
                mask_image=Image.fromarray(mask2d), num_inference_steps=args.steps,
                guidance_scale=7.5, height=R, width=R, generator=g).images[0]
    comp = np.array(comp)

    m = mask2d > 0
    p_before = psnr(hole_img / 255., gt_img / 255., m)
    p_after = psnr(comp / 255., gt_img / 255., m)
    print(f"[done] 洞区 PSNR  补全前 {p_before:.2f}dB → 补全后 {p_after:.2f}dB", flush=True)

    fig, ax = plt.subplots(1, 4, figsize=(18, 5))
    for a, im, t in zip(ax, [gt_img, hole_img, mask2d, comp],
                        ["GT外观(全部视角投影)", "缺纹理(未观测侧=灰洞)", "洞 mask", "SD 补全"]):
        a.imshow(im, cmap="gray" if im.ndim == 2 else None); a.axis("off"); a.set_title(t, fontsize=12)
    tag = "LoRA" if args.adapter else "vanilla SD"
    fig.suptitle(f"纹理缺失→补全({tag})  洞区PSNR {p_before:.1f}→{p_after:.1f}dB", fontsize=13)
    fig.tight_layout(); fig.savefig(out / f"texture_complete_{'lora' if args.adapter else 'vanilla'}.png", dpi=120); plt.close(fig)
    print(f"[done] → {out}/texture_complete_{'lora' if args.adapter else 'vanilla'}.png", flush=True)


if __name__ == "__main__":
    main()
