#!/usr/bin/env python3
"""冒烟：验证 SD-1.5-inpainting 在 Mac/MPS 上能加载并 inpaint，计时(决定 Route B 可行性)。
拿一张 Dog 图，挖一个方洞，用 inpainting 填回，存出对比。"""
import sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MODEL = str(ROOT / "external" / "sd-inpainting")


def main():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    from diffusers import StableDiffusionInpaintPipeline
    t0 = time.time()
    pipe = StableDiffusionInpaintPipeline.from_pretrained(MODEL, torch_dtype=torch.float32, safety_checker=None)
    pipe = pipe.to(dev)
    pipe.set_progress_bar_config(disable=True)
    print(f"[sd] 加载 {time.time()-t0:.1f}s  dev={dev}", flush=True)

    # 测试图：Dog 一张，中间挖洞
    p = sorted((ROOT / "data/dog/data_image/Dog_RGB").glob("*.JPG"))[0]
    img = Image.open(p).convert("RGB").resize((512, 512))
    mask = np.zeros((512, 512), np.uint8); mask[180:340, 180:340] = 255  # 中间方洞=要补的区域
    mask_img = Image.fromarray(mask)

    t0 = time.time()
    out = pipe(prompt="a photo of a toy dog, same surface texture and color",
               image=img, mask_image=mask_img, num_inference_steps=25,
               guidance_scale=7.5, height=512, width=512).images[0]
    dt = time.time() - t0
    print(f"[sd] inpaint 25 步 {dt:.1f}s ({dt/25:.2f}s/步)  显存~{torch.mps.driver_allocated_memory()/1e9:.1f}GB", flush=True)

    out_dir = ROOT / "outputs/exp_v2"; out_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    masked = np.array(img).copy(); masked[180:340, 180:340] = 128
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    for a, im, t in zip(ax, [img, Image.fromarray(masked), out],
                        ["原图", "挖洞(灰)", "SD inpaint 补全"]):
        a.imshow(im); a.axis("off"); a.set_title(t)
    fig.tight_layout(); fig.savefig(out_dir / "sd_inpaint_smoke.png", dpi=110); plt.close(fig)
    print(f"[sd] → {out_dir}/sd_inpaint_smoke.png", flush=True)
    print("SD_SMOKE PASS")


if __name__ == "__main__":
    main()
