#!/usr/bin/env python3
"""Stage 4：LoRA 微调 SD-inpainting（核心 SFT / 模型改进）。device 自适应(cuda>mps>cpu)。
原理：vanilla SD 只懂通用自然图，补洞跑题；在该物体/类别图上以 inpainting 目标(随机mask→复原)
LoRA 微调 UNet 注意力 → 把"这类物体外观分布"注入扩散先验 → 补全成"该物体该有的纹理"。
Mac 仅冒烟(几步)；全量训练 git pull 到 4090 跑。

用法(冒烟): PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/exp/train_sd_inpaint_lora.py \
    --images "data/3d_cv/CO3D_DIR/hydrant/411_56064_108483/images" --steps 4 --out outputs/exp_v2/lora_hydrant
用法(4090): python src/exp/train_sd_inpaint_lora.py --images <dir> --steps 1500 --bs 2 --out <dir>
"""
import argparse, glob, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MODEL = str(ROOT / "external" / "sd-inpainting")


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_images(img_dir, res, limit=400):
    paths = sorted(sum([glob.glob(str(Path(img_dir) / f"*.{e}")) for e in ("jpg", "png", "jpeg", "JPG")], []))
    if not paths:
        raise SystemExit(f"无图像: {img_dir}")
    paths = paths[:: max(1, len(paths) // limit)][:limit]
    imgs = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        w, h = im.size; s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((res, res))
        imgs.append(np.asarray(im, np.float32) / 127.5 - 1.0)        # [-1,1]
    print(f"[lora] 载入 {len(imgs)} 张训练图 (res={res})", flush=True)
    return torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2)       # (N,3,R,R)


def rand_mask(b, res, rng):
    """随机矩形 mask（1=要补的区域），模拟纹理洞。"""
    m = torch.zeros(b, 1, res, res)
    for i in range(b):
        for _ in range(rng.randint(1, 3)):
            w = rng.randint(res // 6, res // 2); h = rng.randint(res // 6, res // 2)
            x = rng.randint(0, res - w); y = rng.randint(0, res - h)
            m[i, 0, y:y + h, x:x + w] = 1.0
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="训练图目录(某物体/类别的多视角图)")
    ap.add_argument("--prompt", default="a photo of a fire hydrant")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default="outputs/exp_v2/lora_hydrant")
    args = ap.parse_args()
    dev = pick_device()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    print(f"[lora] device={dev} steps={args.steps} bs={args.bs} rank={args.rank}", flush=True)

    from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler
    from transformers import CLIPTextModel, CLIPTokenizer
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    from diffusers.utils import convert_state_dict_to_diffusers
    from diffusers import StableDiffusionInpaintPipeline

    tok = CLIPTokenizer.from_pretrained(MODEL, subfolder="tokenizer")
    text = CLIPTextModel.from_pretrained(MODEL, subfolder="text_encoder").to(dev).eval()
    vae = AutoencoderKL.from_pretrained(MODEL, subfolder="vae").to(dev).eval()
    unet = UNet2DConditionModel.from_pretrained(MODEL, subfolder="unet").to(dev)
    sched = DDPMScheduler.from_pretrained(MODEL, subfolder="scheduler")
    for m in (text, vae, unet):
        m.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=args.rank, lora_alpha=args.rank,
                                target_modules=["to_q", "to_k", "to_v", "to_out.0"], lora_dropout=0.0))
    lora_params = [p for p in unet.parameters() if p.requires_grad]
    print(f"[lora] 可训练 LoRA 参数 {sum(p.numel() for p in lora_params):,}", flush=True)

    imgs = load_images(args.images, args.res)
    N = imgs.shape[0]
    ids = tok(args.prompt, padding="max_length", max_length=tok.model_max_length,
              truncation=True, return_tensors="pt").input_ids.to(dev)
    with torch.no_grad():
        enc = text(ids)[0]                                           # (1,77,768)
    scaling = vae.config.scaling_factor
    opt = torch.optim.AdamW(lora_params, lr=args.lr)
    rng = random.Random(0)

    @torch.no_grad()
    def encode(x):
        return vae.encode(x.to(dev)).latent_dist.sample() * scaling

    t0 = time.time(); unet.train()
    for step in range(args.steps):
        idx = [rng.randrange(N) for _ in range(args.bs)]
        x = imgs[idx]                                                # (B,3,R,R) [-1,1]
        m = rand_mask(args.bs, args.res, rng)                        # (B,1,R,R) 1=hole
        masked = x * (m < 0.5)                                       # 洞区清零
        lat = encode(x); mlat = encode(masked)
        mlatent = F.interpolate(m, size=lat.shape[-2:]).to(dev)      # mask 下采样到 latent
        noise = torch.randn_like(lat)
        t = torch.randint(0, sched.config.num_train_timesteps, (args.bs,), device=dev).long()
        noisy = sched.add_noise(lat, noise, t)
        model_in = torch.cat([noisy, mlatent, mlat], dim=1)          # 9 通道(inpaint UNet)
        pred = unet(model_in, t, encoder_hidden_states=enc.expand(args.bs, -1, -1)).sample
        loss = F.mse_loss(pred.float(), noise.float())
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 25 == 0 or step == args.steps - 1:
            print(f"  step{step:04d} loss={float(loss):.4f} {time.time()-t0:.0f}s", flush=True)

    # 存 LoRA（diffusers 格式，texture_complete 可 pipe.load_lora_weights 直接加载）
    lora_sd = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionInpaintPipeline.save_lora_weights(save_directory=str(out), unet_lora_layers=lora_sd, safe_serialization=True)
    print(f"[lora] {time.time()-t0:.0f}s 已存 → {out}/pytorch_lora_weights.safetensors", flush=True)
    print("LORA_TRAIN DONE")


if __name__ == "__main__":
    main()
