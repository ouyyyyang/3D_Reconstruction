"""
决定性验证: FM 逐步 loss 到底依不依赖"条件图像/目标比例"。
方法: base 模型(无LoRA), 算 matched(image_i, mesh_i) vs shuffled(image_i, mesh_j) 的 FM loss,
每对在多次随机 t/噪声 上平均。若 matched≈shuffled → 逐步loss几乎不看条件 → 平loss实锤、FM-loss选模型无望。
全程只前向(no_grad), 不训练。GPU2。
"""
import os, sys, json, numpy as np, torch
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HY3DGEN_MODELS"] = "/root/autodl-tmp/cv"
sys.path.insert(0, ".")
from hy3dshape.utils import get_config_from_file, instantiate_from_config

torch.manual_seed(0)
cfg = get_config_from_file("configs/abo_dit_lora_v2.yaml")
print("building model (VAE+DINOv2+DiT)...", flush=True)
model = instantiate_from_config(cfg.model)
model = model.cuda().eval()

print("building datamodule...", flush=True)
data = instantiate_from_config(cfg.dataset)
try:
    data.setup("fit")
except Exception as e:
    print("setup note:", repr(e)[:80], flush=True)
val_loader = data.val_dataloader()

K, R = 10, 16
raw = []
for b in val_loader:
    raw.append(b)
    if len(raw) >= K:
        break
print("collected", len(raw), "samples; keys:", list(raw[0].keys()), flush=True)
for k, v in raw[0].items():
    if torch.is_tensor(v):
        print(f"  {k}: {tuple(v.shape)} {v.dtype}", flush=True)


def to_cuda(b):
    return {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in b.items()}


samples = [to_cuda(b) for b in raw]


@torch.no_grad()
def loss_for(surf_b, img_b, R=16):
    ls = []
    for _ in range(R):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            contexts = model.cond_stage_model(image=img_b.get("image"), text=img_b.get("text"), mask=img_b.get("mask"))
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            latents = model.first_stage_model.encode(surf_b[model.first_stage_key], sample_posterior=True)
            latents = model.z_scale_factor * latents
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = model.transport.training_losses(model.model, latents, dict(contexts=contexts))["loss"].mean()
        ls.append(float(loss))
    return float(np.mean(ls)), float(np.std(ls))


def eval_set(tag):
    matched = [loss_for(samples[i], samples[i], R)[0] for i in range(K)]
    perm = list(range(1, K)) + [0]  # derangement
    shuffled = [loss_for(samples[i], samples[perm[i]], R)[0] for i in range(K)]
    mm, sm = np.mean(matched), np.mean(shuffled)
    print(f"\n[{tag}] FM loss  matched={mm:.4f}±{np.std(matched):.4f}  shuffled={sm:.4f}±{np.std(shuffled):.4f}  Δ(shuf-match)={sm-mm:+.4f}", flush=True)
    print("  matched :", [f"{x:.3f}" for x in matched], flush=True)
    print("  shuffled:", [f"{x:.3f}" for x in shuffled], flush=True)
    return {"tag": tag, "matched": matched, "shuffled": shuffled, "matched_mean": mm, "shuffled_mean": float(sm)}


results = {}
print("\n==== BASE (lora_B=0) ====", flush=True)
results["base"] = eval_set("BASE")

# 加载 step37000 LoRA 看看训坏后的 loss
ck = "/root/autodl-tmp/cv/Hunyuan3D-2.1-code/hy3dshape/output_folder/abo_lora_overnight/ckpt/ckpt-step=00037000.ckpt"
sd = torch.load(ck, map_location="cpu", weights_only=False)["state_dict"]
lora_sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
miss, unexp = model.model.load_state_dict(lora_sd, strict=False)
nl = sum(1 for k in lora_sd if "lora" in k.lower())
print(f"\nloaded {nl} lora tensors into model.model (unexpected={len(unexp)})", flush=True)
print("==== LoRA-37000 ====", flush=True)
results["lora37000"] = eval_set("LoRA-37000")

json.dump(results, open("/root/autodl-tmp/cv/Hunyuan3D-2.1-code/diag_fm_loss.json", "w"), indent=2)
print("\nDONE; saved diag_fm_loss.json", flush=True)
