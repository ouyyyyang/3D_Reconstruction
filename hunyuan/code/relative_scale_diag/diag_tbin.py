"""
按时间 t 分桶, 看 base 模型的 matched vs shuffled FM loss 差在哪些 t 出现。
若高 t(接近干净, 决定粗形状/比例)处 matched<shuffled 出现可观 gap → 偏向高t的时间采样能暴露比例信号(便宜修法)。
若各 t 都无 gap → 必须上显式几何/比例辅助 loss。
纯前向, GPU2。
"""
import os, sys, json, numpy as np, torch
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HY3DGEN_MODELS"] = "/root/autodl-tmp/cv"
sys.path.insert(0, ".")
from hy3dshape.utils import get_config_from_file, instantiate_from_config

torch.manual_seed(0)
cfg = get_config_from_file("configs/abo_dit_lora_v2.yaml")
print("building model...", flush=True)
model = instantiate_from_config(cfg.model).cuda().eval()
data = instantiate_from_config(cfg.dataset)
try:
    data.setup("fit")
except Exception as e:
    print("setup note", repr(e)[:60], flush=True)
val = data.val_dataloader()

K, R = 10, 8
raw = []
for b in val:
    raw.append({k: (v.cuda() if torch.is_tensor(v) else v) for k, v in b.items()})
    if len(raw) >= K:
        break
print("collected", len(raw), flush=True)

tp = model.transport.path_sampler


def mean_flat(x):
    return x.reshape(x.shape[0], -1).mean(1)


@torch.no_grad()
def enc(b):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ctx = model.cond_stage_model(image=b.get("image"), text=b.get("text"), mask=b.get("mask"))
    with torch.autocast("cuda", dtype=torch.float16):
        lat = model.first_stage_model.encode(b[model.first_stage_key], sample_posterior=True) * model.z_scale_factor
    return ctx, lat


ctxs, lats = [], []
for b in raw:
    c, l = enc(b)
    ctxs.append(c)
    lats.append(l)


@torch.no_grad()
def loss_at_t(lat, ctx, tval, R=8):
    ls = []
    for _ in range(R):
        x1 = lat
        x0 = torch.randn_like(x1)
        t = torch.full((x1.shape[0],), tval, device=x1.device, dtype=x1.dtype)
        t2, xt, ut = tp.plan(t, x0, x1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.model(xt, t2, contexts=ctx)
        ls.append(float(mean_flat((out - ut) ** 2).mean()))
    return float(np.mean(ls))


tbins = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
perm = list(range(1, K)) + [0]
print("\n t  | matched | shuffled |  delta(shuf-match)", flush=True)
out = {}
for tv in tbins:
    m = np.mean([loss_at_t(lats[i], ctxs[i], tv, R) for i in range(K)])
    s = np.mean([loss_at_t(lats[i], ctxs[perm[i]], tv, R) for i in range(K)])
    out[f"{tv:.2f}"] = {"matched": float(m), "shuffled": float(s), "delta": float(s - m)}
    print(f"{tv:.2f} | {m:7.4f} | {s:8.4f} | {s - m:+.4f}", flush=True)
json.dump(out, open("/root/autodl-tmp/cv/Hunyuan3D-2.1-code/diag_tbin.json", "w"), indent=2)
print("DONE", flush=True)
