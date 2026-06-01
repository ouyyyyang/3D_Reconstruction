"""
多视角LoRA 最终严谨评估: 加载 ckpt-250, 对 N 个 held-out val 物体做配对对比:
  before = base+MV (disable_adapter)   vs   after = MV-LoRA
渲染/生成复用 MVGenEvalCallback 逻辑(与训练输入一致)。报 成功率 + r3误差中位 + 逐物体。
单视角 base 参考值 0.072(另一评估)。GPU2。
"""
import os, sys, json, numpy as np, torch
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["HY3DGEN_MODELS"] = "/root/autodl-tmp/cv"
os.environ["PYOPENGL_PLATFORM"] = "egl"
sys.path.insert(0, "./hy3dshape")
from hy3dshape.utils import get_config_from_file, instantiate_from_config
from hy3dshape.utils.mv_gen_eval_callback import MVGenEvalCallback

CKPT = "/root/autodl-tmp/cv/Hunyuan3D-2.1-code/hy3dshape/output_folder/abo_mv_v1/ckpt/ckpt-step=00000750.ckpt"
N = 20
OUT = "/root/autodl-tmp/cv/abo/phase1/mv_final_eval_v2.json"

cfg = get_config_from_file("hy3dshape/configs/abo_dit_mv_train.yaml")
print("build MV model...", flush=True)
model = instantiate_from_config(cfg.model).cuda().eval()
model.pipeline.device = torch.device("cuda")
model.pipeline.dtype = model.dtype
model.pipeline.set_surface_extractor(None)

# 用回调来准备 N 个物体(渲4视角+GT r3) + 复用 _gen_r3
cb = MVGenEvalCallback(val_dir="/root/autodl-tmp/cv/abo/dit_data/val",
                       glb_dir="/root/autodl-tmp/cv/abo/glb",
                       sample_csv="/root/autodl-tmp/cv/abo/sample_2000.csv",
                       n_objects=N, octree_resolution=256, seed=1234, image_size=518)
print(f"prepared {len(cb.objs)} objects", flush=True)


@torch.no_grad()
def gen_r3(mv_img, seed):
    return cb._gen_r3(model, mv_img, seed)


rows = []
for i, (mid, mv, gr3) in enumerate(cb.objs):
    rec = {"id": mid, "gt_r3": gr3}
    # before = base (disable LoRA)
    try:
        with model.model.disable_adapter():
            r3b = gen_r3(mv, 1234 + i)
        rec["base_r3"] = r3b
        rec["base_err"] = abs(r3b - gr3) if r3b is not None else None
    except Exception as e:
        rec["base_r3"] = None; print("base fail", mid, repr(e)[:50], flush=True)
    # load LoRA once (first iter)
    if i == 0:
        sd = torch.load(CKPT, map_location="cpu", weights_only=False)["state_dict"]
        lora_sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
        miss, unexp = model.model.load_state_dict(lora_sd, strict=False)
        nl = sum(1 for k in lora_sd if "lora" in k.lower())
        print(f"loaded {nl} lora tensors (unexpected={len(unexp)})", flush=True)
    # after = MV-LoRA
    try:
        r3a = gen_r3(mv, 1234 + i)
        rec["lora_r3"] = r3a
        rec["lora_err"] = abs(r3a - gr3) if r3a is not None else None
    except Exception as e:
        rec["lora_r3"] = None; print("lora fail", mid, repr(e)[:50], flush=True)
    rows.append(rec)
    print(f"[{i+1}/{len(cb.objs)}] {mid} gt_r3={gr3:.3f} | base+MV err={rec.get('base_err')} | MV-LoRA err={rec.get('lora_err')}", flush=True)
    json.dump(rows, open(OUT, "w"), indent=2)

# 注意: base 评估时 i==0 还没load lora, 但 i>0 的 base 是在 lora 已load后 disable_adapter → 等价base。i==0 base 也是base(未load)。一致。
def summ(key_succ, key_err, label):
    errs = [r[key_err] for r in rows if r.get(key_err) is not None]
    nsucc = sum(1 for r in rows if r.get(key_err) is not None)
    med = float(np.median(errs)) if errs else float("nan")
    print(f"  {label:14s}: succ={nsucc}/{len(rows)}  r3_err_med={med:.4f}", flush=True)
    return nsucc, med

print(f"\n==== 最终 held-out 评估 (n={len(rows)}) ====", flush=True)
summ("base", "base_err", "base+MV(before)")
summ("lora", "lora_err", "MV-LoRA(after)")
print("  单视角 base 参考: r3_err_med=0.072 (另一评估)", flush=True)
print("DONE", flush=True)
