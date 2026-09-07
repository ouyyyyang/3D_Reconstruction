#!/usr/bin/env python3
"""评测：训练后 LoRA adapter vs 冻结 baseline，在 held-out Co3D 验证序列上比
尺度不变深度误差(si)。同一个模型先评(=baseline,LoRA零初始恒等)，再载入
训练好的 adapter+scale_head 评(=trained)，省显存。
"""
import sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "train"))
from model.vggt_scale_lora import VGGTScaleLoRA
from losses import si_log_loss
from co3d_data import Co3dSeqs
from safetensors.torch import load_file
from peft import set_peft_model_state_dict

ADAPTER = ROOT / "outputs/lora_run_real/lora_adapter/adapter_model.safetensors"
SCALEHEAD = ROOT / "outputs/lora_run_real/scale_head.pt"
RES, VIEWS, ITERS = 224, 3, 12


def eval_model(model, val, dev, seed=0):
    import random
    rng = random.Random(seed)              # 同种子→两模型看同样视角，公平
    errs = []
    with torch.no_grad():
        for _ in range(ITERS):
            b = val.sample(VIEWS, rng=rng)
            pr = model(b["images"].to(dev))
            e = si_log_loss(pr["depth_cal"], b["gt_depth"].to(dev), b["mask"].to(dev))
            errs.append(float(e))
    return float(np.mean(errs))


def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    val = Co3dSeqs(ROOT / "data/3d_cv/CO3D_DIR", ROOT / "data/3d_cv/CO3D_ANNO_3cat",
                   split="test", res=RES)
    model = VGGTScaleLoRA().to(dev).eval()

    t0 = time.time()
    base = eval_model(model, val, dev)
    print(f"[eval] 冻结 baseline si-depth-err = {base:.4f}  ({time.time()-t0:.0f}s)", flush=True)

    # 载入训练好的 adapter + scale_head
    sd = load_file(str(ADAPTER))
    set_peft_model_state_dict(model.vggt, sd)
    model.scale.load_state_dict(torch.load(SCALEHEAD, map_location="cpu"))
    model = model.to(dev).eval()

    trained = eval_model(model, val, dev)
    print(f"[eval] 训练后 LoRA   si-depth-err = {trained:.4f}", flush=True)

    imp = 100 * (base - trained) / base if base > 0 else 0
    print(f"[eval] 改善 = {imp:+.1f}%  ({'LoRA 更好✅' if trained<base else 'baseline 更好/无改善'})",
          flush=True)
    print("EVAL", "BETTER" if trained < base else "NOT_BETTER")


if __name__ == "__main__":
    main()
