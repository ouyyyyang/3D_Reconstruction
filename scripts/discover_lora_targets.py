#!/usr/bin/env python3
"""探明 VGGT 真实结构（不靠猜）：
  ① aggregator 下所有 nn.Linear 的叶子名 → LoRA target_modules
  ② 各 head 名字
  ③ 跑一次极小前向，打印 aggregated_tokens_list 结构与通道维 C → ScaleHead 输入
"""
import sys
from pathlib import Path
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external" / "vggt"))
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images

W = ROOT / "external" / "vggt-mps" / "models" / "vggt_model.pt"

m = VGGT()
sd = torch.load(W, map_location="cpu", weights_only=True)
m.load_state_dict(sd)
m.eval()

print("=== 顶层子模块 ===")
for n, _ in m.named_children():
    print(" ", n)

print("\n=== aggregator 下 nn.Linear，按 block 家族区分（决定 LoRA 挂哪、冻哪）===")
fam = {}  # 家族(patch_embed/frame_blocks/global_blocks/...) -> set(叶子名), 计数
for n, mod in m.named_modules():
    if isinstance(mod, nn.Linear) and n.startswith("aggregator"):
        leafname = n.split(".")[-1]
        if ".patch_embed." in n or n.startswith("aggregator.patch_embed"):
            f = "patch_embed(DINO,冻结)"
        elif ".frame_blocks." in n:
            f = "frame_blocks(LoRA目标)"
        elif ".global_blocks." in n:
            f = "global_blocks(LoRA目标)"
        else:
            f = "其它: " + ".".join(n.split(".")[:2])
        fam.setdefault(f, {})
        fam[f][leafname] = fam[f].get(leafname, 0) + 1
for f, d in sorted(fam.items()):
    print(f"  {f}: " + ", ".join(f"{k}×{v}" for k, v in sorted(d.items())))

print("\n=== 一些可冻结模块（示例全名）===")
for key in ["patch_embed", "camera_head", "depth_head", "point_head", "track_head"]:
    hit = [n for n, _ in m.named_modules() if n.split(".")[0] == key or n == key]
    print(f"  {key}: {'存在' if hit else '无'}")

# 极小前向：拿 aggregated_tokens 结构与通道维
imgs_dir = ROOT / "data/dog/data_image/Dog_RGB"
paths = sorted(imgs_dir.glob("*.JPG"))[:2]
images = load_and_preprocess_images([str(p) for p in paths])
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
m = m.to(dev)
images = images.to(dev)
images = images[None]  # 加 batch 维 → (B=1, S, 3, H, W)，aggregator 要 5 维
print(f"\n=== 极小前向 images={tuple(images.shape)} ===")
with torch.no_grad():
    agg = m.aggregator(images)
# aggregator 返回 (aggregated_tokens_list, patch_start_idx) 之类
if isinstance(agg, (tuple, list)):
    toks = agg[0]
    print(f"aggregator 返回 {len(agg)} 项；第2项(ps_idx)= {agg[1] if len(agg)>1 else 'NA'}")
else:
    toks = agg
print(f"aggregated_tokens_list: type={type(toks)} len={len(toks) if hasattr(toks,'__len__') else 'NA'}")
last = toks[-1] if isinstance(toks, (list, tuple)) else toks
print(f"最后一层 token tensor shape = {tuple(last.shape)}  dtype={last.dtype}")
print(f">>> 通道维 C(ScaleHead 输入) = {last.shape[-1]}")
