#!/usr/bin/env python3
"""VGGT + LoRA + ScaleHead 封装（结构改进核心）。

- LoRA：只挂 aggregator 的 frame_blocks / global_blocks 的 qkv/proj/fc1/fc2
        （排除 patch_embed=DINO，冻结）。
- ScaleHead：从 aggregator 最后层 token(C=2048) 全局池化 → (log_s, shift)，
        末层零初始化 → 训练起点 depth_cal==depth（恒等，稳定）。
- forward 多返回 depth_cal / points_cal / log_s / shift，用于尺度监督。

结构事实来自 scripts/discover_lora_targets.py 实测：
  aggregator.{frame_blocks,global_blocks}.<i>.{attn.{qkv,proj},mlp.{fc1,fc2}}
  aggregator(images_5d) -> (tokens_list[len24], ps_idx=5); last tok (B,S,T,2048)
"""
import sys
from pathlib import Path
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "external" / "vggt"))
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map
from peft import LoraConfig, get_peft_model

DEFAULT_CKPT = ROOT / "external" / "vggt-mps" / "models" / "vggt_model.pt"
TOKEN_C = 2048


def build_lora_targets(vggt: nn.Module, leaf=("qkv", "proj", "fc1", "fc2")):
    """显式列出要挂 LoRA 的 Linear 全名（只 frame/global blocks，排除 DINO）。"""
    names = []
    for n, m in vggt.named_modules():
        if not isinstance(m, nn.Linear):
            continue
        if (".frame_blocks." in n or ".global_blocks." in n) and \
           n.split(".")[-1] in leaf:
            names.append(n)
    return names


class ScaleHead(nn.Module):
    """全局描述子 g(B,C) → (log_s, shift)，每场景一个全局尺度自由度。"""
    def __init__(self, c=TOKEN_C, affine=True):
        super().__init__()
        self.affine = affine
        self.net = nn.Sequential(
            nn.LayerNorm(c), nn.Linear(c, 256), nn.GELU(),
            nn.Linear(256, 2 if affine else 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)  # 零初始化 → 起点 log_s=0,shift=0（恒等）

    def forward(self, g):
        o = self.net(g)
        log_s = o[..., 0:1]
        shift = o[..., 1:2] if self.affine else torch.zeros_like(log_s)
        return log_s, shift


class VGGTScaleLoRA(nn.Module):
    def __init__(self, ckpt=DEFAULT_CKPT, r=16, alpha=32, dropout=0.05,
                 affine=True, lora=True, lora_targets=("qkv", "proj", "fc1", "fc2"),
                 enable_point=True, enable_track=True):
        super().__init__()
        base = VGGT()
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        base.load_state_dict(sd)
        # 训练纹理蒸馏时只需 depth 头；丢掉 point/track 头省显存/算力（forward 自带 None 守卫）
        if not enable_point:
            base.point_head = None
        if not enable_track:
            base.track_head = None
        self._lora_leaf = tuple(lora_targets)

        # 先抓 aggregator 对象引用（peft 包装后用它注册 hook 仍有效）
        self._agg = base.aggregator
        self._tok = None
        self._agg.register_forward_hook(self._grab_tokens)

        if lora:
            targets = build_lora_targets(base, leaf=self._lora_leaf)
            cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                             target_modules=targets, bias="none")
            self.vggt = get_peft_model(base, cfg)   # 自动只训 LoRA，其余冻结
        else:
            for p in base.parameters():
                p.requires_grad_(False)
            self.vggt = base

        self.scale = ScaleHead(TOKEN_C, affine=affine)  # 默认可训练

    def _grab_tokens(self, module, inp, out):
        # aggregator 返回 (tokens_list, ps_idx)
        toks = out[0] if isinstance(out, (tuple, list)) else out
        self._tok = toks[-1] if isinstance(toks, (list, tuple)) else toks

    def forward(self, images):
        """images: (S,3,H,W) 或 (B,S,3,H,W)。返回 preds 增加 depth_cal 等。"""
        self._tok = None
        preds = self.vggt(images)                       # hook 抓到 self._tok
        extr, intr = pose_encoding_to_extri_intri(preds["pose_enc"],
                                                   images.shape[-2:])
        tok = self._tok                                 # (B,S,T,2048)
        g = tok.mean(dim=(1, 2))                         # 全局池化 → (B,2048)
        log_s, shift = self.scale(g)                     # (B,1)
        B = log_s.shape[0]
        depth = preds["depth"]                           # (B,S,H,W,1)
        s = log_s.exp().view(B, 1, 1, 1, 1)
        t = shift.view(B, 1, 1, 1, 1)
        preds["depth_cal"] = depth * s + t
        preds["log_s"], preds["shift"] = log_s, shift
        preds["extrinsic"], preds["intrinsic"] = extr, intr
        return preds

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def num_trainable(self):
        tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        tot = sum(p.numel() for p in self.parameters())
        return tr, tot


if __name__ == "__main__":
    # 冒烟：实例化 + 前向；验证零初始化下 depth_cal == depth（恒等）
    import numpy as np
    sys.path.insert(0, str(ROOT / "external" / "vggt"))
    from vggt.utils.load_fn import load_and_preprocess_images

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    m = VGGTScaleLoRA().to(dev).eval()
    tr, tot = m.num_trainable()
    print(f"[smoke] 可训练参数 {tr:,} / 总 {tot:,}  ({100*tr/tot:.3f}%)")
    print(f"[smoke] LoRA 目标数 = {len(build_lora_targets(VGGT()))}")

    paths = sorted((ROOT / "data/dog/data_image/Dog_RGB").glob("*.JPG"))[:2]
    imgs = load_and_preprocess_images([str(p) for p in paths]).to(dev)
    with torch.no_grad():
        pr = m(imgs)
    d, dc = pr["depth"], pr["depth_cal"]
    print(f"[smoke] depth {tuple(d.shape)}  depth_cal {tuple(dc.shape)}")
    print(f"[smoke] log_s={float(pr['log_s'].mean()):.6f} shift={float(pr['shift'].mean()):.6f}")
    diff = (d - dc).abs().max().item()
    print(f"[smoke] |depth-depth_cal|max = {diff:.3e}  "
          f"{'✅ 恒等(零初始化正确)' if diff < 1e-4 else '❌ 起点非恒等'}")
