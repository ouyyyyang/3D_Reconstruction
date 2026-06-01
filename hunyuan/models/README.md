# Hunyuan3D-2.1 尺度校准 — 模型权重

本目录是论文/作业《基于 Hunyuan3D-2.1 的单图三维重建尺度校准》的三个增量权重，
均**已剥离优化器状态、仅保留可用权重**。三者都是**增量权重，需配底模使用**。

> 方法、数据集、实验细节见上级目录 [`../REPORT.md`](../REPORT.md)。

## 依赖底模
- **Hunyuan3D-2.1**（官方）：相对尺度、纹理两个 LoRA 都加在它上面。
- **facebook/dinov2-large**（冻结）：绝对尺度回归头的输入特征来自它。

## 文件清单

| 文件 | 大小 | 作用对象 | 内容 |
|---|---|---|---|
| `absolute_scale/scale_head.pt` | 1.1M | 冻结 DINOv2-large 之后 | 回归头权重 + 指标 |
| `relative_scale/mv_dit_lora.ckpt` | 21M | Shape-DiT cross-attention | LoRA(r16, q/k/v/out_proj) |
| `texture/paint_lora.ckpt` | 47M | Paint 多视角 UNet attention | LoRA(r16, q/k/v/to_out.0) |

---

## 1. 绝对尺度回归头 `absolute_scale/scale_head.pt`
预测物体真实最长边（米）。验证集（1224，ABO）：**rel_med 7.68%**（类别均值基线 19.5%，2.5×）。

```python
import torch, torch.nn as nn, torchvision.transforms as T
from PIL import Image
# 1) 加载冻结的 Hunyuan DINOv2-large 编码器 (从 Hunyuan3D-2.1 的 conditioner 取)
#    enc(x, value_range=(0,1)) -> [B, 1370, 1024]; 取 cls = [:,0]
class Head(nn.Module):
    def __init__(s, d=1024):
        super().__init__(); s.net = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d,256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256,1))
    def forward(s, x): return s.net(x).squeeze(-1)

head = Head(); ck = torch.load("scale_head.pt", map_location="cpu")
head.load_state_dict(ck["head"]); head.eval()
tf = T.Compose([T.Resize(294), T.CenterCrop(294), T.ToTensor()])
x = tf(Image.open("photo.jpg").convert("RGB"))[None]
cls = enc(x, value_range=(0,1))[:, 0].float()
size_m = float(torch.exp(head(cls)))   # 预测最长边(米); 按它等比缩放归一化网格
```

## 2. 相对尺度 MV-LoRA `relative_scale/mv_dit_lora.ckpt`
解决单视角下"最薄轴不可观测"。需 **4 视角**输入。验证集（20，含 12 扁物）：r3 误差 **0.144→0.031（4.6×）**。

```python
# state_dict 为纯 LoRA 键 (336)，键形如 model.<...>.{to_q,to_k,to_v,out_proj}.lora_{A,B}...
# 用法: 按 configs/abo_dit_mv_train.yaml 构 Diffuser(conditioner=DinoImageEncoderMV view_num=4,
#       lora_config rank16 target q/k/v/out_proj)，再 load 本 state_dict 进 DiT，喂 4 视角生成。
ck = torch.load("mv_dit_lora.ckpt", map_location="cpu")
lora_sd = ck["state_dict"]   # 注入 LoRA 后 load_state_dict(lora_sd, strict=False)
```

## 3. 纹理 Paint-LoRA `texture/paint_lora.ckpt`
对 Paint 主模型的 LoRA 微调（896 LoRA 键）。⚠️ **初步评估未见增益**（详见 REPORT 第 6.3 节）——
发布此权重用于复现/记录，不代表纹理提升。

```python
from peft import LoraConfig, inject_adapter_in_model
# mvunet = paint.models["multiview_model"].pipeline.unet
inject_adapter_in_model(LoraConfig(r=16, lora_alpha=16,
    target_modules=["to_q","to_k","to_v","to_out.0"], lora_dropout=0.0), mvunet)
ck = torch.load("paint_lora.ckpt", map_location="cpu")
# ckpt 键前缀 "unet.unet."；注入后的模块键为 "unet."，load 时去掉 "unet." 前缀对齐
sd = {k[len("unet."):] if k.startswith("unet.") else k: v for k,v in ck["state_dict"].items()}
mvunet.load_state_dict(sd, strict=False)
```
