# 优化方案（模型改进）详细实施文档

> 目标：在 baseline（冻结 VGGT → TSDF）之上做作业要求的"模型改进"，且同时解决任务书两问题。
> 已读 `external/vggt` 源码，本方案所有接入点基于实际代码结构。

## 0. 目标对齐

| 任务书问题 | 本方案手段 |
|---|---|
| 尺度模糊 | **尺度标定头**（结构）+ **米制/尺度损失**（损失）+ DTU 米制监督 |
| 纹理缺失（弱纹理鲁棒） | LoRA 提升弱纹理几何 + **域随机化数据增强** + VGGT vs COLMAP 对照 |

| 作业"模型改进"项 | 对应内容 |
|---|---|
| 网络结构优化 | ① LoRA 适配（注意力/MLP 插低秩模块）② **尺度标定头**（独立结构贡献） |
| 损失函数设计 | 尺度不变 + 米制对齐 + 跨视角尺度一致 + 几何监督 |
| 数据增强创新 | 少视角采样 + 视角丢弃 + 域随机化（弱纹理/手机域） |
| 必须 SFT/LoRA | LoRA（强制项）✔ |

## 1. 总体架构

```
N 视角图像
  │
  ▼
VGGT.aggregator  ── 冻结主干 + 注入 LoRA 适配器（可训练）
  │   └─ aggregated_tokens_list
  ├──────────────► camera_head（默认冻结）──► pose_enc → extr/intr
  ├──────────────► depth_head（默认冻结，可选解冻）──► depth_raw, depth_conf
  │                                                 │
  │   ┌── 全局池化(tokens) ──► ScaleHead(MLP, zero-init) ──► (log s, shift)
  │   ▼                                                        │
  └─► 用 (s, shift) 标定：depth_cal = exp(log s)·depth_raw + shift
                          points_cal = unproject(depth_cal, extr, intr)
  │
  ▼
监督：depth_cal / points_cal  vs  GT（DTU 米制 / Co3D 相对）
```

要点：ScaleHead 末层 **零初始化** → 训练起点 s=1, shift=0，即完全等价于原始 VGGT（稳定、不破坏预训练）。

## 2. 模型改动（细节）

### 2.1 LoRA 注入

**目标模块**：`aggregator` 内 frame_blocks / global_blocks 的注意力 `qkv`、`proj` 与 MLP `fc1`、`fc2`（均为 `nn.Linear`）。

**第一步：发现确切模块名**（不臆测，先打印）：
```python
# scripts/discover_lora_targets.py
import sys; sys.path.insert(0,"external/vggt")
from vggt.models.vggt import VGGT
import torch.nn as nn
m=VGGT()
names=set()
for n,mod in m.named_modules():
    if isinstance(mod,nn.Linear) and n.startswith("aggregator"):
        names.add(n.split(".")[-1])           # 收集叶子名: qkv/proj/fc1/fc2...
print(sorted(names))                          # 用于填 LoRA target_modules
```

**LoRA 配置**（用 `peft`，`uv pip install peft`）：
- `r=16`, `lora_alpha=32`, `lora_dropout=0.05`
- `target_modules` = 上一步发现的名字（典型 `["qkv","proj","fc1","fc2"]`）
- `modules_to_save` = ScaleHead（让它整体可训练）

**冻结策略**（用 `training/train_utils/freeze.py` 思路）：
- 冻结：`aggregator` 全部基础权重 + `patch_embed`(DINO) + `camera_head`
- 训练：LoRA 适配器 + ScaleHead +（可选）`depth_head`（消融对比解冻/不解冻）

### 2.2 尺度标定头 ScaleHead（核心结构贡献）

**输入特征**：`aggregated_tokens_list[-1]`（最后一层聚合 token，形状约 [B,S,P,C]）。对 S（视角）与 P（patch）维做 **masked mean pool** → 全局描述子 `g ∈ R^C`（"每场景一个"，因尺度是单一全局自由度）。

**结构**：
```python
class ScaleHead(nn.Module):
    def __init__(self, c, affine=True):
        super().__init__()
        self.affine=affine
        self.net=nn.Sequential(nn.LayerNorm(c), nn.Linear(c,256), nn.GELU(),
                               nn.Linear(256, 2 if affine else 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)  # zero-init→恒等起点
    def forward(self, g):
        o=self.net(g)
        log_s=o[...,0:1]
        shift=o[...,1:2] if self.affine else torch.zeros_like(log_s)
        return log_s, shift
```

**作用方式**（对每场景标定，全局单一自由度）：
- `depth_cal = exp(log_s) * depth_raw + shift`（affine；scalar 模式 shift=0）
- `points_cal = unproject_depth_map_to_point_map(depth_cal, extr, intr)`
- 消融：scalar-only vs affine；per-scene 全局 vs per-view 残差（默认 per-scene 全局，最契合"尺度是 1 个全局 DoF"的原理）。

为什么这能解尺度模糊：尺度模糊本质 = 重建只能恢复到差一个全局相似变换。ScaleHead 显式学习这个全局标量（用 DTU 米制真值监督），把"任意尺度"校到"米制/稳定" → 直接消除该自由度。

### 2.3 封装模块

新增 `src/model/vggt_scale_lora.py`：
```python
class VGGTScaleLoRA(nn.Module):
    """包住官方 VGGT：注入 LoRA + 挂 ScaleHead；forward 多返回 depth_cal/points_cal。"""
    def __init__(self, base_ckpt, lora_cfg, affine=True):
        ...  # 1) VGGT() 载 base_ckpt  2) peft 注入 LoRA  3) self.scale=ScaleHead(C,affine)
    def forward(self, images):
        preds = self.base(images)                      # 复用官方 forward
        extr,intr = pose_encoding_to_extri_intri(preds["pose_enc"], images.shape[-2:])
        g = masked_mean(preds_tokens)                   # 全局描述子
        log_s,shift = self.scale(g)
        preds["depth_cal"]  = (log_s.exp()*preds["depth"] + shift)
        preds["points_cal"] = unproject(preds["depth_cal"], extr, intr)
        preds["log_s"], preds["shift"] = log_s, shift
        return preds
```

## 3. 损失设计（细节，公式）

记 GT 深度 `D*`，预测原始 `D`，标定后 `D̂=exp(s)·D+t`；有效掩码 `M`（GT 有效 ∧ conf 高 ∧ 深度>0）。

1. **尺度不变深度损失**（管形状，与尺度无关）：
   `L_si = mean_M( (logD̂-logD*)² ) - λ_si·( mean_M(logD̂-logD*) )²`，λ_si=0.5
2. **米制对齐损失**（训练 ScaleHead、使输出米制；**仅 DTU**，因 Co3D 非米制）：
   `L_metric = mean_M( | D̂ - D* | )`
3. **点图损失**：`L_pts = mean_M( ‖points_cal - P*‖₁ )` 或对 GT 点云 Chamfer
4. **跨视角尺度一致正则**（治"视角越多越乱"）：
   `L_consist = Var_views( implied_scale_v )`，其中 implied_scale_v = 该视角中位 `D̂/D*`
5. （可选）**法线/梯度一致**：`L_grad = mean( |∇D̂-∇D*| )` 提升表面平滑

**总损失**：`L = w1 L_si + w2 L_metric + w3 L_pts + w4 L_consist (+ w5 L_grad)`
默认 `w=[1.0, 1.0, 0.5, 0.2, 0.1]`（写进 config，做权重消融）。
实现位置：在 `training/loss.py` 加 `ScaleGeoLoss`，或自写 `src/train/losses.py`。

## 4. 数据

### 4.1 训练数据（不可手搓，需 GT 相机+深度）

| 数据 | 角色 | 监督 | loader |
|---|---|---|---|
| **Co3D 子集**（3~5 类、各若干序列） | LoRA 主力（形状/相对几何） | L_si, L_pts, L_consist | 官方 `data/datasets/co3d.py` 现成 |
| **DTU 子集**（~15 train/若干 test 场景） | 尺度头**米制**监督 | + L_metric | **需写** `data/datasets/dtu.py` |
| Dog | held-out 评测（有 GT mesh） | — | 复用 eval_geometry.py |
| 自拍弱纹理 3~5 物体 | 定性 + VGGT vs COLMAP | — | `data/<obj>/images/` |

**DTU loader 契约**（继承 `BaseDataset`，`get_data` 每视角产出）：
`image(H×W×3)`、`intri_opencv(3×3 K 像素)`、`extri_opencv(4×4 world→cam OpenCV)`、`depth_map(H×W float 米制)`、可选 `mask`。DTU 提供标定相机与参考点云/深度；按 co3d.py 为模板改写。

**下载**：Co3D 取子集（按类别下载，HF 取标注 `JianyuanWang/co3d_anno`）；DTU 用开题报告链接，整理成上述契约。我提供 `scripts/prepare_co3d_subset.sh`、`scripts/prepare_dtu.py`。

### 4.2 数据增强（作业"创新"项；不需新增数据）

在内置 `training/data/augmentation.py`（cojitter/color_jitter/gray_scale）之上新增 `src/train/aug_extra.py`：
- **少视角采样**：每 iter 从序列随机取 N∈{3,6,9,12}（覆盖少图设定）
- **视角丢弃** view dropout：随机丢 0~30% 视角
- **域随机化**（弱纹理/手机域）：随机 JPEG 压缩、运动模糊、曝光偏移、低对比/局部纹理抑制（贴随机低纹理 patch，模拟弱纹理）
- 配置开关写进 yaml，做"有/无增强"消融

### 4.3 评测集
- 定量：Dog（GT mesh）；DTU test 场景（米制）
- 定性 + 弱纹理论证：自拍弱纹理物体，VGGT vs COLMAP 同图对照（COLMAP 崩、VGGT 不崩 = DL 优势证据）

## 5. 评测与指标

### 5.1 eval_geometry.py 扩展（测尺度模糊，必须加）
现版用**带缩放相似对齐**会把尺度误差吸收掉。新增模式：
- `--align rigid`：仅刚体对齐（不允许缩放）→ 残差含尺度误差
- 输出 **尺度因子误差** `|1 - s_fit|` 与 `|log s_fit|`（s_fit = 最优缩放）
- 同时报"相似对齐 Chamfer（形状）"与"刚体对齐 Chamfer（米制）"，两者差距 = 尺度模糊程度

### 5.2 指标矩阵
| 维度 | 指标 |
|---|---|
| 几何形状 | Chamfer / Accuracy / Completeness / F-score@{0.02,0.05,0.1}（相似对齐） |
| 尺度（尺度模糊） | 尺度因子误差、刚体对齐 Chamfer、相似vs刚体差距 |
| 弱纹理 | 弱纹理物体 Completeness；VGGT vs COLMAP 对照（成功/失败） |
| 配准质量 | registration fitness |
| （可选外观） | 留出视角渲染 PSNR/SSIM/LPIPS |

## 6. 消融实验矩阵

| 配置 | LoRA | ScaleHead | L_metric | 数据增强 | 目的 |
|---|---|---|---|---|---|
| B0 baseline（冻结 VGGT） | — | — | — | — | 地板线（已完成） |
| E1 | ✔ | — | — | — | LoRA 单独增益 |
| E2 | ✔ | scalar | ✔ | — | 加尺度头（标量） |
| E3 | ✔ | affine | ✔ | — | 仿射 vs 标量 |
| E4 | ✔ | affine | ✔ | ✔ | 全量（主结果） |
| E5 | ✔ | affine | ✔(去 L_consist) | ✔ | 一致性正则消融 |
| 视角扫描 | E4 在 N=3/6/9/12 | | | | 验证"少视角鲁棒" |
| 传统对照 | COLMAP / OpenMVS、tra 分支手写 SfM | | | | DL vs 传统 |

每格都跑 Dog + DTU test，记全套指标。

## 7. 训练配置（关键 yaml 项）

基于 `training/config/default.yaml` 改：
```yaml
common_config:
  img_size: 224          # Mac 冒烟用 224；GPU 全训可升 336/518
  patch_size: 14
  img_nums: [3, 12]      # 少视角设定
  load_depth: True
  augs: { 内置 cojitter/color_jitter/gray_scale 保留, 叠加 aug_extra }
checkpoint:
  resume_checkpoint_path: external/vggt-mps/models/vggt_model.pt
freeze: { aggregator_base: true, patch_embed: true, camera_head: true,
          lora: trainable, scale_head: trainable, depth_head: ablate }
lora: { r: 16, alpha: 32, dropout: 0.05, targets: <discover 脚本结果> }
loss_weights: { si: 1.0, metric: 1.0, pts: 0.5, consist: 0.2, grad: 0.1 }
optim: { name: AdamW, lr: 1e-4(lora)/5e-4(head), wd: 0.01, sched: cosine }
train: { steps: 冒烟 50 / 全量 ~10–30k, bs: 1 scene, grad_ckpt: true, amp: fp32(MPS) }
```

## 8. 执行顺序与 Mac/GPU 分工

**Phase A — Mac 本地（写码 + 冒烟，证明流程对，零成本）**
1. `discover_lora_targets.py` 拿确切模块名
2. 写 `src/model/vggt_scale_lora.py`（LoRA+ScaleHead 封装）
3. 写 `src/train/losses.py`、`aug_extra.py`、`train_lora.py`（单机训练循环，不依赖官方 DDP，便于 MPS）
4. 用 Dog/少量图 **冒烟 50 step**：loss 下降、shape OK、能存 adapter
5. 扩展 `eval_geometry.py` 加 rigid+尺度误差模式

**Phase B — 数据准备（Mac 本地可做）**
6. `prepare_co3d_subset.sh` 下 Co3D 子集 + 标注
7. `prepare_dtu.py` + 写 `data/datasets/dtu.py` loader（米制）
8. 接 `aug_extra` 到 dataloader

**Phase C — GPU（租单卡 4090/A100，git 同步）**
9. 全量 LoRA 训练（Co3D+DTU），按消融矩阵跑 E1–E5 + 视角扫描
10. 存各 adapter/ckpt

**Phase D — 评测与报告（Mac 本地）**
11. 各配置 + 传统基线，同口径跑 eval（Dog/DTU test/弱纹理）
12. 汇总指标表 + 对齐/渲染可视化，写报告与对比结论

## 9. 需新增/改动文件清单

| 文件 | 作用 |
|---|---|
| `scripts/discover_lora_targets.py` | 打印 LoRA 目标模块名 |
| `src/model/vggt_scale_lora.py` | VGGT+LoRA+ScaleHead 封装 |
| `src/train/losses.py` | L_si/L_metric/L_pts/L_consist/L_grad |
| `src/train/aug_extra.py` | 少视角/视角丢弃/域随机化 |
| `src/train/train_lora.py` | 训练循环（MPS 友好；GPU 同脚本放大） |
| `src/train/dataset_dtu.py` 或 `external/vggt/training/data/datasets/dtu.py` | DTU 米制 loader |
| `scripts/prepare_co3d_subset.sh` / `scripts/prepare_dtu.py` | 数据下载整理 |
| `src/eval_geometry.py`（改） | 加 `--align rigid` + 尺度误差 |
| `configs/lora_scale.yaml` | 全部超参/冻结/损失权重 |

## 10. 风险与对策

| 风险 | 对策 |
|---|---|
| LoRA 目标模块名猜错 | 先跑 discover 脚本，按实际名填 |
| MPS 上全训太慢/显存不足 | Mac 仅冒烟（少视角/224/bs1/grad_ckpt）；全训上 GPU |
| Co3D 非米制，尺度头学不到真尺度 | 米制监督只用 DTU；Co3D 只供 L_si/L_pts |
| ScaleHead 训练不稳 | 末层 zero-init（恒等起点）+ 小 lr + 先冻 depth_head |
| DTU loader 工作量 | 以 co3d.py 为模板；先用极小子集验证契约 |
| 自拍数据无 GT | 弱纹理只做定性 + COLMAP 对照；定量靠 Dog/DTU |

## 11. 验收对照

- [ ] 网络结构优化：LoRA + ScaleHead（+消融证明各自有效）
- [ ] 损失函数设计：尺度不变/米制/一致性/几何（+权重消融）
- [ ] 数据增强创新：少视角/视角丢弃/域随机化（+有无消融）
- [ ] SFT/LoRA：LoRA 适配（强制项）✔
- [ ] 解决尺度模糊：尺度误差↓、刚体 Chamfer↓（微调前后对比）
- [ ] 解决纹理缺失：弱纹理 Completeness↑、VGGT vs COLMAP 对照
- [ ] 与传统基线（COLMAP/OpenMVS/手写 SfM）同口径对比
- [ ] 输出三维点云 + 重建模型
```
