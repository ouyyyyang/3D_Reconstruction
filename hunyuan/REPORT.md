# 基于 Hunyuan3D-2.1 的单图三维重建尺度校准 — 实验报告

> **课题**：解决基于 Hunyuan3D-2.1 的单图三维重建中的**尺度模糊（scale ambiguity）**问题，且贡献须**真正作用于主模型/主管线**（非纯后处理）。
> **数据**：Amazon Berkeley Objects (ABO)。**算力**：单张 RTX 5090（32 GB），仅用 1 卡。
> **代码/模型**：见本仓库 `code/` 与各子目录；权重已随附（绝对尺度回归头、相对尺度 MV-LoRA、纹理微调 LoRA）。

---

## 摘要

单张图片重建三维形状时存在三类**尺度模糊**，本项目逐一定位并处理，贡献均落在 Hunyuan3D-2.1 主干上：

1. **绝对尺度**（物体真实物理大小，米）：Hunyuan 输出无单位归一化网格。**冻结 Hunyuan 自带的 DINOv2 图像编码器 + 轻量回归头**预测真实最长边，尺寸相对误差中位数 **7.68%**，较"类别均值"先验基线（19.5%）**提升 2.5×**，逐类别 27/33 类胜出。
2. **相对尺度**（长宽高比例，尤其最薄轴）：诊断证明这是**单视角下"厚度不可观测"的信息问题**，而非模型能力问题。改用 Hunyuan 原生**多视角编码器 `DinoImageEncoderMV`** 提供条件 + **LoRA 微调 Shape-DiT 的 cross-attention**，最薄轴误差 r3 中位降到 **0.031**：较 Hunyuan 原生单视角基线（≈0.072）好 **2.3×**（自制数据集同集配对 0.0825→0.0469），较"朴素多视角"OOD 消融（0.144）好 4.6×，20/20 全部生成有效网格。
3. **纹理质量**（背面/不可见区）：用标准指标（LPIPS/PSNR/SSIM/CLIP-I/CMMD）量化，结论是"背面有可测的轻度退化、无重大短板"。进一步对 **Paint 主模型做 LoRA 微调**（含显存手术把 32 GB OOM 压到 18 GB 跑通），**完整 10 物体评估确认无纹理增益**（base≈FT），与"背面本质欠定"一致——纹理这条线的贡献在**量化评估**，不在微调（诚实的负结果）。

---

## 1. 引言与问题定义

Hunyuan3D-2.1 从单张图片生成带 PBR 材质的三维网格，但其输出是**归一化网格**（最长边≈2、无物理单位），且单视角输入天然存在信息缺失。我们把"尺度模糊"拆为三个可分别度量的子问题：

| 子问题 | 形式化 | 是否可由单图确定 | 本项目处理 |
|---|---|---|---|
| 绝对尺度 | 物体真实最长边 `S`（米） | 部分可（图像含类别/纹理/语境线索） | 回归模块预测 `S` |
| 相对尺度 | 三轴比例，关键是 `r3 = 最薄边/最长边` | **薄轴沿视线时不可观测** | 多视角条件 + DiT 微调 |
| 纹理质量 | 背面（输入不可见区）纹理保真 | **背面不可观测，靠生成幻想** | 标准量化 + Paint 微调 |

**评价口径**：绝对尺度用尺寸相对误差 `rel = |Ŝ−S|/S`（报中位数 `rel_med`，对重尾稳健）；相对尺度用薄轴误差 `|r̂3 − r3|`；纹理用配对图像指标 + 分布级 CMMD。

---

## 2. 背景：Hunyuan3D-2.1 主干结构（本项目改动的对象）

为说明"贡献作用于主模型"，先界定主干（均来自官方权重 `Hunyuan3D-2.1`）：

**形状分支（Shape）**
- **图像条件器** `SingleImageEncoder` → `DinoImageEncoder`（DINOv2-large，hidden 1024，image_size 518，每图输出 **1370** token = 1 cls + 37×37 patch）。
- **Shape-DiT** `HunYuanDiTPlain`：flow-matching（Linear path，预测 velocity），`depth=21`、`hidden=2048`、`num_heads=16`、`context_dim=1024`、qk-norm(rms)、**MoE 6 层 ×8 专家 top-2**；fp16 权重 6.9 GB（**≈3.4B 参数**）。在 4096 个 latent token 上去噪。
- **ShapeVAE**：`num_latents=4096`、`embed_dim=64`、width 1024、encoder 8 层 / decoder 16 层、点云规模 81920、`scale_factor=1.00395`；解码为隐式场 → marching cubes 出网格。

**纹理分支（Paint）** `hunyuan3d-paintpbr-v2-1`：基于 SD2.1 的**多视角 UNet**（`num_view=6`）+ DINOv2 条件，按输入照片为给定网格生成多视角 **PBR**（albedo + metallic-roughness），再反投影烘焙到 UV 贴图。

> 本项目的三处改动分别作用于：**条件器特征**（绝对尺度）、**Shape-DiT 的 cross-attention**（相对尺度）、**Paint UNet 的 attention**（纹理）。
>
> *可复现性说明*：上述主干规格（depth/hidden/MoE/参数量/token 数等）与 LoRA 注入位点引自云端 Hunyuan3D-2.1 官方源码，**本仓库不含该源码**（`external/` 仅放 VGGT 等）。本地可直接核验的是 `code/relative_scale_mv/abo_dit_mv_train.yaml`（rank 16、view_num 4、target_modules `to_q/to_k/to_v/out_proj`、z_scale_factor 1.00395）。

---

## 3. 数据集（ABO）

**Amazon Berkeley Objects (ABO)**：亚马逊真实商品的 3D 模型 + 目录照片 + 结构化元数据（含**实物尺寸**）。

### 3.1 绝对尺度数据集（`build_scale_dataset_full.py` → `scale_dataset_clean.csv`）
- **关联三张元数据表**：`3dmodels.csv.gz`（有几何的商品 id）∩ `images.csv.gz`（image_id→路径）∩ `listings_*.json.gz`（`product_type`=类别、`main_image_id`、`item_dimensions`）。
- **GT 物理尺寸**：取 `item_dimensions` 的 height/length/width，按单位换算到**米**（inch 0.0254 / cm 0.01 / mm 0.001 / m 1 / ft 0.3048）；`max_dim_m = max(h,l,w)`。
- **图像**：商品**主目录照片**（真实照片，单视角），从 ABO S3 `images/small/` 下载。
- **过滤**：须同时有 类别 + 主图 + 合法尺寸（max>0）。`scale_dataset_full.csv` 7785 行 → 清洗后 `scale_dataset_clean.csv` **7753 行**，覆盖 **33 个类别**。字段：`3dmodel_id, category, image, dim_h/l/w_m, max_dim_m`。
- **划分**：**分组感知 + 类别分层**（同一商品的变体/重复整组留在同侧防泄漏；`group_id`，seed 42，val_frac 0.15）→ **train 6529 / val 1224**。

### 3.2 形状/纹理实验数据（`sample_2000.csv` + GLB 网格）
- 从 ABO 取 **2000** 个带 GLB 网格的物体，作为相对尺度与纹理实验的物体池。
- **相对尺度**：用 GT 网格离线渲 4 视角（见 4.2），构成 `dit_data/{train,val}`，**train 500 / val 60**；几何端用 ShapeVAE 预处理的点云 surface（`*_surface.npz`）。
- **纹理**：对带 UV+baseColor 贴图的物体用 nvdiffrast 渲 PBR（见 4.3），`tex_examples.json` 列出 **150** 个训练物体；评测另取 held-out 物体。

### 3.3 各任务的图像模态（重要区别）
| 任务 | 条件图像来源 | 视角数 | 说明 |
|---|---|---|---|
| 绝对尺度 | ABO **真实商品照** | 1（单视角） | 训/评一致 |
| 相对尺度 | GT 网格**离线渲染** | 4 | 干净受控，隔离"多视角是否解掉薄轴" |
| 纹理量化 | 真实照片上色 vs GT 纹理 | 8 方位渲染对比 | 配对比较 |

---

## 4. 方法与训练细节

### 4.1 绝对尺度 —— 冻结编码器 + 回归头（模型 B）

**动机**：归一化网格丢失了绝对尺寸；但真实照片含类别、纹理粒度、语境线索，可在类别先验之外回归出物理尺寸。

**模型 B（最终方案，线性探针）**
- 冻结 **Hunyuan 自带 DINOv2-large**（fp32，`requires_grad=False`），取 **cls token（1024 维）**作为特征（`value_range=(0,1)`）。
- **回归头**：`LayerNorm(1024) → Linear(1024,256) → GELU → Dropout(0.3) → Linear(256,1)`，输出预测 `log(最长边/米)`；推理 `Ŝ = exp(·)`，按 `Ŝ` 等比缩放归一化网格。
- **训练**：先一次性预计算全量 train/val 的 cls 特征（确定性、无增广），再只训回归头 → AdamW `lr=1e-3`、`wd=1e-4`，**SmoothL1(Huber)** 损失，batch 256，**40 epoch**，CosineAnnealing，按 val `logmae` 存最优。

**模型 C（消融，端到端 LoRA 微调 DINOv2）**
- LoRA(r=16, α=32) 作用于 DINOv2 的 query/key/value/dense + 训回归头，带数据增广（RandomResizedCrop294 / HFlip / ColorJitter）、bf16、梯度检查点，AdamW `lr=3e-4`。
- 结果 **8.95%，未胜过冻结版 B**（小数据上微调大编码器过拟合）→ 故最终采用 B。（模型 C 的训练/评估在云端 AutoDL，eval 产物未随仓库归档；可本地复现的是模型 B，见 `absolute_scale/abs_eval.json`。）

> 另有早期探索脚本 `train_scale.py`（timm 通用骨干 resnet50/ViT，224px、ImageNet 归一化），仅作基线对照，**非最终上报模型**；最终模型用的是 Hunyuan 自己的编码器（贡献作用于主干）。

### 4.2 相对尺度 —— 多视角条件 + LoRA 微调 Shape-DiT（主线成果）

**诊断（先证伪、再定方案）** —— 本节是相对尺度方法的 motivation，先把度量讲清楚，再用数据逐一定位根因。

**度量怎么算**：把生成网格和 GT 网格各算一个**有向包围盒（OBB）**，三条边长由大到小记 `d₁ ≥ d₂ ≥ d₃`，定义两个**纯形状比例**（与物体绝对大小无关，只看"扁不扁"）：
- **`r2 = d₂/d₁`**（中间轴 ÷ 最长轴；两条长轴通常都落在物体轮廓里 → **可观测**）；
- **`r3 = d₃/d₁ = 最薄轴 ÷ 最长轴`**（**r3→0** 是薄片/billboard，**r3→1** 是立方/球；这就是要解的"薄轴比例"）。

**误差 = 生成比例与 GT 比例之差**：绝对误差 `|r̂3 − r3|`（取中位数记 `r3_abs_med`），有符号误差 `r̂3 − r3`（取均值记 `r3_signed_mean`，**正 = 被增厚、负 = 被削薄**）。诊断在 60 个物体上分三种输入跑（`code/relative_scale_diag/char_relative.py`）：`rend` = GT 网格渲的**干净单视角**（DiT 先验，含 VAE 解码）、`real` = **真实单照片**、`vrt` = GT 表面只过 ShapeVAE **编码→解码的自重建**（VAE round-trip，**不含 DiT**）。三者构成误差分解 `vrt(VAE极限) ≤ rend(DiT单视角先验) ≤ real(再叠条件域差)`，用来看误差主要加在哪一段。

**发现一：错的是薄轴，而且是"回归到均值"的系统性偏差，不是 DiT/VAE 算力问题。** 按 r3 把物体分扁（r3<0.2）/厚（r3≥0.2），看**有符号**误差：**扁物被系统性增厚 `r3_signed = +0.187`、厚物被削薄 `−0.078`**（rend 单视角）——这是"输入看不到厚度 → 吐一个先验厚度"的典型签名（注意：不分组时正负相消、中位只有 0.028，**必须拆开扁/厚才看得见**）。同时**可观测轴 r2 的绝对误差仅 ~0.06**，而 **VAE 自重建（vrt）的 r3 误差只有 0.008**（≪ rend 的 0.077）→ **误差几乎全加在"DiT 在单视角下猜薄轴"这一段，VAE 与可观测轴都没问题**。

**发现二（决定性）：同物体、同 DiT，只换相机角度，r3 在 `0.006↔1.0` 之间剧烈摆动**（`char_viewrender.py`）。镜子：正面 0.40 / 侧面 0.02；项圈：正面 1.0（被当成立方体）/ 俯视 0.006（完美贴合 GT）。→ **薄轴沿视线方向时，在单张图里根本不可观测**，模型只能猜先验；换到能看见厚度的视角，r3 立刻恢复。**这把根因钉死成"信息缺失"（单视角看不到），而非"模型能力不足"**——也直接指向解法：**多视角**。

**发现三：两条朴素路线先被证伪，免得白训。**
- ① **base 直接喂多视角（zero-shot）**：stock DiT 没在多视角条件上训练过，属分布外（OOD），生成崩坏、不可用。
- ② **单视角下用 FM-loss 微调：根本没有可学的梯度信号。** 把（图 i，网格 i）**正确配对** vs（图 i，网格 j）**随机打乱配对**喂给 base，两者 flow-matching loss **几乎相等（matched 1.52 vs shuffled 1.48，差仅 0.04；按扩散时间 t 分 10 段每段 Δ≈0.001、还时正时负）**——**损失对"图和网格配得对不对"几乎不敏感**，自然学不到比例信息。果然首夜整夜 LoRA（lr 1e-4 / 37000 步）从 step 1000 起单调崩坏（"no surface"）= 负结果。
- **VAE 已排除**：上面 vrt 的 round-trip r3 误差仅 0.008，VAE 不是瓶颈。

> **结论（承接方法）**：相对尺度的根因是**单视角下薄轴几何不可观测**（信息问题），且单视角的 FM 训练对条件无信号。两者指向同一解法——**引入多视角**：既让薄轴变可观测，又让 FM loss 终于带上条件信号、可被微调学到（见下"方法"）。

**方法**
- **条件**：Hunyuan 原生 `DinoImageEncoderMV`（DINOv2-large，`view_num=4`，逐视角过编码器 + **固定 sincos 视角嵌入、无新增可学参数**，拼成 4×1370 token）。**多视角让厚度可观测 → FM loss 终于有信号**（训练 loss 真实波动）。
- **可训部分**：LoRA(rank 16) 作用于 **Shape-DiT cross-attention 的 q/k/v/out_proj**；其余冻结。标准 flow-matching（Linear/velocity）。
- **数据**：每个 GT 网格离线渲 **4 视角**（elev/azim = 15/0, 15/90, 20/200, 75/30 = 正/侧/后偏/俯，保证至少一个能看到厚度），512px RGBA、白底、padding，stack 成 `[4,3,H,W]`。train 500 / val 60。
- **优化**：lr `1e-5`、bf16 AMP、**梯度累积 8**、AdamW(β 0.9/0.99, wd 1e-2)、grad-clip 1.0、warmup 50 步 + cosine、`octree_resolution=256`。**step-750 早停**（训练中 gen-eval 曲线已平台 + 防小数据过拟合）。
- **训练中真实评估回调**（`MVGenEvalCallback`，不只看 FM loss）：每 250 步对 6 个固定物体实际生成网格、量 r3 误差。

### 4.3 纹理质量 —— 标准量化 + Paint 主模型 LoRA 微调

**(a) 标准量化**：给 **GT 形状**上色 `Paint(GT网格, 真实照片)`，与"GT形状+GT纹理"**同形状同姿态**逐视角配对，纯隔离纹理。指标：LPIPS(alex) / PSNR / SSIM / CLIP-I(ViT-B-32 laion2b，配对) + **CMMD**（CLIP-MMD，σ=10，小样本稳、分布级）。8 方位（正面 {0,45,315}/背面 {135,180,225}），按 GT 正背 CLIP 差异分对称/非对称。

**(b) PBR 训练数据**（`tex_render_data3.py`）：用 nvdiffrast `MeshRender`（正交相机，texture_size 512）的 **UV 采样**渲干净 albedo（避免光照污染），每物体 **6 视角**（ELEV=[0,0,0,0,90,-90], AZIM=[0,90,180,270,0,180] = 赤道 4 + 顶 + 底），每视角输出 `albedo / mr(金属-粗糙) / normal / pos` + 两种光照条件 `light_PL`(点光着色) / `light_AL`(环境/纯 albedo)。渲了 160 物体、用其中 150。

**(c) 显存手术 + LoRA 微调**：Paint 多视角模型（SD2.1 UNet + DINOv2-giant + 6 视角，且内部含 `unet` 与其深拷贝 `unet_dual`）**全量微调单卡 32 GB OOM**（≈30 GB）。手术后跑通：
- peft `inject_adapter_in_model` 向 Paint UNet **注入 LoRA**（rank 16，q/k/v/to_out.0），冻结主干，**可训参数仅 11.56M**；
- 对 `unet` 与 `unet_dual` **双双开梯度检查点**（双 UNet 激活翻倍是 OOM 根因）；
- `spawn` 启动法修 fork-CUDA 死锁、DDP `find_unused_parameters=True`。
- **结果：显存 30 GB → 18 GB**。配置 lr 1e-5、num_view 6、view_size 512、grad-accum 4、grad-clip 1.0；训练 150 优化步（= 150 物体上 4 epoch）落盘 LoRA ckpt：**133.5 MB 完整训练 ckpt（896 个 key 全为 LoRA + 最新一步优化器状态）**（`on_save_checkpoint` 过滤、`save_top_k=0`/`save_last` 只留一个）；部署用的精简推理 ckpt 去掉优化器后仅 **44 MB**（`models/texture/paint_lora.ckpt`，同 896 个 LoRA key）。
- 这证明纹理侧贡献同样**真正作用于 Paint 主模型**。

---

## 5. 实验设置

**硬件/环境**：单张 RTX 5090（32 GB）；torch 2.7 + CUDA 12.8（uv venv，py3.12）；渲染 pyrender/nvdiffrast + EGL。

**超参总表**

| | 绝对尺度 B | 相对尺度 MV-LoRA | 纹理 Paint-LoRA |
|---|---|---|---|
| 改动对象 | DINOv2 后接回归头 | Shape-DiT cross-attn | Paint UNet attn |
| 可训参数 | 回归头(~0.3M) | LoRA r16(q/k/v/out_proj) | LoRA r16 (11.56M) |
| 主干 | **冻结** | **冻结** | **冻结** |
| 优化器 | AdamW lr1e-3 wd1e-4 | AdamW(0.9,0.99) lr1e-5 wd1e-2 | AdamW lr1e-5 |
| 损失 | SmoothL1(log 尺寸) | flow-matching(velocity) | albedo+mr L2 + 一致性 |
| 精度/累积 | fp32 / — | bf16 / accum 8 | bf16 / accum 4 + grad-ckpt |
| 调度 | Cosine, 40 epoch | warmup50+cosine, **step-750** | max 600, 取 **step-150** |
| 数据量 | train 6529 | train 500 | 150 物体 |

**评测协议**：绝对尺度在 1224 个 held-out val 上对比"类别均值"基线（不看图、仅用训练集类别均值的先验估计器）；相对尺度在 20 个 held-out（含 12 扁物）上做 **base+MV vs MV-LoRA 配对**比较；纹理在 held-out 上做 base Paint vs LoRA Paint 配对比较。

---

## 6. 结果与分析

### 6.1 绝对尺度（✅ 有效）

| 分组 | 类别均值基线 rel_med | **模型 B rel_med** | 提升 |
|---|---|---|---|
| 全部 (1224) | 19.5% | **7.68%** | 2.5× |
| 厚物体 (874, r3≥0.2) | 18.6% | **6.48%** | 2.9× |
| 扁物体 (350, r3<0.2) | 22.8% | 12.3% | 1.85× |

- **逐类别 27/33 类胜过基线**：CHAIR 0.136→0.047、SOFA 0.140→0.048、RUG 0.228→0.056、LAMP 0.563→0.100、TABLE 0.400→0.126、BED 0.116→0.026…
- **输的类**（6/33）：WALL_ART 0.269→0.375、MATTRESS、PLANTER、CURTAIN 等——绝对尺寸物理欠定（壁画大小任意）或高度标准化（床垫尺码固定，基线已极准）。
- **意义**：基线"不看图"，模型用了图像 → 好 2.5×，证明**图像在类别先验之外确实带来尺寸信息**。
- **消融**：端到端 LoRA(模型 C) rel_med **8.95%，劣于**冻结线性探针(B) 7.68%（模型 C eval 在云端，未随仓库归档）。
- 文件：`absolute_scale/{abs_eval.json, abs_eval.log, abs_viz.png}`、模型 `absolute_scale/model/scale_head_B_frozen.pt`。

### 6.2 相对尺度（✅ 主线成果）

**训练中 gen-eval 曲线**（6 物体实际生成网格的 r3 误差中位）：step0 **0.250** → 250 0.147 → 500 0.0395 → 750 **0.0393**（平台 → 早停）。

**最终评估**（ckpt-750，20 held-out，配对）：

| 分组 | base+多视角（朴素, OOD 消融） | **MV-LoRA (ours)** | LoRA 消融增益 |
|---|---|---|---|
| 全部 (20) | 0.144 | **0.031** | 4.6× |
| **扁物体 (12)** | 0.118 | **0.028** | 4.2× |
| 厚物体 (8) | 0.170 | 0.052 | 3.3× |

> **基线口径（与 6.4b 一致，避免把 OOD 当 before）**：相对尺度有三个可比条件——(a) **原生单视角 base**（Hunyuan 出厂用法，喂 1 图），薄轴沿视线不可观测 = 问题本身，r3 误差参考 ≈0.072（出自 `relative_scale/summary.json` 单视角诊断集 n≈60，**与此处 20 物体非同一集**，属跨集参考）；(b) **base+多视角（朴素，OOD）**，把 4 视角直接喂没学过多视角的 stock DiT → 分布外，反而更差（0.144；6.4b 最扁 5 物上更崩到 0.229）；(c) **MV-LoRA（本文）** 0.031。

- 上表 **4.6×** 是**固定多视角条件、仅开关 LoRA 的消融**（隔离 LoRA 贡献）；base+多视角属 OOD，**仅作消融、非部署基线**。
- **面向部署的公平对比 = MV-LoRA（0.031）vs 原生单视角（≈0.072）≈ 2.3×**；自制数据集上有**同集完全配对**的更硬证据：同 100 物体，原生单视角 0.0825 → MV-LoRA 零样本 0.0469（1.76×，见 README §custom）。
- **20/20 全部生成有效网格（不崩）**，**18/20** 物体优于 base+多视角（消融口径）。
- 逐物体示例：B073P17RRM 0.150→0.003、B075HXJY3Y 0.204→0.001、B073P1F34X 0.479→0.026。
- 文件：`relative_scale_multiview/{mv_final_eval_v2.json, mvgen_eval_train_v2.txt}`、模型 `.../model/mv_lora_ckpt-step750.ckpt`；诊断存档 `relative_scale/`。

### 6.3 纹理质量

**标准量化**（40 物体，中位）：

| 分组 | LPIPS 正/背 | CLIP-I 正/背 |
|---|---|---|
| 全部 (40) | 0.175 / 0.165 | 0.879 / 0.859 |
| **非对称 (20)** | 0.311 / 0.326 | 0.863 / **0.830** |
| 对称/扁 (20) | 0.121 / 0.124 | 0.895 / 0.894 |

- **CMMD：正面 18.0 / 背面 21.7（+21%）**（CMMD 标量在云端 eval 计算、未随 `tex_eval_std.json` 落盘；LPIPS/CLIP-I 等表均可由该 json 本地复现）。结论：整体正/背接近，但**非对称物体背面确实更差**（CLIP-I↓、CMMD +21%），是纹理版的"单视角不可观测模糊"，但不破不糊。
- 文件：`texture/{tex_summary_std.png, tex_eval_std.json, tex_panel.png}` + 10 张 `*_painted_gt.png`。

**微调评估（完整 10 物体：确认无增益）**：推理注入 LoRA（**896/896 key 全部匹配加载**），对 10 个 held-out 重新上色配对比 base。修了早期渲染端 trimesh 场景图 bug（`No path from world→RootMesh`，加 Scene 摊平兜底 + 每物体容错续跑），**10/10 全部跑完**。8 方位平均后取中位（即"全局纹理"口径）：

| 全局指标(8视角平均) | base | 微调 FT | 变化 |
|---|---|---|---|
| LPIPS↓ | 0.229 | 0.228 | −0.001（噪声）|
| PSNR↑ | 18.01 | 18.05 | +0.04（噪声）|
| SSIM↑ | 0.827 | 0.827 | 0 |
| CLIP-I↑ | 0.826 | 0.826 | 0 |

四项指标 **base ≈ FT，无可测增益**（之前 2/10 的初步判断在 10/10 上坐实；无论按全局、还是按正/背拆，结论一致）。机理一致：纹理瓶颈是**背面本质不可观测**，150 步小 LoRA 在正面重画材质改善不了这种不可约模糊。**诚实定位**：Paint-LoRA 是"成功作用于 Paint UNet attention 的轻量微调、但无纹理增益"的**负结果**；要做成正向需加大训练（步数/物体）或换监督目标。微调 ckpt：`models/texture/paint_lora.ckpt`；评估见 `code/texture/tex_eval_std.py` 同款流程的 `tex_ft_eval`（10物体 json 在云端 `abo/phase1/tex_ft_eval/`）。

### 6.4 3D 模型结果与可视化

**(a) 端到端 3D 重建 gallery**（`gallery_results/gallery.png` + 每物体 `.glb`/`_tex.glb`）：6 个 ABO 家具，真实商品照 → Hunyuan3D-2.1 单图重建几何 → Paint 上色 → 多视角渲染（4 视角 turntable）。每行 `[输入图 | 重建几何 | 带纹理]`，并标注**绝对尺寸预测 vs GT**。CHAIR/STOOL/OTTOMAN/BED/DRESSER 重建为饱满 3D，SOFA 略扁。绝对尺寸（同 6.1 的回归头）：CHAIR 0.99/0.98m、OTTOMAN 0.92/0.91m、STOOL 0.95/0.94m（误差 <2%），BED 1.88/2.18m、DRESSER 1.39/0.98m（难例偏差大，与 6.1 重尾一致）。

> 注：单图重建对**薄/对称物（花瓶/桌面/灯）会塌成 billboard**（薄轴沿视线被吐成先验厚度，参见 6.2 `viewrender.json` 同类薄物——镜子/项圈/鼠标垫的视角崩塌），这正是 6.2 相对尺度问题的直观体现——故 gallery 选体量饱满的家具展示成功重建。

**(b) 相对尺度定性对比（公平 4 列）**（`relative_scale_multiview/relscale_compare/panel.png` + 各 `_gt/_mono/_base/_lora.glb`）：5 个最扁 held-out 物体，四列 `[GT | base 单图(原生) | base+多视角(OOD) | MV-LoRA(ours)]`（含一个强调厚度的侧视角）。**关键:加入"base 单图"是公平基线——Hunyuan 原生即单图输入,喂多视角属分布外(OOD)**;单图列才是真正该比较的原生基线。

| 物体 | GT r3 | base 单图 | base+多视角(OOD) | **MV-LoRA(ours)** |
|---|---|---|---|---|
| B06X3W3YQD | 0.006 | 0.016 | 0.530 | **0.012** |
| B07255WMBH | 0.012 | 0.111 | 0.024 | 0.031 |
| B073P17RRM | 0.041 | **1.000**(塌成立方体) | 0.270 | **0.127** |
| B075HXJY3Y | 0.045 | 0.054 | 0.103 | **0.046** |
| B075YL2S65 | 0.046 | 0.094 | 0.323 | **0.066** |
| **r3 误差中位** | — | 0.048 | 0.229 | **0.019** |

> 口径：表内各物体格为 r3 **数值**（与 GT r3 比看偏差），末行为 |r3−GT| **误差中位**。OOD 列 r3 取自 `relscale_compare.json` 的 `base_r3`；`panel.png` 标注来自较早渲染、与落盘 json 略有出入，一律以 json 为准。

- **结论(经得起公平检验)**:① **base 单图**在薄物上常把薄轴当厚(B073P17RRM 扁相框→r3=1.0 实心立方体,B07255QQ 镜子偏厚)——这正是单视角薄轴不可观测的直接证据;② **base+多视角是最差的(0.229)**,因 OOD 生成崩坏噪声——故不能用它充当"before";③ **MV-LoRA 误差中位 0.019,优于原生单图(0.048)和 OOD 多视角(0.229)**,薄板干净贴合 GT。即 MV-LoRA 同时打败了原生基线与朴素多视角基线。

---

## 7. 局限

- **相对尺度**：推理需物体的**多张视图**（输入从单图→多图），这是解掉薄轴不可观测的代价；评估用干净 GT 渲染的 4 视角（受控隔离），真实多照片的域差未单独评估；20 物体规模偏小。
- **绝对尺度**：扁/歧义类（壁画/镜/灯）单图物理欠定，反不如基线；rel_mean 17.4% 有重尾。
- **纹理**：完整 10 物体微调评估确认无增益（FT eval 产物在云端 `abo/phase1/tex_ft_eval/`）；背面退化本质不可约。
- 全程单卡，数据规模（相对 500 / 纹理 150）受限于算力与磁盘。

---

## 8. 结论

三类尺度模糊的贡献**都真正作用于 Hunyuan3D-2.1 主模型/管线**：
- **绝对尺度**：冻结主干编码器 + 回归头，rel_med **7.68%（2.5× 基线）**。
- **相对尺度**：定位为单视角薄轴不可观测，用**多视角条件 + LoRA 微调 Shape-DiT** 解决，r3 中位 **0.031**——较原生单视角（≈0.072）好 **2.3×**（自制数据同集配对 1.76×），较"朴素多视角"OOD 消融（0.144）好 4.6×。
- **纹理**：标准量化为"背面轻度、不可约退化"无重大短板；并**成功对 Paint 主模型做 LoRA 微调**（显存 32G→18G 跑通），**完整 10 物体评估确认无增益**（与背面欠定一致，诚实负结果）。

---

## 附录 A：复现与文件清单

| 子问题 | 模型权重 | 关键脚本/配置 | 结果 |
|---|---|---|---|
| 绝对尺度 | `absolute_scale/model/scale_head_B_frozen.pt`（配冻结 dinov2-large） | `code/absolute_scale/abs_eval.py`；训练 `scale_module/hunyuan_scale.py --mode frozen` | `abs_eval.json`, `abs_viz.png` |
| 相对尺度 | `relative_scale_multiview/model/mv_lora_ckpt-step750.ckpt`（仅 LoRA ~60MB） | `code/relative_scale_mv/{abo_dit_mv_train.yaml, dit_asl_mv.py, mv_render_data.py, mv_gen_eval_callback.py, mv_final_eval.py, run_mv_train.sh}` | `mv_final_eval_v2.json` |
| 纹理 | 推理 LoRA ckpt `models/texture/paint_lora.ckpt`（44MB 精简、896 key；完整训练 ckpt 133.5MB 在 `texture/model/`。注：`*.ckpt` 受 .gitignore 限制不入 git，随提交包/云端分发） | `code/texture/{tex_eval_std.py, paint_gt.py}`；`tex_render_data3.py`、`paint_ft.yaml`（云端） | `tex_eval_std.json`, `tex_summary_std.png` |

**推理用法**
- 绝对尺度：`dinov2-large`(冻结) → cls 特征 → `scale_head_B_frozen.pt` 回归头 → `exp(·)` 即最长边(米)。
- 相对尺度：按 `abo_dit_mv_train.yaml` 构 `Diffuser`（conditioner=DinoImageEncoderMV view_num4 + LoRA）→ load `mv_lora_ckpt-step750.ckpt` → 喂 4 视角生成。
- 纹理：peft 向 Paint UNet 注入同构 LoRA(r16, q/k/v/to_out.0) → load LoRA ckpt → 正常上色。
