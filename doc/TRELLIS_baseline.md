# TRELLIS Baseline 结构 / 输入 / 输出 总结

> 论文：Structured 3D Latents for Scalable and Versatile 3D Generation（CVPR'25 Spotlight，arXiv 2412.01506）
> 代码：https://github.com/microsoft/TRELLIS ｜ 主页：https://microsoft.github.io/TRELLIS/

## 0. 一句话定位

TRELLIS 是一个**图像/文本 → 3D** 的大模型：用 **rectified flow（条件流匹配）Transformer** 在一个统一的**结构化潜变量 SLAT** 上生成 3D，可一次性解码成 **3D 高斯 / mesh / 辐射场** 三种格式。它**原生就是 flow-matching**，不需要任何"DDPM→flow"转换。

## 1. 输入与输出（与你的数据集对接）

| | TRELLIS 支持 | 与你作业的对接 |
|---|---|---|
| 输入 | 单张或多张图像（图像分支用冻结 **DINOv2** 抽特征做条件）；亦支持文本 | ✅ 你的数据集输入就是图片，正好匹配；少视角/多视角都行 |
| 输出 | `.ply`（3D 高斯）、`.glb`（带贴图 mesh）、辐射场 | 建议作为"三维重建结果"**同时导 mesh(.glb) + 高斯(.ply)**：mesh 用于几何评测/可视化并与 COLMAP+OpenMVS 基线对齐，高斯用于新视角渲染指标 |

> 备注：TRELLIS 是**对象级**（64³ 稀疏体素，mesh 升到 256³）。小物体效果好；房间/建筑等大场景不在其设计范围——这部分走传统基线做定性即可。

## 2. 架构总结

**核心表示 SLAT**：把 3D 物体编码为「稀疏激活体素 + 每体素局部潜码」——64³ 网格中约 2 万个激活体素，每个挂 8 维潜码 `z_i`。来源：多视角渲染 → 冻结 DINOv2 抽特征 → 投影到体素求平均 → Sparse-VAE 压成潜码。

**两阶段 rectified flow 生成**（均用 Conditional Flow Matching：`x_t=(1−t)x_0+tε`，损失 `‖v_θ−(ε−x_0)‖²`）：

1. **阶段一 𝓖_S（稀疏结构生成）**：生成"物体占据哪些体素"。Transformer + adaLN 注入时间步 + **cross-attention 注入图像条件（DINOv2）**。
2. **阶段二 𝓖_L（潜码生成）**：在结构上生成每体素潜码。稀疏卷积下/上采样 + 时间调制 Transformer + cross-attention 图像条件。

**解码器（与 SLAT 解耦，可分别训练）**：
- 3D 高斯解码器 𝓓_GS：每体素出 K 个高斯（位置/颜色/尺度/不透明度/旋转），损失 L1+D-SSIM+LPIPS
- Mesh 解码器 𝓓_M：FlexiCubes 参数 + SDF，升采样到 256³ 抽 0 等值面
- 辐射场解码器 𝓓_RF：局部 8³ CP 分解（Strivec 式）

**条件机制**：DINOv2（图像，冻结）/ CLIP（文本）特征作为 cross-attention 的 K/V；CFG 强度 3，训练 10% 条件丢弃。

## 3. 参数与发布变体

| 变体 | 参数量 | 条件 |
|---|---|---|
| TRELLIS-image-large | **1.2B** | 图像（**本作业用这个**） |
| TRELLIS-text-base/large/xlarge | 342M / 1.1B / 2.0B | 文本 |

训练：~500K 物体（Objaverse-XL、ABO、3D-FUTURE、HSSD），每物体 150 视角渲染；64×A100-40G、400K 步。推理：50 步、CFG=3、单卡约 10 秒、官方最低 16GB 显存。许可：MIT（个别子模块 diffoctreerast / Flexicubes 许可独立）。

## 4. 运行依赖与硬件要求（关键）

- **仅 Linux**（Windows 未充分测试，无 macOS）。
- **强制 NVIDIA GPU ≥16GB**，需 **CUDA Toolkit 11.8/12.2** 编译子模块。
- 依赖 **flash-attn / xformers / spconv / diffoctreerast / nvdiffrast / kaolin / mip-splatting**——**全部 CUDA 专有**。
- **零 macOS / Apple Silicon / MPS / CPU 支持**。

> **在 MacBook Air/Pro（Apple Silicon, MPS）上无法运行 TRELLIS**，本地安装会在编译 CUDA 子模块处必然失败。同类模型（Hunyuan3D / DiffusionGS / TRELLIS.2）同样 CUDA-only。**必须使用带 NVIDIA GPU 的 Linux 机器（云租用或实验室服务器）**。

## 5. 与本作业的对接

作业要求"对模型进行结构或数据上的优化，不只是直接 LoRA"。本方案**不是只做 LoRA**，三类改进齐全：

1. **结构优化**：在 𝓖_L/𝓖_S 的自注意力 Q/K/V/O、**cross-attention（图像条件入口，域适配关键）**、FFN 注入 **LoRA 适配器**；可选加一个轻量几何 refine 头 / 额外条件 token。
2. **损失设计**：在 CFM 之上加**几何监督损失**（DTU 真值的深度/法线/Chamfer，经高斯或 mesh 解码器）或多视角一致性损失。
3. **数据增强创新**：少视角采样 / FoV 抖动 / 视角丢弃 / 真实照片域随机化（缩小"渲染图域→真实照片域"差距）。

**冻结**：DINOv2、两个 VAE、三个解码器、基座 Transformer 权重；**只训** LoRA + 你加的损失/头。

**对比与消融**：冻结 TRELLIS（zero-shot）vs LoRA+改进后 TRELLIS vs 传统 COLMAP+OpenMVS vs COLMAP+2DGS；指标 PSNR/SSIM/LPIPS + Chamfer/F-score/法线一致性 + 耗时；消融逐项验证 LoRA / 几何损失 / 数据增强各自贡献。

**两种微调监督方案**：① 潜空间 CFM 微调（先把目标编码成 SLAT，只对 flow 速度损失反传，显存友好，**推荐**）；② 渲染损失微调（解码→渲染→图像/几何损失，效果直接但显存重，作低分辨率小幅 refine）。

## 6. 在你当前机器上的结论与建议路径

- 本机 = macOS 26.4.1 / Apple M5 / 24GB / 已装 uv 0.9.2 / 无 CUDA。
- **TRELLIS 训练与推理必须放到带 NVIDIA GPU 的 Linux 机器**（云 4090/A100 或实验室服务器）。
- **本机可做的**：自制数据集采集与预处理、代码开发、传统基线相关、文档/报告撰写。
- **环境**：远端 Linux GPU 机用 `uv` 建环境；代码用 git 分发（clone/pull），不要 tar/scp 整个项目。

## 7. 参考

- 论文 https://arxiv.org/html/2412.01506v1 ｜ 代码 https://github.com/microsoft/TRELLIS ｜ 主页 https://microsoft.github.io/TRELLIS/
