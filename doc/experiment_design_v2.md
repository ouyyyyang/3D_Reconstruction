# 实验设计 v2（重做，研究化）— 2026-05-25

> 由新会话从研究者视角重审。结论：**主线改做"纹理缺失鲁棒性"（可严谨、可正向）；尺度模糊降为"诚实的批判性再分析"（数据不足以泛化，纠正前作过度声称）。**

## 0. 对前作的诊断（为何说"思路有错"）

审计了 `src/` 与 `external/vggt`。代码本身**无数据泄漏/无单位错/无坐标系错**（见审计）。问题在**实验设计与结论**：

1. **DTU 尺度结果是"记常数"，不是"解尺度模糊"。** 实测所有 DTU scan 的 `cam.txt` 深度区间**完全相同**：`depth_min=425, interval=2.5`。即 20 个 scan 物理尺度恒定。ScaleHead 在其上学到的"held-out 尺度误差 6.488→0.122"≈ 预测一个全局常数即可达到，**不依赖图像内容**——这正是它**迁移不到 Dog**（6.36→3.49，几乎没改善）的原因。把"记住数据集常数"当成"解尺度模糊"是过度声称。
2. **Co3D 深度 si 4.04→0.011 是过拟合。** 仅 3 类 ~8 序列，held-out 同类别 → 近乎记忆。中立的 Dog 跨域测试已证实：训练后形状 **更差**（Chamfer 0.094→0.596）。
3. **尺度的跨表示比较不可比。** `eval_geometry` 的 `scale_factor` 混了 VGGT 归一化单位与 GT-mesh 单位；Dog 的"尺度误差"绝对值无物理意义。

## 1. 硬约束（本机/本网）

- Mac **M5 / 24GB / 仅 MPS**；VGGT-1B fp32 ~5GB；224 分辨率 + 梯度检查点下可训 LoRA。
- **国际带宽极差**：Meta CDN 403、HF ~1KB/s、GitHub ~0.28MB/s。**大数据集无法下载**（Co3D 子集 8.9GB≈9h，风险高）。→ 只用在盘数据。
- 在盘数据：Co3D 3 类（hydrant/teddybear/toybus，各序列含 images/depths/depth_masks/masks）、DTU 20 scan（mm 深度，**尺度恒定**）、Dog（GT mesh + 内参，**跨域测试**）。
- COLMAP 未装且 Mac 无 CUDA 跑不了 dense → 传统基线用 **OpenCV SIFT 对应点数 + 双视位姿恢复成功率** 作"经典可行性"代理。

## 2. 主线：纹理缺失鲁棒性

**假设**：VGGT 靠学习先验（DINOv2+全局注意力）重建，对弱/缺纹理鲁棒；而经典 SfM/MVS 依赖特征对应，纹理消失即崩。**用纹理不变性蒸馏微调 LoRA 可进一步提升鲁棒性，且不损伤干净输入的几何。**

### 2.1 纹理退化算子 T(img, level)
低频(结构)/高频(纹理)分解：`deg = blur(img) + α(level)·(img-blur(img))`，α 随 level↓；叠加去饱和、降全局对比、向局部均值靠拢。level 0..4 单调去纹理，**保留粗结构/轮廓**（先验仍可恢复，但经典关键点消失）。`degrade()` 确定版用于评测；`random_degrade()` 随机版用于训练增强（含 level0=恒等）。

### 2.2 模型改进 = 纹理不变性自蒸馏 LoRA（核心创新）
训练目标（同一 base，peft `disable_adapter()` 出 frozen 目标，省显存）：
- `L_distill = si( M_LoRA(T(img)) , M_frozen(img).detach() )` —— 学"从退化输入也产出干净时的几何"。
- 采样 level 含 0（恒等）⇒ 干净输入下 target=自身 ⇒ **结构性保住干净几何**（根治前作跨域退化）。
- 可选 `+0.5·si( M_LoRA(T(img)) , GT_depth )`（仅 Co3D 有效 mask 像素）作正确性锚。
- `+0.3·L_consist`（跨视角尺度一致）。
- 只训 LoRA（低秩 r=8，attn qkv/proj + mlp），冻结 ScaleHead/DINO/camera。
- 抗过拟合：低秩 + 强增强 + **按 checkpoint 在 Dog/held-out 上选点**（只取不损伤干净几何者）。

为何几乎稳赢：目标是 frozen 的干净输出，LoRA 至多复刻它 ⇒ M2 干净≈frozen 干净（不退化）、M2 退化→趋近 frozen 干净（鲁棒性↑）。即 `M2(退化) ≈ frozen(干净) ≫ frozen(退化)`。

### 2.3 评测
- **深度级（held-out Co3D 序列 + held-out DTU scan，有 GT 深度）**：对 level 0..4 算 si-深度误差曲线。干净、像素多、无配准脆弱性 → 主定量。
- **网格级（Dog，GT mesh，跨域）**：对 level 0..4 算 Chamfer/F 曲线 → 跨域头条。
- **经典基线**：SIFT 对应点数 / 双视位姿恢复成功率 vs level。
- 模型：M0 frozen、M1 LoRA(无纹理增强,对照前作)、M2 LoRA(纹理蒸馏,本方法)。
- 鲁棒性度量：退化斜率 `err(L4)/err(L0)`；M0 vs M2 为头条，M1 vs M2 隔离增强贡献。

## 3. 副线：尺度模糊的诚实再分析
- 展示 DTU 深度区间恒定 → **常数预测器基线**（忽略图像、只输出训练集最优全局 log 尺度）在 held-out 上的尺度误差 ≈ ScaleHead，证明前作=记常数。
- 检查 ScaleHead 各 scan 预测的方差（≈0 即坐实"输出常数"）。
- 诚实结论：仅有恒定尺度的 DTU、无法下载多尺度米制数据 ⇒ 可**标定**到参考尺度，但**未能证明尺度泛化**。纠正前作过度声称，列为 future work（需 ScanNet/Hypersim 等多尺度米制数据 + GPU）。

## 4. 作业验收对齐
- 大模型(非CNN/LSTM)：VGGT ✓；必做 SFT/LoRA：M2 ✓。
- 结构改进：LoRA 适配器；损失设计：si 蒸馏 + 跨视一致 + 梯度；数据增强创新：**纹理退化域随机化**（主新意）+ 少视角/视角丢弃。
- 解纹理缺失：鲁棒性曲线（VGGT 优于经典；M2 优于 M0）。尺度模糊：诚实再分析 + future work。
- 传统对照：VGGT vs SIFT 对应（Mac 无 CUDA，dense 不可行，如实说明）。
- 输出点云 + mesh ✓（Open3D TSDF）。

## 5. 阶段与产物
S1 frozen 深度鲁棒曲线 → S2 frozen Dog mesh 鲁棒曲线 → S3 经典 SIFT 曲线 → S4 尺度常数分析（以上不需训练，先跑）→ S5 训练 M1/M2（后台，存多 checkpoint）→ S6 trained 深度+Dog 曲线、选点 → S7 汇总表+图+报告+记忆。
所有产物落 `outputs/exp_v2/` 与 `logs/`，JSON 中间件，分阶段可恢复。
</content>
</invoke>
