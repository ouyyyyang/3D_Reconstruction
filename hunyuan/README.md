# 结果存档（从云端 AutoDL GPU2 同步）

> 项目：基于 Hunyuan3D-2.1 的单图三维重建 · 尺度校准。更新 2026-06-03。
>
> **总报告见 [REPORT.md](REPORT.md)**（方法/效果/局限/如何使用，三类尺度模糊统一论述）。本文件是各子目录的存档索引。
>
> **注**：大二进制产物（`.glb/.obj/.mtl` 网格、`.jpg` 贴图、`.ckpt/.pt` 权重）不入库，存于云端 `/root/autodl-tmp/cv`，可由 [code/](code/) 下脚本重新生成；仓库只保留代码、文档与小体积结果（`.json/.txt` 指标、汇总图）。

## absolute_scale/ — 绝对尺度模块（已完成、有效）

- **abs_viz.png**：米制坐标轴可视化（轴=尺子）。6 类代表性物体，左=按**预测**最长边(米)缩放、右=按**真实**最长边(米)缩放，**同一形状、共享刻度**→唯一差别即整体大小。误差小则蓝绿同大小，误差大（WALL_ART 41.6%）肉眼可见差异。
- **abs_eval.json / abs_eval.log**：独立干净评估（1224 val，防泄漏分组划分）。

**核心数字（模型B = 冻结 Hunyuan DINOv2 + 回归头）**：

| 分组 | 类别均值基线 rel_med | 模型B rel_med | 提升 |
|---|---|---|---|
| 全部(1224) | 19.5% | **7.68%** | 2.5× |
| 厚物体(874) | 18.6% | **6.48%** | 2.9× |
| 扁物体(350) | 22.8% | **12.3%** | 1.85× |

- 逐类别 **27/33 类胜过基线**；输的集中在 WALL_ART/MATTRESS/PLANTER 等绝对尺寸物理欠定或高度标准化的类。
- **baseline 含义**：Hunyuan 本身输出归一化 mesh、**完全无绝对尺度**；这里的「baseline」是**不看图、只用类别均值**的先验估计器。模型B 用了图像 → 比它好 2.5×，证明图像在类别先验之外确实带来尺寸信息。

## relative_scale/ — 相对尺度【诊断阶段】存档（定位根因，已转多视角并做成）

> 本目录是**诊断/调查记录**；正式成果在下方 `relative_scale_multiview/`。

- **relative_scale_findings.md**：完整调查存档（根因、失败指纹、多视角方向、恢复点）。
- 数据：
  - `eval_early_ckpts.json`：早ckpt扫描（上一夜LoRA从step1000就崩）。
  - `diag_fm_loss.json` / `diag_tbin.json`：FM逐步loss对条件SNR极低（matched≈shuffled，全t段Δ≈0）。
  - `summary.json` / `rows.json`：60 val 失败指纹（薄轴r3回归均值：扁物+0.187/厚物−0.078；VAE非瓶颈）。
  - `viewrender.json`：**多视角可观测性实验**（同物体r3随视角0.006↔1.0）→ 实锤「单视角薄轴不可观测」=信息问题。
- **结论**：相对尺度薄轴是单视角下的几何不可观测模糊；方向定为**多视角条件**，但训练前需先拿 MV zero-shot baseline（见存档恢复点）。

## relative_scale_multiview/ — 相对尺度【主线成果】多视角条件 LoRA 微调 DiT（✅ 做成）

- **model/mv_lora_ckpt-step750.ckpt**：仅 LoRA 权重(~60MB)。多视角条件(`DinoImageEncoderMV` 4视角，无新增参数) + LoRA(q/k/v/out_proj, rank16) 微调 Shape-DiT 的 cross-attention，标准 flow-matching loss，step-750 早停。
- **mv_final_eval_v2.json**：20 held-out val 的配对评估（base+MV vs MV-LoRA）。
- **mvgen_eval_train_v2.txt**：训练中 gen-eval 曲线（6物体 r3 误差：step0 0.250→500 0.039→750 平台）。

**核心数字（r3=最薄边/最长边 的误差中位，配对对比）**：

| 分组 | base+多视角（朴素, OOD 消融） | MV-LoRA (ours) | LoRA 消融增益 |
|---|---|---|---|
| 全部(20) | 0.144 | **0.031** | 4.6× |
| **扁物体(12)** | 0.118 | **0.028** | 4.2× |
| 厚物体(8) | 0.170 | 0.052 | 3.3× |

- 20/20 全部生成有效 mesh（不崩），18/20 优于 base+多视角（消融口径）。**面向部署的公平对比** = MV-LoRA(0.031) vs 原生单视角(≈0.072，跨集参考) ≈ 2.3×；自制数据同集完全配对 0.0825→0.0469（1.76×）。base+多视角属 OOD、仅作消融非部署基线（详见 REPORT.md §6.2 口径）。
- **代价**：推理需物体的多张视图（单图→多图）——这是解掉薄轴不可观测的前提。
- **定性对比图**：`relscale_compare/panel.png`（5 个最扁 held-out 物体，4 列 `[GT | base单图(原生) | base+多视角(OOD) | MV-LoRA(ours)]`，斜视+侧视）。另在 [custom_results/abo_figure/](custom_results/abo_figure/) 有**拆成独立列的干净图**（输入 / 基线 / 本文，可直接放进论文 figure）——以 B06X3W3YQD 扁物为例：base+多视角 r3=0.530（增厚成碎块）→ **MV-LoRA r3=0.012（复原成薄片）**，GT r3=0.006。

## texture/ — 纹理质量量化评估（标准指标，40 物体）+ Paint 主模型 LoRA 微调

- **tex_summary_std.png**：正面(可见) vs 背面(幻想) 的 LPIPS/CLIP-I 柱状图（ALL/非对称/对称），标题含 CMMD。
- **tex_eval_std.json**：40 物体逐视角 LPIPS/PSNR/SSIM/CLIP-I + 对称性 sym_div。
- **tex_panel.png**：早期 5 物体的 `[Hunyuan上色 | GT]` 正/背面定性对照（含 *_az0/az180_painted_gt.png）。
- **方法**：给 **GT 形状**上色 `Paint(GT glb, 真实照片)` → 与「GT形状+GT纹理」**同形状同姿态**逐视角配对比，纯隔离纹理。**标准指标（非自创）**：LPIPS(alex,主) / PSNR / SSIM / CLIP-I(配对) + **CMMD**(CLIP-MMD，小样本稳，分布级)。40 物体跨 12 类(含非对称 CABINET/DRESSER/HEADBOARD/WALL_ART…)；按 GT 正背差异分对称/非对称。

**核心数字（中位）**：

| 分组 | LPIPS 正/背 | PSNR 正/背 | SSIM 正/背 | CLIP-I 正/背 |
|---|---|---|---|---|
| 全部(40) | 0.175 / 0.165 | 16.5 / 17.0 | 0.825 / 0.830 | 0.879 / 0.859 |
| **非对称(20)** | 0.311 / **0.326** | 13.2 / 13.4 | 0.669 / 0.728 | 0.863 / **0.830** |
| 对称/扁(20) | 0.121 / 0.124 | 20.0 / 19.9 | 0.888 / 0.891 | 0.895 / 0.894 |

**CMMD（CLIP-MMD，↓=接近GT分布）：正面集 18.0 / 背面集 21.7（+21%）**

**结论**：① 整体正/背接近（对称物体拉平差距）；② **对称性分组揭示真相——非对称物体背面确实更差**（CLIP-I 0.863→0.830、LPIPS↑），对称物体背≈正；③ **CMMD 分布级最清楚：背面 +21% 远离 GT**。→ 修正「背面无缺陷」的粗结论：**背面纹理有可测的轻度退化**（非对称 + CMMD），但不破不糊，是纹理版的「单视角不可观测模糊」。
- 注：正面 LPIPS/PSNR 绝对值也不高，因 Hunyuan 按照片**重画材质、非像素级复刻** GT 布料——正面是可达上限、背面在其下。

**Paint 主模型 LoRA 微调（✅ 跑通，❌ 完整 10 物体确认无增益）**：做了显存手术（向 Paint UNet 注入 LoRA 只训 11.56M + 对 unet/unet_dual 双双梯度检查点 + spawn）把单卡显存从 30GB(OOM)降到 18GB，训练 150 步落盘 LoRA ckpt(134MB，896 key 全 LoRA + 优化器)。修了早期渲染端 bug 后**跑满 10 物体**评估（8 视角平均=全局纹理口径）：

| 全局指标 | base | 微调FT |
|---|---|---|
| LPIPS↓ | 0.229 | 0.228 |
| PSNR↑ | 18.01 | 18.05 |
| SSIM↑ | 0.827 | 0.827 |
| CLIP-I↑ | 0.826 | 0.826 |

四项 **base ≈ FT，无可测增益**（10/10 坐实初步判断；全局/正背口径结论一致）。机理：纹理瓶颈是**背面本质不可观测**，150 步小 LoRA 改善不了。→ **诚实定位：成功作用于 Paint UNet 但无增益的负结果**；纹理这条线的贡献在量化评估、不在微调。详见 [REPORT.md](REPORT.md) 第三节。

## custom_results/ — 自制数据集 跨域泛化 + 域适应实验（✅ 做成）

> 用 ModelScope `authcu/cv_custom_data`（100 个 ABO 外的多样物体：乐器/车/角色/建筑/工具…）验证相对尺度 MV-LoRA 的**外部有效性**。完整方法/结果见 [custom_dataset_experiment_REPORT.md](custom_dataset_experiment_REPORT.md)。

**① 零样本泛化（100 物体，r3 误差中位）**

| 方法 | 全部 | 扁物(26) | 厚物(74) |
|---|---|---|---|
| 单视角 base | 0.0825 | 0.0512 | 0.0973 |
| base+多视角 | 0.1353 | 0.0948 | 0.1408 |
| **ABO-LoRA 零样本(ours)** | **0.0469** | **0.0245** | **0.0588** |

ABO 训的 MV-LoRA **零样本迁到全新自制数据**：整体比 base+多视角好 **2.9×**、扁物 **3.9×**，逐物体 **71/98**（可比对象上；另 2 个 base+多视角未生成有效输出、未计入）胜 base+多视角 → 薄轴修正是**可泛化的方法能力**，非 ABO 过拟合。另：MV-LoRA 零样本（0.0469）也优于**原生单视角 base**（0.0825）——同 100 物体完全配对，是"打败出厂单视角"的最硬证据。

**② 域适应微调（留出 20 物体）**：从 ckpt-750 热启动续训 80 自制物体，最优 step400 r3=0.0298（n=19，1 物体未生成）≈ 零样本 0.0273（n=20）（**未超零样本**；两中位略跨不同子集）→ 方法泛化已足够强，**无需按域重训**（小数据微调易漂移，有价值的 null result）。

**产物**：
- `custom_baseline.json` / `custom_mv_eval.json` / `custom_ckpt_select.json`：三/四方法 r3 评估
- `custom_scatter_zeroshot.png`：三方法 GT-vs-预测散点（扁物从散乱高位→紧贴对角线）
- [`abo_figure/`](custom_results/abo_figure/)：ABO 定性三联（输入/基线/本文，独立列图）
- [`custom_figure/`](custom_results/custom_figure/)：自制数据定性三联（opulent_rug / stone-wall：base+多视角增厚→MV-LoRA 复原）+ `composite_panel.png`（6 物体 4 列合成）
- 代码：[`code/custom_generalization/`](code/custom_generalization/)（baseline/mv_eval/prep/ckpt_select/lora_eval/panel/scatter + 训练配置）
