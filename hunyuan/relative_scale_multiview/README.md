# 相对尺度 · 多视角 LoRA 微调（主线成果）

> 2026-05-29。解决单图三维重建的**相对尺度（长宽高比例）模糊**——具体是**薄轴 r3 = 最薄边/最长边**。

## 问题与方案（完整逻辑链）

1. **诊断**：相对尺度误差几乎全在**薄轴 r3**，且是单视角下的**几何不可观测模糊**——同一物体同一 DiT，仅换相机角度 r3 在 **0.006↔1.0** 剧烈摆动（见 ../relative_scale/viewrender.json）。单视角下厚度沿视线、轮廓里没有该信息，模型只能吐先验（扁物被系统性增厚 r3_bias +0.187）。VAE 非瓶颈。
2. **证伪朴素方案**：① base 直接喂多视角(zero-shot)不可用（OOD：部分崩、r3 0.146）；② 单视角 FM-loss 微调无信号（matched≈shuffled，整夜训练把模型练崩）。
3. **方案**：用 Hunyuan 原生 `DinoImageEncoderMV`（4 视角，固定 sincos 视角嵌入、无新增可学参数）做条件 + **LoRA(q/k/v/o, rank16) 微调 DiT cross-attn**；FM loss。多视角让厚度可观测 → FM loss 终于有信号（训练 loss 真实波动 1.1–1.9）。lr 1e-5、grad-accum 8、ckpt-step=750 早停（gen-eval 曲线在 750 步已平台 + 小数据过拟合）。

## 最终结果（v2 ckpt-750，20 个 held-out val，配对对比，r3 误差中位）

| 分组 | base+MV (before) | **MV-LoRA (after)** | 提升 |
|---|---|---|---|
| 全部 (20) | 0.144 | **0.031** | 4.6× |
| **扁物体 (12, gt_r3<0.2)** | 0.118 | **0.028** | **4.2×** |
| 厚物体 (8) | 0.170 | 0.052 | 3.3× |

- **20/20 全部生成有效 mesh（不崩）**；MV-LoRA 在 **18/20** 物体上优于 base+MV。
- 单视角 base 参考 r3≈0.072；**MV-LoRA(0.031) 比单视角也好 2.3×**，扁物难例(0.028)上优势最大。
- 训练曲线(gen-eval, 6物体): step0 0.250 → 250 0.147 → 500 0.0395 → 750 0.0393(平台)，故 step-750 早停。
- 文件: `mv_final_eval_v2.json`(20物体逐个) / `mvgen_eval_train_v2.txt`(训练曲线)。云端 LoRA: `output_folder/abo_mv_v1/ckpt/ckpt-step=00000750.ckpt`。
- (v1 旧结果 ckpt-250 整体0.068/扁物0.046,回调bug早停;v2修bug重跑显著更好,见下文备注)

## 文件
- `mv_final_eval.json`：20 物体逐个 base+MV vs MV-LoRA 的 r3 误差。
- `mvgen_eval_train.txt`：训练中 gen-eval（step0 0.252 → step250 0.066，6 物体）。
- 云端：LoRA 权重 `output_folder/abo_mv_v1/ckpt/ckpt-step=00000250.ckpt`（仅 LoRA ~60MB）；脚本 `mv_render_data.py / dit_asl_mv.py / mv_gen_eval_callback.py / configs/abo_dit_mv_train.yaml / mv_final_eval.py`。

## 诚实声明 / 局限
- **推理时需要物体的多张视图**（输入从单图→多图）——这是解掉薄轴不可观测模糊的代价，是该贡献的适用前提。
- 评估用**干净 GT 渲染的 4 视角**做条件（受控隔离）；真实多张照片的域差未单独评估。
- 早停在 step-250（回调每 microbatch 重复触发的 bug 导致后续步耗时；step-250 已达标）。修该 bug 后可跑更多步看是否更低。
- 20 物体规模偏小；可扩更多 + 多 seed 降方差。
