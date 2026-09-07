# 代码索引（从云端 AutoDL 同步，作者写的实验脚本）

> 这些脚本跑在云端 `/root/autodl-tmp/cv/Hunyuan3D-2.1-code/`（GPU2）。需配合该仓库 + 数据运行。

## relative_scale_diag/ — 相对尺度诊断（纯评估）
- `eval_early_ckpts.py`：扫早 LoRA ckpt 看生成成功率+比例误差（证实整夜训练从头就崩）。
- `diag_fm_loss.py`：base 模型 matched vs shuffled 配对的 FM loss（证 FM 对条件不敏感）。
- `diag_tbin.py`：FM loss 按时间 t 分桶（高 t 也无条件信号）。
- `char_relative.py`：60 val 失败指纹（r3 分轴/有符号偏差/扁厚分组/三域）。
- `char_viewrender.py`：多视角可观测性（同物体 r3 随视角 0.006↔1.0）。
- `mv_baseline.py`：base+多视角 zero-shot 基线（崩/更差）。

## relative_scale_mv/ — 多视角 LoRA 微调（主线成果）
- `mv_render_data.py`：给 GT mesh 渲 4 视角（train+val）→ render_mv/。
- `dit_asl_mv.py`：多视角 dataset（load 全 4 视角 stack）。放 hy3dshape/hy3dshape/data/。
- `mv_gen_eval_callback.py`：训练中 MV 生成测 r3+成功率选 ckpt（含 grad-accum 去重修复）。放 utils/。
- `abo_dit_mv_train.yaml`：训练配置（DinoImageEncoderMV+LoRA, lr1e-5）。
- `run_mv_train.sh`：启动脚本（固化 HY3DGEN_MODELS 等 env）。
- `mv_final_eval.py`：ckpt held-out 评估 base+MV vs MV-LoRA。

## absolute_scale/
- `abs_eval.py`：独立量化 类别均值基线 vs 模型B(冻结DINOv2+头)。
- `viz_abs.py`：米制坐标轴可视化（预测 vs GT 尺寸）。

## texture/
- `tex_eval_std.py`：标准指标(LPIPS/PSNR/SSIM/CLIP-I+CMMD) painted-GT形状 vs GT纹理。
- `tex_summary_fig.py`：正/背面柱状图。
- `paint_gt.py` / `paint_gt_expand.py`：用 Paint 给 GT 形状上色（生成评估数据）。

## _misc/
- `distill_sit.py`：相对尺度的"自蒸馏"早期尝试（后被多视角方向取代）。
- `gen_eval_callback.py` / `abo_dit_lora_v2.yaml`：单视角 LoRA v2 的回调/配置（诊断阶段）。
