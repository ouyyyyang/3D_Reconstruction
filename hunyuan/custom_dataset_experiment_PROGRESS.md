# 自制数据集 域适应实验 — 进度记录（Claude 夜间自主执行）

> 实例: 5090 westd:26544。目标: 验证相对尺度 MV-LoRA 在 ABO 外自制数据(100物体)的**零样本泛化** + **域适应微调**效果。
> 关机窗口: 用户设 6 小时后(2026-06-03 凌晨开始)。所有产物 resume+incremental+定期拉本地, 关机不丢、可续。

## 实验设计
- 数据: ModelScope `authcu/cv_custom_data`, 100 个 GLB + 4视角白底渲染图。下载/解压到 `/root/autodl-tmp/custom_unzip`。
- 三/四方对比 (r3 = OBB 最薄边/最长边 误差):
  1. **单视角 base** (原生 Hunyuan, 1张图)
  2. **base+MV** (基座喂4视角, OOD)
  3. **ABO-LoRA** (你已训的 ckpt-750, 零样本迁到自制数据)
  4. **自制-LoRA** (从 ckpt-750 续训 80 自制物体, 域适应) ← 本次新增
- MV 条件统一: 从 glb 渲训练视角 [15/0,15/90,20/200,75/30] (in-distribution, 与 ABO 评估一致)。
- 微调: 热启动 ckpt-750 权重 + 新优化器, lr1e-5, rank16, ~400步, 80训/20留出(seed42)。

## 阶段进度
- [x] P1 单视角 baseline: 100/100 ✓ `custom_baseline.json`
- [x] P1b base+MV vs ABO-LoRA(零样本): 100/100 ✓ `custom_mv_eval.json`
- [x] P2 预处理 → custom_dit_data (render_mv + surface npz, 80训/20val seed42) 100/100 ✓
- [x] P3 域适应微调完成: warm-start ckpt-750(336 tensors✓), 400步训完, ckpt 100/200/300/400 全存 ✓ (无NaN/OOM, train loss 1.0-1.9 噪声波动)
- [x] P4 选优完成 (留出20物体 r3_err_med): ABO-750零样本=**0.0273**(最佳), custom-100=0.0410, 200=0.0346, 300=0.0428, 400=0.0298。**域适应微调未超零样本**
- [部分] P4b custom-step400 全100评估: 跑到~32被6h自动关机中断(实例持久盘有resume), 下次开机续
- [x] P5 可视化(散点)+综合: **本地完成** custom_scatter_zeroshot.png + 对比表 + 胜率 (零样本主线完整)
- [x] **实验报告** hunyuan/custom_dataset_experiment_REPORT.md ✓

## ★实验完成状态 (2026-06-03 实例6h窗口到期自动关机)
核心结论**已完整且存本地**:
- 零样本泛化(full-100): 单视角0.0825 / base+MV 0.1353 / **ABO-LoRA 0.0469**(扁0.0245). ABO-LoRA胜base+MV 71/100. 强泛化✓
- 域适应(val-20): ABO-750零样本0.0273 vs 最优微调step400 0.0298 → **微调未超零样本**, 方法泛化已足够强✓
下次开机非必需补充: custom-LoRA全100(散点第4series) + 定性panel。脚本均在实例持久盘, resume就绪。

### ★域适应微调结果 (留出20, r3_err_med)
| ckpt | r3_err_med |
|---|---|
| ABO-750 零样本 | **0.0273** |
| custom-step400 (最优微调) | 0.0298 |

**结论(域适应)**: 80物体小数据从ckpt-750续训, 最优 step400(0.0298) ≈ 零样本(0.0273), 未带来增益(略差/打平)。→ **多视角相对尺度修正泛化已足够强, 无需按域重训**; 小数据FT易过拟合/漂移。这是方法鲁棒性的正面证据(null result 也有价值)。

> 注: 用 main_ws.py(main.py+warmstart注入) + configs/custom_dit_mv_ft.yaml。训练日志 custom_ft_train.log。
> 微调小数据(80物)易过拟合/漂移, 故 P4 扫多个 ckpt 在留出集选最优(不直接取last)。

## 结果(滚动更新)
### 零样本泛化 (100物体, r3_err_med, MV条件=训练视角渲染)
| 方法 | 全部 | 扁物(26) | 厚物(74) |
|---|---|---|---|
| 单视角 base | 0.0825 | 0.0512 | 0.0973 |
| base+MV (before) | 0.1353 | 0.0948 | 0.1408 |
| **ABO-LoRA 零样本** | **0.0469** | **0.0245** | **0.0588** |

**结论(零样本)**: ABO训练的MV-LoRA零样本迁到自制数据, 整体比base+MV好2.9×、比单视角base好1.76×, 扁物体3.9×。薄轴修正泛化到ABO外多样物体。base+MV(0.135)比单视角(0.083)差→基座不会用多视角, LoRA教会且泛化。
- (域适应微调结果待填)

## 本地产物
- `hunyuan/custom_results/` : 各 json + png (实验结束拉取)
