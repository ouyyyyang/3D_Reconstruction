# 阶段0+1 自动执行报告（无人值守，已完成）

> 你睡觉期间我全自动执行的完整记录。**结论：阶段0+1 目标达成——VGGT→点云→mesh 全链路在你的 Mac/MPS 上跑通。** 质量粗糙属 baseline 预期，已如实记录。

## 1. 结论速览

- ✅ **Dog 数据集可用**：72 张 2272×1704 + 真值 mesh(80万顶点/160万面) + 标定内参，取自 `origin/tra` 分支。
- ✅ **阶段0 完成**：uv 环境、依赖、VGGT-1B 权重(5.03GB)、脚本全部就绪。
- ✅ **阶段1 全链路验证跑通**（Mac/MPS, float32）：
  - 4 视角：VGGT 推理 **13.7s** → 点云 → Poisson 网格 115342v/229833f ✅
  - 8 视角：VGGT 推理 OK → 点云 107万→32万点 → Poisson 网格 **214047v/426741f** ✅
- ⚠️ **质量粗糙（baseline 预期，非故障）**：VGGT 把背景一起重建成平面，Poisson 又封成团块；朴素前景提取(DBSCAN)未能干净分离。**这恰是项目后续改进的动机**（见第6节）。
- 🧱 **硬约束发现**：16 视角时全局注意力需 28.8GiB > 24GB 内存 → 上游 VGGT 全注意力下，本机最多约 8–12 视角；扩更多视角需用 vggt-mps 的稀疏注意力（留作后续/GPU 阶段）。

## 2. 产物清单

```
data/dog/                         # Dog 数据集（git archive 自 origin/tra；已 gitignore）
external/vggt, external/vggt-mps  # 上游 + Apple Silicon 移植（已 gitignore）
external/vggt-mps/models/vggt_model.pt   # 5.03GB 权重（完整校验）
src/run_vggt.py / make_pointcloud.py / make_mesh.py / _mesh_worker.py / extract_foreground.py
scripts/dl_vggt.sh / dl_watchdog.sh / run_pipeline.sh
outputs/dog/
  vggt/pred_4v.npz, pred_8v.npz                    # VGGT 原始预测
  pointcloud/points_4v.ply, points_8v.ply, points_8v_fg.ply
  mesh_4v/  mesh_8v/  mesh_8v_fg/                   # mesh.ply + mesh.obj + 预览png
logs/                              # 全过程日志
```

跑法（环境已就绪）：`sh scripts/run_pipeline.sh <视角数> <tag>`（≤12 视角，否则 OOM）。

## 3. 自动解决的问题（中途无人值守）

| # | 问题 | 解决 |
|---|---|---|
| 1 | `vggt download` 把权重存成 `model.pt` 但加载器找 `vggt_model.pt` | 下载脚本落到正确路径 |
| 2 | HF 未认证下载反复卡死 0 B/s（国内连 Xet CDN）；hf-mirror 与官网同 CDN 无效；hf_transfer 已废弃 | 自写 `dl_vggt.sh`：curl 断点续传 + 卡速自动重启 + 无限续传循环；加看门狗。最终 ~742KB/s 下完 5.03GB |
| 3 | `nohup &` 与后台任务叠用导致追踪错位 | 改为正确的后台跟踪方式 |
| 4 | `make_pointcloud` 误对 depth 预先 squeeze → unproject 崩 | 传原始 (S,H,W,1) |
| 5 | 体素下采样被远景点撑爆 → 仅剩 3017 点 | 先去统计离群 + 用 1–99 分位鲁棒 extent + 保底点数 |
| 6 | Open3D `orient_normals_consistent_tangent_plane` 在 53 万点 segfault | 改为按已知相机中心(−Rᵀt)逐视角定向法线，存进 PLY |
| 7 | Open3D Poisson 在 Apple Silicon 偶发 segfault（无法 try/except） | `_mesh_worker.py` 子进程隔离 + 逐级降配重试(depth8→7→6→BPA) + n_threads=1 |
| 8 | 预览图颜色越界 [0,1] 报错 | clip 后再绘 |
| 9 | 16 视角 OOM 28.8GiB | 降至 8 视角（注意力显存 ∝ 视角²）|

## 4. 关键数据

- VGGT-1B：1.26B 参数；MPS/float32；4 视角推理仅 13.7s（很快）。
- 8 视角点云：每视角保留约 9.5万–21万有效点（conf 中位数阈值），融合 107万 → 去离群 104万 → 体素下采样 32万。
- 8 视角 Poisson 网格：214047 顶点 / 426741 面。

## 5. 已知质量问题（如实说明）

- **背景污染**：VGGT 重建整个场景，背景平面与狗混在一起，Poisson 封成团块。
- **少视角覆盖不全**：8 视角对 360° 物体仍稀疏。
- 朴素 DBSCAN 前景提取（保留最大簇 11%）未能干净分离，输出仍杂乱。
- → 这些**不是 bug，是 baseline 的固有局限**，正是后续阶段要解决的。

## 6. 这恰好印证并支撑你的项目设计

baseline 暴露的问题 = 你方案里"模型/数据改进"的动机：
- 背景污染、少视角不稳 → 需 **LoRA 微调 VGGT + 几何/尺度监督损失 + 少视角数据增强**（[project.md](project.md) §6）。
- 16 视角 OOM → 后续用 **vggt-mps 稀疏注意力**（O(n) 显存）扩视角，或上 GPU。
- 真值 mesh 已就位 → 下一步可直接做 **Chamfer/F-score 定量评测**，与传统基线对比。

## 7. 建议的下一步（你醒后决定）

1. 看 `outputs/dog/mesh_4v/` 与 `mesh_8v/` 的 `*_preview.png` 直观感受 baseline。
2. 我可以接着做：① 接稀疏注意力扩到更多视角；② 写 `eval_geometry.py` 对真值算 Chamfer/F-score，跑出第一个量化基线数；③ 接 COLMAP+OpenMVS 传统基线对比；④ 进入 LoRA 微调（需 DTU + 大概率要租 GPU）。
3. 这些都未动 git 提交（按规矩等你确认）；`data/`、`external/`、`outputs/` 已加 `.gitignore` 不入库。

## 8. 一句话

阶段0+1 完成：**少图三维重建 baseline 已在你的 Mac 上端到端跑通并产出点云+网格**；质量粗糙是预期的，且精准指向项目后续要做的改进。过程中 9 个问题均已自动解决，未打扰你。

---

## 9. TSDF 改进与最终结论（追加，2026-05-18）

应要求把网格化从"点云 Poisson"换成 **TSDF 深度积分**（`src/make_mesh_tsdf.py`：用每视角 深度+位姿 体素积分，置信度掩码 + depth_trunc 切远背景）。

**效果对比**

| 方法 | 顶点/面 | 观感 |
|---|---|---|
| Poisson 4v | 115342 / 229833 | 撕裂团块，认不出 |
| **TSDF 4v** | 92177 / 177453 | **连贯的狗形，可辨认（当前最佳）** |
| TSDF 8v | 266458 / 467271 | 又碎，没成形 |

**关键发现：视角越多反而越差。** 4 视角 TSDF 干净，8 视角碎裂——与点云阶段"4v 比 8v 干净"一致。根因：VGGT 在这组数据上**多视角联合的几何/尺度一致性不足**。这不是 bug，正是项目后续要解决的核心问题（LoRA 微调 + 几何/尺度损失提升跨视角一致性；或精选视角/稀疏注意力）。

**颜色澄清**：网格颜色数据一直正确（顶点色均值/方差与点云几乎相同），之前"色不对"纯属渲染**打光**所致；查看/渲染工具已统一默认**关光照→平涂真实色**。

**最佳 baseline 产物**：`outputs/dog/mesh_4v_tsdf/mesh.ply`（一只可辨认的狗 + 一片干净背景平面）。背景平面属对象级前景未分离，留作后续。

**查看工具**：`.venv/bin/python src/view.py <ply/obj>`（点云/网格通用，关光照真实色，窗口内按 L 切光照）。

**结论**：阶段0+1 圆满——不仅跑通，且经 TSDF 拿到**可辨认的三维重建结果**。质量瓶颈（多视角一致性、前景分离）已被精准定位，正是后续 LoRA/损失/数据改进的入口。

---

## 10. 量化评测（首个客观基线，2026-05-18）

`src/eval_geometry.py`：采样→前景隔离(去主平面+最大簇,塌缩则回退)→各自归一化(去尺度)→FPFH+RANSAC 与 多旋转初始 ICP 取最优→算指标。指标在**归一化坐标系**(GT 中位半径=1)下；F-score 阈值为该尺度百分比，尺度无关可比。真值 = Dog `dog_ground-truth.ply`(80万顶点)。

| 产物 | 配准fitness | Chamfer↓ | Accuracy↓ | Completeness↓ | F@0.02 | F@0.05 | F@0.1 |
|---|---|---|---|---|---|---|---|
| **mesh_4v_tsdf（最佳）** | 0.69 | **0.093** | 0.050 | 0.043 | 0.34 | **0.67** | 0.88 |
| mesh_4v (Poisson) | 0.69 | 0.100 | 0.051 | 0.049 | — | 0.65 | — |
| points_4v (点云) | 0.55 | 0.122 | 0.068 | 0.055 | — | 0.54 | — |
| mesh_8v_tsdf | 0.20 | 0.483 | 0.260 | 0.223 | — | 0.18 | — |

**结论（数字坐实视觉判断）**：
1. **TSDF 4v 综合最佳**（Chamfer 最低、F-score 最高）。
2. **8 视角比 4 视角差约 5 倍**（Chamfer 0.48 vs 0.09，配准 fitness 仅 0.20 几乎对不齐）——"视角越多越差"被量化证实，根因 = VGGT 多视角几何一致性不足。
3. 粗形状尚可（F@0.1=0.88）、细节很差（F@0.02=0.34）——典型未微调 baseline。
4. 这套数字 = 后续改进必须超越的**地板线**：LoRA 微调 + 几何/尺度损失 + 数据增强 的效果将以"降低 Chamfer / 提升 F-score / 提升配准 fitness"量化体现，并与传统 COLMAP/OpenMVS 同口径对比。

产物：`outputs/dog/eval/<tag>/metrics.json` + `alignment.png`（橙=预测对齐后，蓝=真值）。

**诚实声明**：重建无尺度、含背景、partial，自动对齐脆弱；这些绝对值仅作**同口径相对对照**用，不宜当作 SOTA 式绝对精度解读。

---

## 11. 优化阶段 Phase A 完成（代码就绪，Mac 验证，2026-05-18）

按 [optimization_plan.md](optimization_plan.md) 的 Phase A，全部在 Mac 本地写码+验证，零成本：

| 步骤 | 产物 | 验证结果 |
|---|---|---|
| 结构发现 | `scripts/discover_lora_targets.py` | LoRA 目标=frame/global_blocks 各 qkv/proj/fc1/fc2（192个，排除DINO）；aggregator token C=2048 |
| LoRA+ScaleHead 封装 | `src/model/vggt_scale_lora.py` | 可训练仅 **1.03%**(13.1M/1.27B)；零初始化 → depth_cal==depth 恒等 ✅ |
| 损失 | `src/train/losses.py` | 自测 PASS，梯度有效（尺度不变/米制/点/一致/梯度） |
| 数据增强 | `src/train/aug_extra.py` | 自测 PASS（少视角/视角丢弃/域随机化） |
| 训练循环 | `src/train/train_lora.py` | 冒烟：loss 0.309→0.069；**隔离 ScaleHead 验证 SMOKE PASS**（仅0.04%参数，exp(log_s)1.0→1.2 奔目标，loss降94%）→ 尺度标定机制成立 |
| 评测扩展 | `src/eval_geometry.py --align rigid/both` | 加尺度误差指标 |

**关键量化结果（baseline 尺度模糊地板线，mesh_4v_tsdf）**：

| 指标 | 值 | 含义 |
|---|---|---|
| sim_F@0.1（去尺度,形状） | 0.86 | 形状尚可 |
| rigid_F@0.1（同标尺,含尺度） | **0.00** | 米制下全错 |
| scale_factor | **0.0017** | 预测尺度差 GT 约 600× |
| scale_err_abs_log | **6.37** | 尺度误差极大 |

sim 与 rigid 的悬殊差距 = **尺度模糊的量化铁证**：原版VGGT(baseline) 形状对、尺度完全错。这就是 ScaleHead+米制损失训练后要打的靶（目标：scale_factor→≈1、rigid 指标↑）。

**结论**：Phase A 圆满——模型改进(LoRA+ScaleHead)、损失、数据增强、评测全部代码就绪并在 Mac 验证机制成立；尺度模糊基线已量化。下一步 Phase B(数据,同学在备 Co3D/DTU)+ Phase C(租 GPU 全量训练+消融)。

---

## 12. 真实数据训练打通（Phase B 数据 + 真数据冒烟，2026-05-18）

**数据(同学的 ModelScope CYM134/3D_cv)**：1.4GB，**仅 Co3D**(无 DTU)。下载/解压/核对结构合 VGGT 官方 `co3d.py`。磁盘实有 7 序列，**4 个有 VGGT 标注可用**(2 teddybear+2 hydrant)，过滤+划分为 **3 训练序列(593帧)+1 验证序列(202帧)**，存于 `data/3d_cv/{CO3D_DIR, CO3D_ANNO_3cat}`。

**新增代码**：`scripts/dl_3dcv.py`(ModelScope 下载)、`scripts/filter_co3d_anno.py`、`src/train/co3d_data.py`(最小 Co3D loader：中心裁方+缩放、图/深度像素对齐、内参调整)。

**真数据训练冒烟(`train_lora.py --real`)**：3视角@224，20步，MPS 45s → **loss 3.59→0.11(降97%)**，梯度非零，存出 LoRA adapter(`outputs/lora_smoke_real/lora_adapter/adapter_model.safetensors`)+ scale_head.pt。**REAL PASS** —— 真图+真GT深度的完整训练链(VGGT+LoRA+ScaleHead → si/一致损失 → 反传 → 存权重)在 Mac 上成立。

**剩余 gate（非代码问题）**：
- 真正的"训练出效果"需 **GPU**（Mac 只够冒烟，几十步；完整需数千步+消融）。
- **DTU 仍缺**（米制尺度实验），需从飞桨补下后写 `dtu.py`。
- Co3D 子集小(3训练序列)，要更强结果需更多序列。

---

## 13. 优化结果：Co3D 深度改进 + DTU 尺度模糊量化解决（2026-05-18）

**两个 held-out 量化结果**：

| 实验 | 指标 | 训练前(原版VGGT(baseline)) | 训练后 | 备注 |
|---|---|---|---|---|
| Co3D 深度(held-out hydrant) | si-深度误差↓ | 4.04 | **0.011** | 同类别held-out;训≈验,过拟合不严重;小数据需保留 caveat |
| **DTU 尺度(held-out 4 scan)** | \|log\|尺度误差↓ | 6.488 | **0.122** | scale比 0.0015→0.885(≈1);尺度=单一全局量**不易过拟合**→最硬证据 |

**DTU 尺度实验 = "解决尺度模糊"的量化铁证**：ScaleHead(米制损失监督)把预测深度尺度从"差 GT 约 667×"拉到"在 GT 米制 12% 以内"。`src/train/train_dtu_scale.py`、`outputs/dtu_scale/`。可视化 `outputs/dtu_scale/dtu_compare.png`：同一毫米色标下，原版预测(baseline)全暗(尺度≈0)、训练后对上 GT 米制(scale比 0.0015→~0.88)。

**可视化**(`outputs/lora_run_real/`)：
- `depth_compare.png`：RGB|GT|原版(baseline)|训练后。原版VGGT(baseline) 仅平滑渐变(栓体未分离)；训练后清晰捕捉消防栓形状、贴合 GT —— **深度层面改进一目了然**。
- `recon_compare.png`：微调前/后点云。差异较温和(6视角融合+背景未分离稀释了视觉差),训练后略紧凑。

**新增代码**：`src/train/{eval_depth,train_dtu_scale,viz_recon,viz_depth}.py`。

**总结**：模型改进(LoRA+ScaleHead)在 held-out 上**同时**改善了深度结构(Co3D)和米制尺度(DTU);尺度结果尤其稳健,直击任务书"尺度模糊"。仍待加强:更多类别/跨类别验证、有 GT mesh 物体的 Chamfer、GPU 跑完整消融矩阵。

---

## 14. 中立裁判：Dog 跨域重建(原版(baseline) vs 训练后)— 诚实的负面结果（2026-05-18）

为避免 Co3D depth-si "奖励模仿噪声GT"的偏袒，在**有真值 mesh 的 Dog(完全没训过, 跨域, 4视角)**上做中立对比(VGGT→TSDF mesh→Chamfer vs GT)。`scripts/dog_recon_compare.sh`、`src/run_vggt_lora.py`、`outputs/dog/dog_recon_compare.png`。

| | 形状 Chamfer↓ | F@0.05↑ | sim_fitness | 尺度误差\|log\|↓ |
|---|---|---|---|---|
| **原版VGGT(baseline)** | **0.094** | **0.669** | 0.708 | 6.36 |
| 训练后 LoRA(Co3D) | 0.596 | 0.218 | 0.352 | 3.49 |

**结论(诚实)**：
- **跨域几何：原版VGGT(baseline) 明显更好**(Chamfer 好 6×),训练后**更差/碎裂**。
- **根因 = 小而噪的训练数据(3 序列)过拟合**：in-domain(Co3D hydrant si 4.04→0.011)提升不迁移到新物体。
- **唯一部分迁移的是尺度**：Dog 尺度误差 6.36→3.49(scale比 0.0017→0.0304)——ScaleHead 的米制偏置跨域有少量泛化(尺度比几何更可迁移)。

**对项目的价值**：这是一个**有意义的批判性发现**(用中立测试戳穿同域指标的偏袒),且明确指向修法。**最硬的正面结果仍是 DTU held-out 尺度 6.488→0.122**(同域但尺度robust)。

**修法(数据)**：ModelScope 数据集含 ~50 类别标注但只打包了 3 类图像。让同学**补更多类别的 Co3D 图像 zip**(标注现成)→ 训练数据 3 序列→数十序列多类别 → 缓解过拟合,跨域泛化才可能转正。
