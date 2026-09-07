# 分步实现计划（Mac 可跑，uv 环境）

> 总体设计见 [project.md](project.md)。本文件是可照做的分阶段清单。
> 原则：① 所有命令在 macOS / Apple Silicon 可执行；② 环境用 `uv`；③ 代码用 `git` 管理与分发（勿 tar/scp）；④ 精确 CLI 参数以各仓库 README 为准，本文给出结构与意图。

## 阶段 0：环境与项目骨架

```bash
# 项目根目录（已是 git 仓库，当前分支 deep）
cd /Users/oyzh/huashi/CV/3D_Reconstruction

# 用 uv 建 Python 环境（VGGT 需 Python>=3.10，系统自带 3.9 不够）
uv python install 3.11
uv venv --python 3.11 .venv
source .venv/bin/activate

# 基础依赖
uv pip install torch torchvision numpy open3d trimesh pillow opencv-python tqdm pyyaml
```

建议目录：

```
3D_Reconstruction/
  doc/                  # 已有：project.md / implementation_plan.md / TRELLIS_baseline.md / 开题报告
  external/
    vggt/               # git clone facebookresearch/vggt
    vggt-mps/           # git clone jmanhype/vggt-mps（Apple Silicon 移植）
  data/
    custom/<scene>/images/   # 自制数据（含尺寸参照物）
    dtu/                     # DTU 子集
  src/
    run_vggt.py         # VGGT 推理 → 保存位姿/深度/点图
    make_pointcloud.py  # 点图过滤融合 → .ply
    make_mesh.py        # Open3D Poisson/TSDF → mesh
    lora_finetune.py    # LoRA + 尺度/几何损失 训练
    eval_geometry.py    # Chamfer/F-score/尺度误差
    dataset.py          # 少视角采样 + 数据增强
  outputs/<scene>/{vggt,pointcloud,mesh,eval}/
  configs/*.yaml
```

## 阶段 1：Mac 跑通 VGGT 推理 → 点云 → mesh（最小闭环，最高优先级）

```bash
cd external
git clone https://github.com/jmanhype/vggt-mps.git
git clone https://github.com/facebookresearch/vggt.git
```

1. 按 `vggt-mps` README 安装（从源码装，非 PyPI；首次会下载 ~5GB VGGT-1B 权重；fp32 + MPS）。
2. `src/run_vggt.py`：读 `data/custom/<scene>/images/*`，调 VGGT，保存 `extrinsics/intrinsics/depth/world_points/conf` 到 `outputs/<scene>/vggt/`。
3. `src/make_pointcloud.py`：按 `conf` 阈值 + 深度有效性过滤 NaN/远点，融合多视角 `world_points` → `outputs/<scene>/pointcloud/points.ply`（**任务书"三维点云"**）。
4. `src/make_mesh.py`：Open3D 读点云 → 估法线 → `create_from_point_cloud_poisson`（或对深度做 TSDF：`ScalableTSDFVolume`）→ `outputs/<scene>/mesh/mesh.ply`（**任务书"重建模型"**），可选 `remove_low_density` / 平滑。
5. 验收：用 1 个自制小物体（20~40 张）跑完不报错，点云像目标、mesh 无严重爆裂。

> 里程碑 M1 完成 = 任务书"图像→点云+模型"在 Mac 上已闭环（冻结 VGGT 基线）。

## 阶段 2：传统基线 COLMAP + OpenMVS（对比组①）

```bash
brew install colmap          # macOS 可用
# OpenMVS：按官方说明 brew 或源码编译（CPU）
```

- COLMAP：`feature_extractor → exhaustive_matcher → mapper`（自制场景）得位姿+稀疏点云。
- OpenMVS：`InterfaceCOLMAP → DensifyPointCloud → ReconstructMesh → TextureMesh` 得稠密点云+（纹理）网格。
- 同一组数据同时跑，保存到 `outputs/<scene>/baseline_colmap/`，**特意包含弱纹理场景**（白墙/光滑桌面）记录其失败/退化。

## 阶段 3：DTU 接入 + 几何评测脚本

1. 下载 DTU 子集到 `data/dtu/`（[链接](https://aistudio.baidu.com/datasetdetail/129222)），整理出图像 + 米制相机参数 + 几何真值。
2. `src/eval_geometry.py`：实现 **Chamfer Distance、F-score、Accuracy/Completeness、深度 MAE、尺度误差**（点云对齐到真值后计算；尺度误差 = 估计尺度/真值尺度偏差）。
3. 用阶段 1 的冻结 VGGT 在 DTU 上跑一遍，得到**基线数值**（对比组②）。

## 阶段 4：模型改进 —— LoRA + 尺度/几何损失 + 数据增强（作业核心）

> 在 Mac 上**先小规模验证流程正确**（少视角、低分辨率、batch=1、梯度检查点、仅训 LoRA）；流程对后，完整 DTU 训练 + 消融**建议短时租云 GPU**（单卡 4090/A100，git 同步代码）。

1. **LoRA（结构改进）** `src/lora_finetune.py`：
   - `uv pip install peft`
   - 以 VGGT 官方 `training/` 微调示例为骨架；冻结主干 + DINO patch embed；对 Aggregator 交替注意力块的 `q/k/v/o` 投影与 MLP 注入 LoRA（rank 8~32，alpha 16~32）。
   - 仅 LoRA 参数 + 可选 DPT 头 requires_grad=True。
2. **尺度/几何损失（损失设计，解尺度模糊）**：在官方损失外加
   - `L_scale`：scale-invariant 深度损失 + 显式米制对齐项（DTU 真值）；
   - `L_geo`：深度 L1 / 法线一致性 / 点图 Chamfer；
   - `L_mv`：跨视角点图一致性正则。
   - 总损失 = 官方项 + λ1·L_scale + λ2·L_geo + λ3·L_mv（λ 写进 config）。
3. **数据增强（数据创新）** `src/dataset.py`：
   - 从完整序列采 3/6/9/12 视角（少视角实验）+ view dropout；
   - FoV/裁剪抖动、光度增强（亮度/对比/噪声，模拟手机域）。
4. 产出"改进版 VGGT"权重（LoRA adapter），重跑阶段 1 流水线得改进后点云/mesh（对比组③）。

## 阶段 5：实验、消融、对比与报告

- **三方对比**：COLMAP+OpenMVS vs 冻结 VGGT vs 改进版 VGGT —— 在 DTU（定量）+ 自制（定性）。
- **专项**：
  - 纹理缺失：弱纹理场景成功率/几何误差（突出 DL 优势）；
  - 尺度模糊：尺度误差对比（传统靠参照物 vs 改进版尺度损失）。
- **消融**：±LoRA、±尺度损失、±数据增强、视角数 3/6/9/12，逐项记录指标。
- 汇总指标表 + 可视化（点云/mesh/对比图），写入报告。

## 算力决策点

- **现在起到阶段 3 + 阶段 4 的小规模验证**：全部在 Mac 本地用 `uv` 环境完成，零成本。
- **阶段 4 完整训练 + 阶段 5 消融**：若 Mac 过慢，租云单卡 GPU（Linux+CUDA）数小时；仓库 `git push`/`pull` 同步，云端同样 `uv` 建环境。届时再出具体云环境脚本。

## 验收对照（任务书 + 作业）

- [ ] 图像/视频输入 → 点云(.ply) → mesh：Mac 跑通（M1）
- [ ] 传统基线 COLMAP+OpenMVS 对比组
- [ ] 尺度模糊：尺度损失 + 参照物对齐 + 尺度误差量化
- [ ] 纹理缺失：弱纹理专项对照
- [ ] 大模型 + LoRA 微调 + 结构/损失/数据三类改进 + 消融证据
- [ ] 三方对比与报告
