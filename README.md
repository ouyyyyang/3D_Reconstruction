<div align="center">

# 基于视觉的三维重建

**Vision-based 3D Reconstruction**

传统几何 · VGGT 纹理鲁棒性 · Hunyuan3D 尺度校准

[实验结果](#实验结果) · [复现说明](doc/REPRODUCIBILITY.md) · [Hunyuan3D 报告](hunyuan/REPORT.md) · [传统方法](https://github.com/ouyyyyang/3D_Reconstruction/tree/tra)

</div>

围绕图像到三维结构的恢复，整理传统 SfM、VGGT 和 Hunyuan3D-2.1 三条实验路线。项目关注弱纹理条件下的重建稳定性、物体尺度估计，以及多视角信息对形状恢复的作用。

仓库保存实验代码、配置、报告和小体积结果。数据集、基础模型、LoRA 权重与完整网格产物需要另行准备。

## 从哪里开始

| 路线 | 内容 | 入口 |
| --- | --- | --- |
| 传统几何 | 特征提取与匹配、位姿估计、三角化、SfM、Bundle Adjustment | [`tra` 分支](https://github.com/ouyyyyang/3D_Reconstruction/tree/tra) |
| VGGT | 多视图推理、点云与网格生成、纹理退化实验、深度与位姿蒸馏 LoRA | [`src/`](src/) · [复现说明](doc/REPRODUCIBILITY.md) |
| Hunyuan3D-2.1 | 绝对尺度回归、多视角 Shape-DiT LoRA、纹理评估与跨域实验 | [`hunyuan/code/`](hunyuan/code/) · [总报告](hunyuan/REPORT.md) |

`main` 汇集 VGGT 代码与 Hunyuan3D 实验存档；`tra` 保留传统方法，`hunyuan` 保留原有阶段性存档。

## 实验结果

### VGGT：纹理退化下的深度与位姿稳定性

M3 在冻结 VGGT 的基础上训练 LoRA，同时约束深度与位姿对纹理退化的响应。下表来自已保存的[基座指标](results/vggt/depth_baseline.json)与 [M3 指标](results/vggt/depth_m3.json)，对应最高退化级别 L4。

| 指标 ↓ | 数据 | VGGT 基座 | M3 |
| --- | --- | ---: | ---: |
| 深度偏离 `dev_clean` | Co3D 测试子集 | 0.01055 | 0.00357 |
| 深度偏离 `dev_clean` | DTU 留出子集 | 0.02406 | 0.00840 |
| 位姿平移漂移 | DTU 留出子集 | 0.36541 | 0.11140 |

`dev_clean` 比较退化输入的预测与基座在干净输入上的预测，衡量稳定性，并非绝对深度精度。每组配置为 8 个 batch、3 个视角；本次仓库整理沿用已有实验记录，没有重新训练模型。

[完整结果表](results/vggt/RESULTS.md) · [原始实验报告](doc/results_report_v2.md)

### Hunyuan3D：尺度校准与多视角形状适配

- **绝对尺度**：冻结图像编码器并训练尺度回归头，在存档的 ABO 验证集上对比类别均值先验。
- **相对尺度**：使用多视角条件与 Shape-DiT LoRA，评估最薄边/最长边比例的恢复。
- **纹理**：保留正背面纹理评估和 Paint-LoRA 的负结果；现有 10 物体评估未显示可测增益。

<details>
<summary>查看已有多视角重建对比图</summary>

![自制数据上的 GT、原生单视角、朴素多视角与 MV-LoRA 对比](hunyuan/custom_results/custom_figure/composite_panel.png)

朴素多视角属于输入分布变化下的消融对照；原生单视角才是部署基线。图中保留失败与不完整的重建结果。

</details>

[Hunyuan3D 总报告](hunyuan/REPORT.md) · [跨域实验](hunyuan/custom_dataset_experiment_REPORT.md) · [结果索引](hunyuan/README.md)

## 快速开始：VGGT

以下示例适用于 Linux/macOS，使用 Python 3.11。代码包含 CUDA、Apple Silicon MPS 和 CPU 设备选择；完整实验对内存、显存和数据有额外要求，见[复现说明](doc/REPRODUCIBILITY.md)。

### 1. 获取代码与依赖

```bash
git clone https://github.com/ouyyyyang/3D_Reconstruction.git
cd 3D_Reconstruction
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-vggt.txt
git clone https://github.com/facebookresearch/vggt.git external/vggt
git -C external/vggt checkout 9e4fa662a8893ed348d048e8b57816c12593448b
```

依赖清单未锁定全部传递依赖；[环境版本记录](doc/vggt-environment.json)和固定的 VGGT commit 用于定位本地实验环境。

### 2. 准备基础权重与输入图像

```bash
python scripts/dl_vggt.py
```

脚本从 `facebook/VGGT-1B` 获取 `model.pt`，保存为 `external/vggt-mps/models/vggt_model.pt`。该目录名是现有加载器的约定，无需额外安装 `vggt-mps` 仓库。下载需要网络连接和数 GB 磁盘空间。

将同一物体的多视角 JPG/PNG 图片放入 `data/my_object/images/`，尽量保留视角之间的重叠区域。

### 3. 生成预测、点云与网格

```bash
python src/run_vggt.py \
  --image_dir data/my_object/images \
  --num_views 8 \
  --out outputs/my_object/pred.npz

python src/make_pointcloud.py \
  --vggt outputs/my_object/pred.npz \
  --out outputs/my_object/points.ply \
  --conf_percentile 50

python src/make_mesh.py \
  --pcd outputs/my_object/points.ply \
  --out_dir outputs/my_object/mesh
```

网格步骤会尝试 Poisson 重建，失败时尝试 Ball Pivoting；最终结果取决于点云质量和 Open3D 环境。VGGT 输出的坐标不能直接当作米制尺寸。

## 训练与评测

数据格式、LoRA 训练入口和运行条件统一放在 [doc/REPRODUCIBILITY.md](doc/REPRODUCIBILITY.md)。Hunyuan3D 实验有独立的上游环境和 CUDA 依赖，参见 [hunyuan/code/README.md](hunyuan/code/README.md)。

## 仓库结构

```text
src/                  VGGT 推理、几何重建、训练与评测
scripts/              权重下载、数据准备、实验编排
doc/                  复现说明、实验设计与阶段报告
results/vggt/         已有 VGGT 实验的小体积指标与图表
hunyuan/              Hunyuan3D 代码、报告、配置与结果
requirements-vggt.txt VGGT 路线依赖
```

## 已知边界

- VGGT 的 DTU 尺度实验未证明跨场景尺度泛化；常数预测器的对照分析保留在报告中。
- VGGT 的纹理退化为合成扰动，不能直接推断对所有真实弱纹理场景都有效。
- 多视角 Hunyuan3D 方法需要多张输入，比较时需要说明输入差异。
- 这里保存的是实验实现与历史结果，尚未提供完整自动化环境验收或预训练权重发布。

## 致谢与许可

基于 [VGGT](https://github.com/facebookresearch/vggt)、[Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) 和 Open3D 等项目开展实验。仓库代码许可证见 [LICENSE](LICENSE)；外部代码、模型与数据分别遵循其来源的许可条款。
