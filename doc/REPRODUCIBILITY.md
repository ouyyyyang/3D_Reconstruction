# 复现与实验入口

本说明对应 `main` 中的 VGGT 实现。Hunyuan3D 入口见[代码索引](../hunyuan/code/README.md)；传统 SfM 保留在 [`tra` 分支](https://github.com/ouyyyyang/3D_Reconstruction/tree/tra)。

## 环境与模型

- 本地环境为 Python 3.11、macOS arm64；部分脚本也提供 CUDA/CPU 选择。
- VGGT 上游 commit：`9e4fa662a8893ed348d048e8b57816c12593448b`，本地上游工作树无修改。
- [requirements-vggt.txt](../requirements-vggt.txt) 是直接依赖清单；[vggt-environment.json](vggt-environment.json) 记录整理时本地环境中的版本，不是跨平台安装保证。
- 基础权重约定路径：`external/vggt-mps/models/vggt_model.pt`。推理入口可在缺失时尝试 Hugging Face，LoRA 封装需要该本地文件。
- 不要直接套用上游旧版依赖文件覆盖当前环境；根据设备准备相互兼容的 PyTorch 与 torchvision。

获取代码、依赖与权重的命令见[根 README](../README.md)。本次整理没有重新训练或重新计算全部实验指标。

## 数据准备

任意物体推理只需多视角图像；训练和存档实验依赖以下目录约定：

```text
data/
├── dog/data_image/Dog_RGB/     Dog 多视角图像
└── 3d_cv/
    ├── CO3D_DIR/              Co3D images/depths/depth_masks/masks
    ├── CO3D_ANNO_3cat/        按类别和 train/test 划分的 .jgz 标注
    └── DTU_MVS/               Rectified/、Depths/ 和相机文件
```

Co3D 加载器读取 `teddybear`、`hydrant`、`toybus` 三类；标注结构与过滤方法见 [co3d_data.py](../src/train/co3d_data.py) 和 [filter_co3d_anno.py](../scripts/filter_co3d_anno.py)。DTU 格式与单位约定见 [dtu_data.py](../src/train/dtu_data.py)。历史说明见 [dataset_guide.md](dataset_guide.md)。

训练前核对各入口的参数和数据目录。历史脚本的默认目录用于复现实验，不代表仓库已附带这些数据。

## 推理与几何重建

| 文件 | 作用 |
| --- | --- |
| [run_vggt.py](../src/run_vggt.py) | 多视角图像 → 深度、置信度、点坐标、相机内外参 |
| [make_pointcloud.py](../src/make_pointcloud.py) | 根据置信度筛选和导出点云 |
| [make_mesh.py](../src/make_mesh.py) | 点云 → Poisson/Ball Pivoting 网格与预览 |
| [make_mesh_tsdf.py](../src/make_mesh_tsdf.py) | 深度融合的 TSDF 路线 |
| [eval_geometry.py](../src/eval_geometry.py) | 重建几何与参考模型评估 |

## 纹理鲁棒性实验

```bash
# 检查训练参数，不开始训练
python src/train/train_texture_lora.py --help

# M0 / M1 / M2：需要 Co3D、DTU、Dog 数据与基础权重
zsh scripts/run_overnight.sh

# M3：在纹理蒸馏中加入位姿保持
zsh scripts/run_m3.sh
```

编排脚本在仓库根目录运行，使用 `.venv/bin/python`。新结果写入 `outputs/exp_v2/`，日志写入 `logs/`。完成标记用于跳过已完成步骤；重新比较实验时，需检查标记与模型、参数是否对应。

M0 为冻结 VGGT，M1 为 naive 微调，M2 为深度蒸馏，M3 同时保持深度与位姿。[results/vggt/](../results/vggt/) 是已有结果快照，不会被训练脚本自动覆盖。

## 报告阅读顺序

1. [VGGT 结果表](../results/vggt/RESULTS.md)：指标与图表。
2. [VGGT 实验报告](results_report_v2.md)：鲁棒性实验及早期尺度结论的纠正。
3. [Hunyuan3D 总报告](../hunyuan/REPORT.md)：尺度、纹理、多视角实验及局限。

历史阶段文档保留了当时的计划、路径与结论。阅读尺度结果时，以后续的常数基线分析为准，不能把单数据集校准解释成已解决跨场景尺度模糊。
