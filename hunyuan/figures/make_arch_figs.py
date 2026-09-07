#!/usr/bin/env python3
"""
生成 4 张结构图(PNG@200dpi + SVG)：
  fig1 原版 Hunyuan3D-2.1            (横版 rankdir=LR)
  fig2 绝对尺度修改(旁挂回归头)       (含损失公式)
  fig3 相对尺度修改(多视角 + LoRA DiT) (含损失公式)
  fig4 纹理修改(LoRA Paint UNet)       (含损失公式)
无图例。CJK 字体: Arial Unicode MS。依赖: graphviz `dot`(homebrew)。
用法: python3 make_arch_figs.py
"""
import os, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = "Arial Unicode MS"

# 样式
FROZEN = 'style="rounded,filled", fillcolor="#E8EEF7", color="#5B7FB5"'
NEW    = 'style="rounded,filled", fillcolor="#FFF2CC", color="#C99A1E", penwidth=2'
LORA   = 'style="rounded,filled", fillcolor="#FCE4D6", color="#C55A11", penwidth=2'
DATA   = 'shape=folder, style="filled", fillcolor="#EDEDED", color="#888888"'
OUT    = 'style="rounded,filled", fillcolor="#E2EFDA", color="#548235", penwidth=2'
LOSS   = 'shape=note, style="filled", fillcolor="#FDE9E9", color="#C00000", fontcolor="#900000", fontsize=10'
IN     = 'shape=oval, style="filled", fillcolor="#F2F2F2", color="#888888"'
NOTE   = 'shape=box, style="rounded,dashed,filled", fillcolor="#FAFAFA", color="#999999", fontcolor="#555555", fontsize=10'


def header(rankdir="TB"):
    return f'''digraph G {{
  rankdir={rankdir}; bgcolor="white"; nodesep=0.35; ranksep=0.5;
  node [shape=box, style="rounded,filled", fontname="{FONT}", fontsize=11, margin="0.14,0.09"];
  edge [fontname="{FONT}", fontsize=9, color="#555555"];
  graph [fontname="{FONT}", fontsize=13, labelloc="t"];
'''

# ---------------- Fig 1: 原版 Hunyuan3D-2.1 (横版) ----------------
fig1 = header("LR") + f'''
  label="图1  原版 Hunyuan3D-2.1：单图三维重建（Shape 形状 → Paint 上色，两阶段）";
  in1 [label="输入\\n单张图片", {IN}];

  subgraph cluster_shape {{
    label="Shape 形状分支"; style="rounded"; color="#5B7FB5"; bgcolor="#F7F9FC";
    ip  [label="ImageProcessorV2\\n去背景 / 缩放 518", {FROZEN}];
    enc [label="SingleImageEncoder →\\nDinoImageEncoder\\nDINOv2-large（单视角）\\n→ 1370 token, dim 1024", {FROZEN}];
    dit [label="Shape-DiT  HunYuanDiTPlain\\nflow-matching(velocity)\\ndepth21 / hidden2048\\nMoE 6层×8专家, ~3.4B\\n去噪 4096 latent\\n(图像 token 作 cross-attn 条件)", {FROZEN}];
    vae [label="ShapeVAE decoder\\n隐式场 → marching cubes", {FROZEN}];
    mesh [label="归一化网格\\n(最长边≈2, 无单位\\n★无绝对尺度)", {FROZEN}];
    ip -> enc -> dit -> vae -> mesh;
  }}

  subgraph cluster_paint {{
    label="Paint 上色分支 (paintpbr-v2-1)"; style="rounded"; color="#5B7FB5"; bgcolor="#F7F9FC";
    paint [label="多视角 UNet（SD2.1, num_view=6）\\n+ DINOv2-giant 条件\\n内部: unet + 深拷贝 unet_dual\\n→ 6 视角 PBR(albedo + 金属-粗糙)", {FROZEN}];
    bake  [label="反投影烘焙\\n→ UV 贴图", {FROZEN}];
    paint -> bake;
  }}

  out [label="带 PBR 材质的\\n三维网格", {OUT}];

  in1 -> ip;
  mesh -> paint [label="mesh"];
  in1 -> paint [label="+ 原始照片", style=dashed, constraint=false];
  bake -> out;
}}
'''

# ---------------- Fig 2: 绝对尺度 ----------------
fig2 = header("TB") + f'''
  label="图2  绝对尺度修改：复用冻结编码器 + 新增回归头（旁挂模块，不改 Hunyuan 生成权重）";
  in1 [label="输入：单张图片", {IN}];
  enc [label="Hunyuan DINOv2-large 编码器（冻结）\\n复用 Shape 分支同一个 → 取 cls token (1024 维)", {FROZEN}];
  head [label="回归头（新增，唯一可训 ~0.3M）\\nLayerNorm → Linear(1024→256) → GELU\\n→ Dropout(0.3) → Linear(256→1)\\n预测 ŷ = log(最长边 / 米)", {NEW}];
  loss [label="训练损失：SmoothL1 / Huber（在 log 尺寸上回归）\\n────────────────\\nŷ = Head(DINOv2 的 cls 特征)\\ny  = ln(真实最长边 S，单位米)\\nd = ŷ − y\\nL = 0.5·d²       若 |d| < 1\\nL = |d| − 0.5    否则\\n────────────────\\n推理: Ŝ = exp(ŷ)，归一化网格整体 ×Ŝ\\n(在 log 空间回归 → 大/小物体相对误差被均衡对待)", {LOSS}];
  scale [label="Ŝ = exp(ŷ)\\n归一化网格 ×Ŝ", {NEW}];
  out [label="带真实尺寸(米)的网格\\n尺寸相对误差中位 7.68%（基线 19.5%）", {OUT}];
  note [label="性质：只“读”编码器特征 + 外接头；\\n不进入 / 不改动 Shape-DiT 与 VAE 的生成。", {NOTE}];

  in1 -> enc -> head -> scale -> out;
  head -> loss [label="训练时", style=dashed, color="#C00000", fontcolor="#C00000", constraint=false];
  scale -> note [style=invis];
}}
'''

# ---------------- Fig 3: 相对尺度 ----------------
fig3 = header("TB") + f'''
  label="图3  相对尺度修改：多视角条件 + LoRA 微调 Shape-DiT 的 cross-attention（真正“动主干”）";
  data [label="新增数据管线：GT 网格离线渲 4 视角\\n(elev/azim = 15/0, 15/90, 20/200, 75/30)\\nmv_render_data.py + dit_asl_mv.py\\n(自写 dataset, stack 成 [4,3,H,W])", {DATA}];
  mvenc [label="DinoImageEncoderMV（Hunyuan 原生类，2mv 血统；非自写）\\n4 视角各过同一 DINOv2 + 固定 sincos 视角嵌入(无新增参数)\\n→ 4×1370 token　★多视角让“厚度”可观测", {FROZEN}];
  dit [label="Shape-DiT  HunYuanDiTPlain（主干冻结）\\n✦ LoRA(rank16) 注入 cross-attention 的\\nto_q / to_k / to_v / out_proj（唯一可训）\\nstep-750 早停", {LORA}];
  loss [label="训练损失：flow-matching（Linear path，预测 velocity 速度场）\\n────────────────\\nclean 潜变量 z1 = ShapeVAE.encode(GT 表面点云)\\n噪声 z0 ~ N(0, I)\\n线性插值 z_t = (1−t)·z0 + t·z1,  0 ≤ t ≤ 1\\n目标速度 v* = z1 − z0\\nL = E[ || v_θ(z_t, t, c_mv) − v* ||² ]\\n  其中 c_mv = 4 视角条件 token\\n────────────────\\n★ 梯度只回传到 LoRA；单视角时 loss 对条件不敏感(无信号)，\\n多视角让薄轴可观测 → loss 才有信号(训练中真实波动 ~1.1–1.9)", {LOSS}];
  vae [label="ShapeVAE decoder → marching cubes（冻结）", {FROZEN}];

  data -> mvenc -> dit -> vae;
  dit -> loss [label="训练时", style=dashed, color="#C00000", fontcolor="#C00000", constraint=false];
}}
'''

# ---------------- Fig 4: 纹理 ----------------
fig4 = header("TB") + f'''
  label="图4  纹理修改：LoRA 微调 Paint 多视角 UNet + 显存手术（训练跑通，诚实负结果）";
  in1 [label="输入：网格 + 真实照片", {IN}];
  data [label="PBR 训练数据：nvdiffrast 渲 albedo + 金属-粗糙\\n(tex_render_data3.py，6 视角 · 150 物体 · 云端)", {DATA}];
  paint [label="Paint 多视角 UNet（SD2.1, num_view=6）+ DINOv2-giant（主干冻结）\\n内部：unet + 深拷贝 unet_dual\\n✦ peft 注入 LoRA(rank16) 到 to_q/to_k/to_v/to_out.0（仅 11.56M 可训）\\n✦ 显存手术：双 UNet 梯度检查点 + spawn + DDP → 30GB(OOM)→18GB", {LORA}];
  loss [label="训练损失：PBR 重建 L2 + 多视角一致性\\n────────────────\\nL = || albedo_pred − albedo_gt ||²      (反照率 albedo)\\n  + || mr_pred − mr_gt ||²            (金属-粗糙 metallic-roughness)\\n  + λ · L_一致性                       (跨 6 视角一致性约束)\\n────────────────\\n在“干净” albedo/mr 上(nvdiffrast UV 采样, 避免光照污染)\\nbf16 · grad-accum 4 · 取 step-150", {LOSS}];
  bake [label="反投影烘焙 → UV 贴图（冻结）", {FROZEN}];
  out [label="上色网格\\n完整 10 物体评估：base ≈ FT，无可测增益（诚实负结果）", {OUT}];
  note [label="性质：改 Paint 主模型——LoRA 改了 UNet 注意力权重；\\n训练成功跑通，但纹理无增益（背面本质不可观测）。", {NOTE}];

  in1 -> paint;
  data -> paint [label="训练数据", style=dashed];
  paint -> bake -> out;
  paint -> loss [label="训练时", style=dashed, color="#C00000", fontcolor="#C00000", constraint=false];
  bake -> note [style=invis];
}}
'''

FIGS = {"fig1_hunyuan_original": fig1,
        "fig2_absolute_scale": fig2,
        "fig3_relative_scale": fig3,
        "fig4_texture": fig4}

for name, dot in FIGS.items():
    dot_path = os.path.join(HERE, name + ".dot")
    with open(dot_path, "w") as f:
        f.write(dot)
    subprocess.run(["dot", "-Tpng", "-Gdpi=200", dot_path, "-o", os.path.join(HERE, name + ".png")], check=True)
    subprocess.run(["dot", "-Tsvg", dot_path, "-o", os.path.join(HERE, name + ".svg")], check=True)
    print("rendered", name)

print("DONE ->", HERE)
