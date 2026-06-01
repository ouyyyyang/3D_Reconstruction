# 相对尺度(长宽高比例)调查存档 — 暂停点记录

> 2026-05-29。本线**暂停**，先完善绝对尺度。恢复时从本文「待办/恢复点」继续。
> 全部实验在 GPU2 纯评估完成，脚本在 `cv/Hunyuan3D-2.1-code/`，产物在 `cv/abo/phase1/`。

## 0. 一句话结论
相对尺度的薄轴(最薄/最长 = r3)误差 **不是 DiT 能力问题，是单视角下「厚度不可观测」的信息问题**（与绝对尺度同性质的单图欠定模糊）。方向已定为**多视角条件**真正解掉它，但**训练前必须先拿到 MV zero-shot baseline**（未完成，见恢复点）。

## 1. 诊断：上一夜整夜 LoRA 为何把模型训崩（已定论）
- 配置 lr1e-4/rank16/q,k,v,o/bs1/37000步(74epoch/500样本)：16个val只1个能出mesh，比例误差比base还差(负结果)。
- **早ckpt扫描**(`eval_early_ckpts.py`)：step1000 已 9/16 且比例误差0.276(base 0.104)，2000→2/16，3000→1/16 **单调崩塌，从一开始就崩**，无可用早ckpt。
- **根因**(`diag_fm_loss.py`,`diag_tbin.py`)：FM 逐步 loss 对条件 SNR 极低——base 模型 matched(图i,mesh i) vs shuffled(图i,mesh j) 的 FM loss 几乎相等(1.52 vs 1.48，全 t 段 Δ≈0)→损失被噪声匹配主导，比例信号<3%。lr1e-4 下 AdamW 把噪声梯度归一化成满步长→LoRA权重发散(|lora_B| 0→88/1k步)→DiT塌成近似常数预测器→"no surface"。真实 base FM loss=1.52，训练把它**练高到1.99**(tensorboard全程~1.99其实是练坏后的值)。
- **教训**：单纯降 lr 治标不治本（FM 对 r3 无信号）；必须让 r3 可观测后 FM 才有信号。

## 2. base 相对尺度失败指纹（`char_relative.py`，60 val，三域）
- **VAE 不是瓶颈**：GT→VAE round-trip 对一般物体比例误差仅 0.011；只极薄物(纸/r3<0.05)VAE自己崩(如 PAPER_PRODUCT r3 0.08→0.885)。
- **可观测轴 r2 误差仅 ~0.06**（DiT 不差）。
- **薄轴 r3 = 回归到均值**：扁物增厚(r3_bias **+0.187**)、厚物变薄(**−0.078**)——典型「输入看不到厚度→吐先验条件均值」签名。
- 渲染 vs 真实照片互有高低，非单调域差。

## 3. 决定性：单视角薄轴不可观测（`char_viewrender.py`，自己 pyrender 渲 GT 多视角喂 Hunyuan）
- **同一物体、同一 DiT，仅换相机角度，r3 在 0.002↔1.0 剧烈摆动**：
  - HOME_MIRROR(gt0.012)：正面0.403 / 侧面0.022
  - ANIMAL_COLLAR(gt0.041)：正面1.000(当成立方体) / 俯视0.006(完美)
  - 扁物跨视角 spread 0.53~0.99，最佳视角 err 常<0.01。
- → 厚度从信息充分的视角**可恢复**，单视角给不到 → 多视角能解。

## 4. 关键代码发现（实现多视角的基础）
- `hy3dshape/models/conditioner.py` 原生有 **`DinoImageEncoderMV`**（Hunyuan2mv血统）：接 `[bs,num_views,c,h,w]`，逐视角过 DINOv2，加**固定 sincos 视角嵌入(无新增可学参数)**，拼成 `[bs, num_views*1370, 1024]`。`use_cls_token=true`(同base)即开箱给出 5480=4×1370 token（已冒烟验证 `mv_smoke_encoder.py`）。
- 已打补丁：MV `forward` 加 `**kwargs`（原缺，`Diffuser.forward` 传 `text=` 会崩）。备份 `conditioner.py.bak`。
- **pipeline 生成路径不支持 MV**：`prepare_image` 把图列表 cat 到 batch 维(`[nv,c,h,w]`)，非 MV 要的 5D `[bs,nv,c,h,w]`→需自定义 CFG 去噪生成(`mv_baseline.py` 已写此逻辑：uncond=zeros_like(cond) 绕开 token 数)。
- 训练前向已冒烟(`mv_smoke_train.py` 在补 `**kwargs` 前因 text 报错；补后应通——**待复跑确认**)。
- 数据真相：`render_cond/000-023.png` 是**同一张真实商品照片复制24份**(非24视角!)；训练/评估条件=单张真实照片(rembg抠图)。真实照片在 `abo/images_full/*.jpg`，499/500 训练物体有。`abo_dit_prep.py` 渲染逻辑其实没渲多视角。
- pyrender/EGL 可用(`PYOPENGL_PLATFORM=egl`)。

## 5. 待办 / 恢复点（恢复本线时从这里继续）
1. **修 `mv_baseline.py` 的 import 路径**：`sys.path.insert(0,"./hy3dshape")`(原写成 `"."`，从 code root 跑会 `ModuleNotFoundError: hy3dshape.utils`)，复跑拿到 **MV zero-shot baseline**（base DiT 喂4视角的 r3）。这是训练前必须有的对照——若 zero-shot 已好则不能直接训/需重定目标；若不好则它是训练要超越的 baseline。
2. 设计多视角 LoRA 微调：渲 GT 多视角做训练数据(需写多视角 dataset/dataloader，现 `dit_asl` 只出单图) + `DinoImageEncoderMV(view_num=4)` 条件 + LoRA 微调 DiT cross-attn + FM loss(多视角下 r3 可观测→FM 有信号) + MV held-out 评估 r3。配置 `configs/abo_dit_mv.yaml` 已起草。
3. 训练前配置先给用户签字(硬规则)。GPU2 only。

## 6. 相关脚本/产物
- 诊断：`eval_early_ckpts.py` `diag_fm_loss.py` `diag_tbin.py`
- 刻画：`char_relative.py`(→`abo/phase1/char_relative/{rows,summary}.json`+mesh/) `char_viewrender.py`(→viewrender.json+各视角png)
- 多视角：`mv_smoke_encoder.py` `mv_smoke_train.py` `mv_baseline.py` `configs/abo_dit_mv.yaml` `hy3dshape/models/diffusion/distill_sit.py`(B方案自蒸馏的早期尝试，后被多视角方向取代)
