# 数据集准备 · 零基础手把手指南

> 配合 [optimization_plan.md](optimization_plan.md) 看。本文假设你**完全不懂**，每个名词都解释。
> 读完你会知道：哪些数据集**只能下载不能手做**、哪些**你自己拍**、各自**长什么样**、**怎么验证做对了**。

---

## 0. 一句话先讲清楚（最重要）

微调（LoRA 训练）VGGT 需要的训练数据，**你做不出来**——因为它要求"每张照片精确的相机位置 + 每个像素的真实距离"，这得靠 3D 扫描仪/标定设备，普通手机拍照产生不了。**所以训练集只能下载现成的（Co3D / DTU）。**

你**能自己做**的，只有"弱纹理评测集"——拿手机拍几个白色/纯色物体，用来**定性展示**和跟传统方法对比，不参与训练。

| 数据集 | 谁来弄 | 用途 | 必须有真值？ |
|---|---|---|---|
| **Co3D** | 下载 | LoRA 训练主力 | 是（自带） |
| **DTU** | 下载 | 尺度实验（米制真值） | 是（自带） |
| **Dog** | 已就位 | 几何量化评测 | 是（已有 GT mesh） |
| **自拍弱纹理** | **你拍** | 定性 + 对比传统方法 | 否 |

---

## 1. 名词扫盲（看不懂下面就别往下读）

- **图像 image**：就是一张普通照片，H×W×3（高×宽×RGB 三通道）。
- **相机内参 intrinsics（矩阵 K，3×3）**：描述"这个镜头怎么把 3D 点投影成像素"的参数。核心 4 个数：焦距 `fx, fy`（像素单位）、主点 `cx, cy`（光心在图像上的像素坐标，通常≈图像中心）。**比喻**：镜头的"放大倍率 + 中心在哪"。
- **相机外参 extrinsics（4×4 矩阵）**：描述"这张照片是从空间哪个位置、朝哪个方向拍的"。本质是一个旋转 R + 平移 t。**比喻**：拍照时相机站在哪、朝哪看。
  - ⚠️ 约定：本项目（和 VGGT）用 **OpenCV 的 `world→camera`**，即这个矩阵把"世界坐标系里的 3D 点"变换到"相机坐标系"。方向搞反重建就全错。
- **深度图 depth map（H×W，浮点）**：和照片一样大的一张"图"，但每个像素存的不是颜色，而是**该像素对应的真实物体离相机有多远（距离/米）**。**比喻**：一张"灰度图"，越亮=越远（或越近，看约定）。这是微调最关键的**监督信号（真值答案）**。
- **点云 point cloud**：一堆带 (x,y,z) 坐标的 3D 点（可带颜色）。
- **真值 / GT (Ground Truth)**：标准答案。微调时拿模型预测的深度去跟"真值深度"比，差多少就是 loss。
- **为什么训练必须要相机外参+真值深度**：VGGT 输出的就是深度和 3D 点；要"教"它更准，必须有"标准答案深度"和"这张图到底从哪拍的"才能算对错。手机随手拍**没有**这两样。

---

## 2. VGGT 微调到底要喂什么（精确格式）

> 来源：实际读 `external/vggt/training/data/base_dataset.py` 源码。

VGGT 训练时，每次随机取**同一个物体的 N 个视角（N=3~12）**，**每个视角**必须提供：

| 字段 | 形状/类型 | 单位/约定 | 一句话解释 |
|---|---|---|---|
| `image` | H×W×3 uint8 | RGB | 那张照片 |
| `intri_opencv` | 3×3 float | 像素 | 内参 K（fx,fy,cx,cy） |
| `extri_opencv` | 4×4 float | — | 外参，**world→camera，OpenCV** |
| `depth_map` | H×W float | 米（或统一世界单位） | **真值深度**（监督信号） |
| `mask`（可选） | H×W bool | — | 哪些像素深度有效 |

`3D 点图 / 点掩码` 是代码**自动**从"深度+内外参"算的，**不用你提供**。

**所以"一份训练样本" = 一个物体的多张图 + 每张图的 K + 每张图的位姿 + 每张图的真值深度。** 这就是为什么必须用专业数据集——这些标注是用扫描仪/标定流程做出来的。

---

## 3. 数据集 A：Co3D（训练主力，必下）

**是什么**：Common Objects in 3D。Meta 出的，几千个**日常物体**的环绕视频，每帧都附带相机位姿和深度——正好符合上面格式，且 VGGT 官方就用它微调（自带 loader `external/vggt/training/data/datasets/co3d.py`，**不用你写代码**）。物体级，正好契合你的"狗/小物体"项目。

**为什么用它**：① 官方路径、风险最低；② 自带 loader；③ 标注现成（不用你标）；④ 物体级契合项目。

**目录长什么样**（下载解压后应是这个结构，co3d.py 就按这个找文件）：
```
CO3D_DIR/
  hydrant/                         # 一个类别
    106_12648_23157/               # 一个序列（一个具体物体）
      images/   frame000001.jpg ...   # 照片
      depths/   frame000001.jpg.geometric.png ...   # 真值深度（16bit PNG）
      depth_masks/ frame000001.png ...              # 有效像素掩码
    194_.../ ...
  teddybear/ ...
CO3D_ANNOTATION_DIR/
  hydrant.jgz                      # 该类别所有序列的逐帧标注(gzip json)：
                                   #   每帧的 R,T(位姿)、focal、principal_point(内参)
  teddybear.jgz ...
```
- `depths/*.geometric.png` 是 16 位 PNG，深度=像素值×一个比例（loader 内部 `read_depth` 处理，你不用管）。
- `.jgz` 标注**不是你做的**，是从 HuggingFace 下的现成文件。

**怎么下载（命令）**：
```bash
# 1) 官方下载器（Co3D 很大，务必只下几个类别！）
cd external && git clone https://github.com/facebookresearch/co3d.git
cd co3d
# 只下 3~5 个类别（每类挑就够 LoRA，别全下，全量好几 TB）
python ./co3d/download_dataset.py --download_folder /你的路径/CO3D --single_sequence_subset \
    --download_categories teddybear,hydrant,toybus
# 2) 下标注（VGGT 官方指定）
#    HuggingFace: JianyuanWang/co3d_anno  → 放到 CO3D_ANNOTATION_DIR
```
> 注：`--single_sequence_subset` 是小子集模式，省空间，先用这个跑通。具体参数以 co3d 仓库 README 为准（我后面会给 `scripts/prepare_co3d_subset.sh` 封装好）。

**怎么验证做对了**：
```bash
ls CO3D_DIR/teddybear/*/images | head      # 看到一堆 frameXXXX.jpg
ls CO3D_DIR/teddybear/*/depths | head      # 看到 *.geometric.png
ls CO3D_ANNOTATION_DIR                      # 看到 teddybear.jgz 等
```
三个都对 = Co3D 就绪。

---

## 4. 数据集 B：DTU（尺度实验专用，必下）

**是什么**：经典多视图重建评测数据集，**有米制（真实毫米/米）真值**——这是 Co3D 没有的（Co3D 尺度是相对的）。**只有米制真值，才能训练"尺度标定头"、才能量化"尺度模糊解决了没有"。**

**为什么必须额外要它**：尺度模糊的本质就是"差一个真实尺度"，必须有"真实尺寸答案"才能学和测。Co3D 给不了。

**目录长什么样**（DTU 有多个发行版，ML 常用的是 MVSNet 预处理版，结构类似）：
```
DTU_DIR/
  scan1/
    images/   00000000.jpg ...        # 多视角照片
    cams/     00000000_cam.txt ...     # 每视角：外参矩阵 + 内参矩阵 + 深度范围
    depths/   00000000.pfm ...         # 真值深度（.pfm 浮点格式，米/毫米）
  scan4/ ...
```
- `*_cam.txt` 里就是位姿+内参（文本，能直接打开看）。
- `.pfm` 是浮点深度图格式（OpenCV/imageio 能读）。
- ⚠️ 不同 DTU 下载包结构**可能不一样**，先下下来跑这个看结构：
```bash
find DTU_DIR -maxdepth 3 -type d | head; ls DTU_DIR/*/ | head
```
把结构发我，我据此写 `external/vggt/training/data/datasets/dtu.py`（一个把 DTU 转成第 2 节那张表的 loader，~100 行，**我写，不用你写**）。

**怎么下载**：用开题报告里那个链接（百度 aistudio DTU），或 MVSNet 版 DTU。**只取 ~15 个 scan 训练 + 几个测试**就够 LoRA。

**怎么验证**：能 `find` 到 images/cams/depths 三类，且 cams 文本能打开看到数字矩阵。

---

## 5. 数据集 C：Dog（评测，已就位，不用动）

已在 `data/dog/`：72 张图 + `dog_ground-truth.ply`（带面的真值 mesh）。**作用**：作为"考卷带答案"——重建出来跟它算 Chamfer/F-score（`src/eval_geometry.py` 已能用）。不参与训练，是 held-out 测试。

---

## 6. 数据集 D：你自己拍的"弱纹理评测集"（这个你来做，超详细）

**目的**：证明"纹理缺失（弱纹理）"问题——传统 COLMAP 在白墙/纯色面会崩，VGGT 不崩。这是定性+对比，**不参与训练，不需要真值**。

**拍什么**（每样 1 个物体，建议 3~5 个）：
- 弱纹理目标：**纯白马克杯、纯色盒子、单色光滑石膏像、白色塑料件**
- 对照强纹理目标：有花纹/贴纸的盒子（用来对比"有纹理时两种方法都行")

**怎么拍（手机，照搬即可）**：
1. 物体放桌上**别动**，**人绕着物体走一圈拍**（不是转物体）。
2. 拍 **30~50 张**，相邻两张挪一点点，**相邻重叠 ≥70%**（看着像连续帧）。
3. 高度分 3 圈：平视一圈、略俯视一圈、略仰视一圈（这样才有上下覆盖，否则没顶/底）。
4. **放一个已知尺寸的参照物**进画面：一把尺子、或一张 A4 纸、或一个量好边长的小盒子（**用于尺度评测**，记下它真实尺寸）。
5. 光线稳定、别过曝、别运动模糊、背景别有人走动。
6. 同一手机、同一镜头、别变焦。

**存成什么格式（照这个建目录、命名）**：
```
data/weaktex/
  white_mug/
    images/  000.jpg 001.jpg 002.jpg ...   # 三位数字连续命名，从 000 开始
    note.txt                                # 写：参照物是什么、真实尺寸多少 mm
  plain_box/
    images/ 000.jpg ...
    note.txt
  textured_box/         # 对照组（有纹理）
    images/ 000.jpg ...
```
**就这么简单**——只要 `images/` 一堆按 `000.jpg,001.jpg…` 命名的照片 + 一个写参照物尺寸的 `note.txt`。和我们之前跑 Dog 用的格式一模一样。

**怎么用（我来跑）**：VGGT 重建 vs COLMAP 重建，同物体对比——COLMAP 在 white_mug/plain_box 上会失败/残缺，VGGT 能出形状 = 你的"解决纹理缺失"证据。

**怎么验证你拍对了**：
- 每个物体 ≥30 张、命名连续；
- 随便翻几张，相邻两张视角差很小（重叠大）；
- 画面里能看到参照物且尺寸记在 note.txt；
- 物体没动、不糊。

---

## 7. 最终目录总览（做完应该是这样）

```
3D_Reconstruction/
  data/
    dog/ ...                         # 已就位（评测）
    weaktex/<物体>/images/*.jpg      # 你拍的（弱纹理定性）
  /你的大盘/CO3D/<类别>/<序列>/{images,depths,depth_masks}   # 下载（训练）
  /你的大盘/CO3D_ANNO/<类别>.jgz                              # 下载（标注）
  /你的大盘/DTU/scanN/{images,cams,depths}                    # 下载（尺度实验）
```
（Co3D/DTU 体积大，放外置盘/大目录，别放进 git，已 `.gitignore`。）

---

## 8. 你现在能立刻做的 vs 要等的

| 任务 | 现在能做？ | 谁做 |
|---|---|---|
| 拍弱纹理评测集（第 6 节） | ✅ 现在就能拍 | **你** |
| 下载 Co3D 子集 | ✅ 能（我给封装脚本） | 你/脚本 |
| 下载 DTU 子集 | ✅ 能 | 你 |
| 写 Co3D loader | 不用，官方自带 | — |
| 写 DTU loader | 等你下完发我结构 | **我** |
| LoRA+ScaleHead 代码 + Mac 冒烟 | ✅ 不依赖大数据 | **我**（Phase A） |
| 全量训练 | 等数据+GPU | 后续 |

**建议并行**：你这两天**先按第 6 节拍弱纹理数据**（你唯一要手做的）；同时我推进 Phase A（写 LoRA+ScaleHead 代码、Mac 冒烟），并给你 Co3D/DTU 下载脚本。

---

## 9. 小白 FAQ

- **Q：我能不能自己拍照当训练数据？** A：不能。训练要"精确位姿+真值深度"，手机拍不出来。自拍只能当评测/定性。
- **Q：Co3D 那么大下得完吗？** A：只下 3~5 类的小子集（`--single_sequence_subset`），几十 GB，不下全量。
- **Q：深度图我要自己标吗？** A：不要。Co3D/DTU 自带，下载即有。
- **Q：`.jgz / .pfm` 是什么？** A：Co3D 的标注压缩包 / DTU 的浮点深度格式。loader 自动读，你不用管。
- **Q：DTU 必须要吗？** A：要——没它就没法做"尺度模糊"实验和米制评测（作业+任务书核心点之一）。
- **Q：弱纹理集没真值怎么评？** A：定性看 + 跟 COLMAP 对比（它崩你不崩）+ 借 Dog 做带真值的受控对比。
