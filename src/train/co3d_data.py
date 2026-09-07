#!/usr/bin/env python3
"""最小 Co3D 数据加载（喂 VGGTScaleLoRA 训练）。
读过滤后的标注(filepath/extri/intri) + 磁盘图/深度；中心裁方+缩放到 res，
图与深度像素对齐，内参随之调整。返回训练一个序列的一批视角。

数据：data/3d_cv/{CO3D_DIR, CO3D_ANNO_3cat}
"""
import gzip, json, random, sys
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "external" / "vggt"))
sys.path.insert(0, str(ROOT / "external" / "vggt" / "training"))
from data.dataset_util import read_image_cv2, read_depth

CATS = ["teddybear", "hydrant", "toybus"]


class Co3dSeqs:
    def __init__(self, co3d_dir, anno_dir, split="train", res=224, min_frames=24):
        self.co3d = Path(co3d_dir); self.res = res
        self.seqs = []  # [(cat, seq_name, [frames])]
        for c in CATS:
            f = Path(anno_dir) / f"{c}_{split}.jgz"
            if not f.exists():
                continue
            ann = json.loads(gzip.open(f).read())
            for seq, frames in ann.items():
                if len(frames) >= min_frames:
                    self.seqs.append((c, seq, frames))
        if not self.seqs:
            raise SystemExit(f"无可用序列: {anno_dir} split={split}")
        print(f"[co3d] split={split}: {len(self.seqs)} 序列, "
              f"共 {sum(len(s[2]) for s in self.seqs)} 帧", flush=True)

    def _prep(self, frame):
        base = str(self.co3d / frame["filepath"])
        img = read_image_cv2(base)                       # HxWx3 uint8
        dep = read_depth(base.replace("/images", "/depths") + ".geometric.png",
                         1.0).astype(np.float32)          # HxW
        # 两种 mask：depth_masks=可靠深度(MVS), masks=前景物体
        dm = cv2.imread(base.replace("/images", "/depth_masks").replace(".jpg", ".png"),
                        cv2.IMREAD_GRAYSCALE)
        fg = cv2.imread(base.replace("/images", "/masks").replace(".jpg", ".png"),
                        cv2.IMREAD_GRAYSCALE)
        # mask 只用于"训练时掩损失"，不动 depth 本身(推理/可视化看完整深度)
        valid = dep > 0
        if dm is not None and dm.shape == dep.shape:
            valid &= dm > 0                              # 可靠深度(MVS)
        if fg is not None and fg.shape == dep.shape:
            valid &= fg > 127                            # 前景物体
        pos = dep[valid]
        if pos.size > 0:                                 # 远离群进 mask(不清零 depth)
            valid &= dep <= np.percentile(pos, 98)
        K = np.array(frame["intri"], dtype=np.float64)   # 3x3
        E = np.array(frame["extri"], dtype=np.float64)   # 3x4
        H, W = img.shape[:2]
        s = min(H, W); y0 = (H - s) // 2; x0 = (W - s) // 2
        img = img[y0:y0 + s, x0:x0 + s]
        dep = dep[y0:y0 + s, x0:x0 + s]
        valid = valid[y0:y0 + s, x0:x0 + s]
        R = self.res
        it = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        it = F.interpolate(it[None], size=(R, R), mode="bilinear",
                           align_corners=False)[0]
        dt = F.interpolate(torch.from_numpy(dep)[None, None], size=(R, R),
                           mode="nearest")[0, 0]                       # 完整深度
        mt = F.interpolate(torch.from_numpy(valid.astype(np.float32))[None, None],
                           size=(R, R), mode="nearest")[0, 0] > 0.5    # 监督 mask
        K = K.copy(); K[0, 2] -= x0; K[1, 2] -= y0
        sc = R / s; K[0, :] *= sc; K[1, :] *= sc
        E4 = np.eye(4); E4[:3, :4] = E
        return it, dt, mt, torch.from_numpy(K).float(), torch.from_numpy(E4).float()

    def sample(self, num_views, rng=random):
        c, seq, frames = rng.choice(self.seqs)
        n = min(num_views, len(frames))
        idx = sorted(rng.sample(range(len(frames)), n))
        imgs, deps, msks, Ks, Es = zip(*[self._prep(frames[i]) for i in idx])
        images = torch.stack(imgs)                       # (N,3,R,R)
        depth = torch.stack(deps)[None]                  # (1,N,R,R) 完整深度
        mask = torch.stack(msks)[None]                   # (1,N,R,R) 训练监督 mask
        K = torch.stack(Ks)[None]; E = torch.stack(Es)[None]
        return dict(images=images, gt_depth=depth.unsqueeze(-1),
                    mask=mask, intrinsic=K, extrinsic=E,
                    seq=f"{c}/{seq}")


if __name__ == "__main__":
    ds = Co3dSeqs("data/3d_cv/CO3D_DIR", "data/3d_cv/CO3D_ANNO_3cat",
                  split="train", res=224)
    b = ds.sample(3)
    for k, v in b.items():
        print(k, tuple(v.shape) if torch.is_tensor(v) else v)
    print("有效深度 %.1f%%" % (100 * b["mask"].float().mean()))
    print("SELFTEST PASS")
