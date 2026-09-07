#!/usr/bin/env python3
"""DTU MVSNet 数据加载（米制真值，用于训练 ScaleHead 的米制尺度监督）。

格式（实测 data/3d_cv/DTU_MVS）：
  相机(共享)：DTU_MVS/{view:08d}_cam.txt  → extrinsic 4x4(world→cam) + intrinsic 3x3
  深度：DTU_MVS/Depths/scan{N}_train/depth_map_{view:04d}.pfm  (128x160, 毫米, 米制)
  图像：DTU_MVS/Rectified/scan{N}_train/rect_{view+1:03d}_{light}_r5000.png (1600x1200)

注意：depth(128x160) 是 640x512 裁剪区的 1/4，与全图非同比例。故米制监督用
**全局尺度匹配**(中位深度)，不依赖逐像素裁剪对齐——这正契合 ScaleHead 是全局标量。
返回接口对齐 co3d_data.Co3dSeqs：images(N,3,res,res), depth(N,res,res 米制),
extri(N,4,4), intri(N,3,3), is_metric=True。
"""
import glob, random, re, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

import cv2

ROOT = Path(__file__).resolve().parents[2]
DTU = ROOT / "data/3d_cv/DTU_MVS"


def read_image_cv2(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_pfm(p):
    with open(p, "rb") as f:
        color = f.readline().decode().rstrip() == "PF"
        w, h = map(int, f.readline().decode().split())
        scale = float(f.readline().decode().rstrip())
        endian = "<" if scale < 0 else ">"
        data = np.frombuffer(f.read(), endian + "f")
        shp = (h, w, 3) if color else (h, w)
        return np.flipud(data.reshape(shp)).astype(np.float32)


def read_cam(p):
    txt = Path(p).read_text().split()
    i = txt.index("extrinsic")
    extr = np.array(txt[i + 1:i + 17], dtype=np.float64).reshape(4, 4)
    j = txt.index("intrinsic")
    intr = np.array(txt[j + 1:j + 10], dtype=np.float64).reshape(3, 3)
    return extr, intr


def _cam_path(view):
    for c in [DTU / f"{view:08d}_cam.txt", DTU / "train" / f"{view:08d}_cam.txt"]:
        if c.exists():
            return c
    raise FileNotFoundError(f"cam {view}")


class DtuSeqs:
    """每次取一个 scan 的 N 个视角。is_metric=True。"""
    def __init__(self, res=224, light=3, scans=None):
        self.res = res; self.light = light
        depth_dir = DTU / "Depths"
        self.scans = []
        cand = scans or sorted(p.name for p in depth_dir.glob("scan*_train"))
        for s in cand:
            views = sorted(int(re.search(r"(\d+)", Path(f).stem).group(1))
                           for f in glob.glob(str(depth_dir / s / "depth_map_*.pfm")))
            if len(views) >= 3:
                self.scans.append((s, views))
        if not self.scans:
            raise SystemExit("无 DTU scan（Rectified 是否已解压?）")
        print(f"[dtu] {len(self.scans)} scan，每 scan {len(self.scans[0][1])} 视角", flush=True)

    def _load_view(self, scan, view):
        img_p = DTU / "Rectified" / scan / f"rect_{view+1:03d}_{self.light}_r5000.png"
        img = read_image_cv2(str(img_p)).astype(np.float32) / 255.0   # H,W,3
        dep = read_pfm(DTU / "Depths" / scan / f"depth_map_{view:04d}.pfm")  # 128,160 米制
        extr, intr = read_cam(_cam_path(view))
        return img, dep, extr, intr

    def sample(self, n_views=3, rng=random):
        scan, views = rng.choice(self.scans)
        sel = sorted(rng.sample(views, min(n_views, len(views))))
        imgs, deps, exts, ints = [], [], [], []
        R = self.res
        for v in sel:
            img, dep, extr, intr = self._load_view(scan, v)
            H, W = img.shape[:2]
            # 中心裁方 + 缩放到 R，内参随之调整
            s = min(H, W); y0 = (H - s) // 2; x0 = (W - s) // 2
            img = img[y0:y0 + s, x0:x0 + s]
            K = intr.copy(); K[0, 2] -= x0; K[1, 2] -= y0; K *= (R / s); K[2, 2] = 1.0
            t = torch.from_numpy(img).permute(2, 0, 1)[None]
            t = F.interpolate(t, size=(R, R), mode="bilinear", align_corners=False)[0]
            # 深度缩放到 R（米制值不变；全局尺度匹配损失不依赖逐像素对齐）
            dt = torch.from_numpy(dep.copy())[None, None]
            dt = F.interpolate(dt, size=(R, R), mode="nearest")[0, 0]
            imgs.append(t); deps.append(dt)
            exts.append(torch.from_numpy(extr).float()); ints.append(torch.from_numpy(K).float())
        return (torch.stack(imgs), torch.stack(deps),
                torch.stack(exts), torch.stack(ints), scan, sel)


if __name__ == "__main__":
    d = DtuSeqs(res=224)
    imgs, deps, ext, intr, scan, sel = d.sample(3)
    print(f"scan={scan} views={sel}")
    print(f"images={tuple(imgs.shape)} depth={tuple(deps.shape)} "
          f"depth范围={float(deps[deps>0].min()):.1f}~{float(deps.max()):.1f}mm")
    print(f"extri={tuple(ext.shape)} intri={tuple(intr.shape)}")
    print("DTU_LOADER", "OK" if imgs.shape[0] == 3 else "FAIL")
