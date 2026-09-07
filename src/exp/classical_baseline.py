#!/usr/bin/env python3
"""经典 SfM 可行性基线：纹理退化下 SIFT 对应点数 + 双视位姿恢复成功率。
论证"经典方法依赖特征对应，纹理消失即崩"（VGGT 无需对应 → 鲁棒）。
Mac 无 CUDA 跑不了 COLMAP dense；用 SIFT 对应+位姿恢复作经典可行性代理。

用法: python classical_baseline.py --out outputs/exp_v2/classical.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import cv2
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "exp"))
from texture_degrade import degrade, LEVELS

RES = 512


def square_K_dog():
    # 2272x1704, fx=fy=4465, cx=1136,cy=852 → 中心裁方(s=1704,x0=284) → 缩放到 RES
    x0 = (2272 - 1704) // 2
    cx, cy = 1136 - x0, 852.0
    sc = RES / 1704.0
    return np.array([[4465 * sc, 0, cx * sc], [0, 4465 * sc, cy * sc], [0, 0, 1]], float)


def load_dog_square(n=10, stride=2):
    # 相邻帧(小基线)：保证 L0 经典位姿可恢复，从而隔离"纹理退化"的影响
    paths = sorted((ROOT / "data/dog/data_image/Dog_RGB").glob("*.JPG"))
    idx = (np.arange(n + 1) * stride) % len(paths)
    out = []
    for i in idx:
        im = cv2.imread(str(paths[i]))                       # BGR
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        H, W = im.shape[:2]; s = min(H, W); y0 = (H - s)//2; x0 = (W - s)//2
        im = im[y0:y0+s, x0:x0+s]
        im = cv2.resize(im, (RES, RES))
        out.append(torch.from_numpy(im).permute(2, 0, 1).float() / 255.0)
    return out


def deg_to_gray_u8(t, level):
    d = degrade(t, level).clamp(0, 1).permute(1, 2, 0).numpy()
    return cv2.cvtColor((d * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", type=int, default=9)
    args = ap.parse_args()

    sift = cv2.SIFT_create()
    bf = cv2.BFMatcher()
    K = square_K_dog()
    imgs = load_dog_square(args.pairs + 1)

    res = {"levels": list(range(LEVELS + 1)), "res": RES, "pairs": args.pairs,
           "n_keypoints": [], "n_good_matches": [], "pose_inliers": [], "success_rate": []}
    INLIER_OK = 15
    for L in range(LEVELS + 1):
        kps, goods, inls, succ = [], [], [], []
        for i in range(args.pairs):
            ga = deg_to_gray_u8(imgs[i], L); gb = deg_to_gray_u8(imgs[i + 1], L)
            ka, da = sift.detectAndCompute(ga, None)
            kb, db = sift.detectAndCompute(gb, None)
            kps.append(len(ka))
            if da is None or db is None or len(ka) < 8 or len(kb) < 8:
                goods.append(0); inls.append(0); succ.append(0); continue
            m = bf.knnMatch(da, db, k=2)
            good = [a for a, b in m if a.distance < 0.75 * b.distance]  # Lowe ratio
            goods.append(len(good))
            if len(good) < 8:
                inls.append(0); succ.append(0); continue
            pa = np.float32([ka[g.queryIdx].pt for g in good])
            pb = np.float32([kb[g.trainIdx].pt for g in good])
            E, mk = cv2.findEssentialMat(pa, pb, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
            if E is None or mk is None:
                inls.append(0); succ.append(0); continue
            n_in, _, _, mk2 = cv2.recoverPose(E, pa, pb, K, mask=mk)
            inls.append(int(n_in)); succ.append(1 if n_in >= INLIER_OK else 0)
        res["n_keypoints"].append(float(np.mean(kps)))
        res["n_good_matches"].append(float(np.mean(goods)))
        res["pose_inliers"].append(float(np.mean(inls)))
        res["success_rate"].append(float(np.mean(succ)))
        print(f"L{L}: kpts={np.mean(kps):.0f} good={np.mean(goods):.1f} "
              f"pose_inliers={np.mean(inls):.1f} success={np.mean(succ)*100:.0f}%", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2))
    # plot
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        L = res["levels"]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(L, res["n_good_matches"], "o-", label="SIFT good matches")
        ax[0].plot(L, res["pose_inliers"], "s-", label="pose inliers")
        ax[0].set_xlabel("texture degradation level"); ax[0].set_ylabel("count")
        ax[0].set_title("Classical correspondence collapses as texture vanishes"); ax[0].legend(); ax[0].grid(alpha=.3)
        ax[1].plot(L, [s*100 for s in res["success_rate"]], "^-", color="crimson")
        ax[1].set_xlabel("texture degradation level"); ax[1].set_ylabel("two-view pose success %")
        ax[1].set_title("Classical pose-recovery success rate"); ax[1].grid(alpha=.3); ax[1].set_ylim(-5, 105)
        fig.tight_layout(); fig.savefig(str(Path(args.out).with_suffix(".png")), dpi=120)
        print(f"[classical] 图 → {Path(args.out).with_suffix('.png')}", flush=True)
    except Exception as e:
        print("plot skip:", e)
    print(f"[classical] → {args.out}")


if __name__ == "__main__":
    main()
