#!/usr/bin/env python3
"""简单前景提取（baseline 额外产物）：DBSCAN 聚类后保留最大簇，
去掉 VGGT 重建出的背景平面/漂浮杂点。属朴素启发式，正式的前景/背景
分离留作项目后续"模型/数据改进"阶段。
用法：
  .venv/bin/python src/extract_foreground.py --pcd outputs/dog/pointcloud/points_8v.ply \
      --out outputs/dog/pointcloud/points_8v_fg.ply
"""
import argparse
from pathlib import Path
import numpy as np
import open3d as o3d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcd", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eps_mult", type=float, default=2.5)
    args = ap.parse_args()

    pc = o3d.io.read_point_cloud(args.pcd)
    n0 = len(pc.points)
    d = np.asarray(pc.compute_nearest_neighbor_distance())
    eps = float(np.median(d) * args.eps_mult)
    labels = np.array(pc.cluster_dbscan(eps=eps, min_points=15))
    if labels.max() < 0:
        print("[fg] DBSCAN 未找到簇，原样输出"); o3d.io.write_point_cloud(args.out, pc); return

    # 取点数最多的簇
    best = np.bincount(labels[labels >= 0]).argmax()
    keep = labels == best
    fg = pc.select_by_index(np.where(keep)[0])
    print(f"[fg] eps={eps:.5f}  簇数={labels.max()+1}  "
          f"最大簇 {keep.sum()}/{n0} ({100*keep.sum()/n0:.1f}%)", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(args.out, fg)
    print(f"[fg] 已保存 {args.out}", flush=True)


if __name__ == "__main__":
    main()
