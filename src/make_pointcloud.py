#!/usr/bin/env python3
"""阶段1：VGGT 预测 → 融合三维点云（任务书"三维点云"），并按已知相机中心
为每个视角估计+定向法线后融合，存带法线的 .ply（供 Poisson 直接用，避免
Open3D 全局法线定向 segfault）。
用法：
  .venv/bin/python src/make_pointcloud.py --vggt outputs/dog/vggt/pred_4v.npz \
      --out outputs/dog/pointcloud/points_4v.ply --conf_percentile 50
"""
import argparse, sys
from pathlib import Path
import numpy as np

VGGT_REPO = Path(__file__).resolve().parents[1] / "external" / "vggt"
sys.path.insert(0, str(VGGT_REPO))
from vggt.utils.geometry import unproject_depth_map_to_point_map
import open3d as o3d


def cam_center(extr_3x4):
    """VGGT 外参为 OpenCV cam-from-world: x_cam = R x_w + t → 相机中心 C = -Rᵀ t"""
    R = extr_3x4[:3, :3]
    t = extr_3x4[:3, 3]
    return (-R.T @ t).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vggt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf_percentile", type=float, default=50.0)
    ap.add_argument("--voxel_rel", type=float, default=0.0025,
                    help="体素边长 = bbox对角线 * 该比例；<=0 不下采样")
    args = ap.parse_args()

    d = np.load(args.vggt, allow_pickle=True)
    depth = d["depth"]                 # (S,H,W,1)
    conf = d["depth_conf"]             # (S,H,W)
    extr = d["extrinsic"]              # (S,3,4)
    intr = d["intrinsic"]             # (S,3,3)
    imgs = d["images"]                 # (S,3,H,W) 0..1
    S = depth.shape[0]

    # 内部会对每帧自行 squeeze(-1)，传原始 (S,H,W,1)
    pts_world = unproject_depth_map_to_point_map(depth, extr, intr)  # (S,H,W,3)
    thr = np.percentile(conf, args.conf_percentile)
    print(f"[pcd] {S} 视角  conf 分位{args.conf_percentile}→阈值 {thr:.4f}", flush=True)

    merged = o3d.geometry.PointCloud()
    for s in range(S):
        m = (conf[s] > thr) & np.isfinite(pts_world[s]).all(-1) & (depth[s, ..., 0] > 0)
        p = pts_world[s][m].astype(np.float64)
        c = np.clip(np.transpose(imgs[s], (1, 2, 0))[m], 0, 1).astype(np.float64)
        if len(p) < 10:
            print(f"  view{s}: 跳过(有效点过少 {len(p)})", flush=True); continue
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(p)
        pc.colors = o3d.utility.Vector3dVector(c)
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=30))
        pc.orient_normals_towards_camera_location(cam_center(extr[s]))  # 廉价且鲁棒
        merged += pc
        print(f"  view{s}: 保留 {m.sum()} / {m.size}", flush=True)

    print(f"[pcd] 合计 {len(merged.points)} 点", flush=True)
    merged = merged.remove_non_finite_points()

    # 先去离群（VGGT 会重建整个场景，远处背景点会撑大 bbox）
    if len(merged.points) > 50:
        merged, _ = merged.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        print(f"[pcd] 去统计离群后 {len(merged.points)} 点", flush=True)

    if args.voxel_rel > 0 and len(merged.points) > 0:
        P = np.asarray(merged.points)
        # 鲁棒尺度：用 1–99 分位 extent，避免少量远点把体素撑得过大
        lo, hi = np.percentile(P, [1, 99], axis=0)
        diag = float(np.linalg.norm(hi - lo))
        vox = diag * args.voxel_rel
        ds = merged.voxel_down_sample(vox)
        if len(ds.points) >= 30000 or len(ds.points) >= 0.3 * len(merged.points):
            merged = ds
            print(f"[pcd] 体素下采样(边长{vox:.5f}) → {len(merged.points)} 点", flush=True)
        else:
            print(f"[pcd] 体素{vox:.5f}会降至{len(ds.points)}点(过猛)，跳过下采样", flush=True)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(out), merged)
    print(f"[pcd] 已保存 {out}（含法线）", flush=True)


if __name__ == "__main__":
    main()
