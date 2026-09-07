#!/usr/bin/env python3
"""几何量化评测：把重建结果对齐到 Dog 真值 mesh，算 Chamfer / Accuracy /
Completeness / F-score / 法线一致性。

VGGT 输出无尺度、任意朝向、还混背景，故评测前做：
  ① 前景隔离（RANSAC 去最大平面 + 保留最大 DBSCAN 簇）
  ② 各自归一化（去质心 + 按到质心中位距离缩放）→ 消尺度
  ③ 全局配准(FPFH+RANSAC) + ICP 精配（含多次随机初始）
指标在归一化公共坐标系下计算，F-score 阈值用 GT 尺度的百分比，尺度无关、可比。

用法：
  .venv/bin/python src/eval_geometry.py \
      --pred outputs/dog/mesh_4v_tsdf/mesh.ply \
      --gt data/dog/data_image/dog_ground-truth/dog_ground-truth.ply \
      --out_dir outputs/dog/eval/mesh_4v_tsdf
"""
import argparse, copy, json
from pathlib import Path
import numpy as np
import open3d as o3d

N = 120000  # 采样点数


def load_as_pcd(path, n):
    m = o3d.io.read_triangle_mesh(path)
    if len(m.triangles) > 0:
        m.compute_vertex_normals()
        return m.sample_points_uniformly(number_of_points=n)
    p = o3d.io.read_point_cloud(path)
    if len(p.points) > n:
        p = p.farthest_point_down_sample(n) if hasattr(p, "farthest_point_down_sample") \
            else p.uniform_down_sample(max(1, len(p.points) // n))
    return p


def isolate_foreground(pcd):
    """去主背景平面 + 保留最大 DBSCAN 簇；若过度塌缩则回退原始（宁可评测整体）。"""
    n0 = len(pcd.points)
    p = copy.deepcopy(pcd)
    diag = float(np.linalg.norm(p.get_axis_aligned_bounding_box().get_extent())) + 1e-9

    # 条件性去平面：仅当平面占比 8%~60% 才认定为背景并移除
    if n0 > 3000:
        try:
            _, inl = p.segment_plane(distance_threshold=diag * 0.012,
                                     ransac_n=3, num_iterations=400)
            if 0.08 * n0 < len(inl) < 0.60 * n0:
                p = p.select_by_index(inl, invert=True)
        except Exception:
            pass

    # DBSCAN：eps 用 bbox 对角线的比例（不要用 median-NN，采样网格会过小）
    if len(p.points) > 200:
        eps = diag * 0.02
        lab = np.array(p.cluster_dbscan(eps=eps, min_points=10))
        if lab.max() >= 0:
            best = np.bincount(lab[lab >= 0]).argmax()
            cand = p.select_by_index(np.where(lab == best)[0])
            if len(cand.points) >= max(2000, 0.05 * n0):
                p = cand  # 仅当主簇够大才采纳

    if len(p.points) < max(2000, 0.05 * n0):
        print(f"[eval] 前景隔离塌缩({len(p.points)})，回退原始点云", flush=True)
        return copy.deepcopy(pcd)
    return p


def _median_radius(pcd):
    pts = np.asarray(pcd.points)
    c = pts.mean(0)
    return float(np.median(np.linalg.norm(pts - c, axis=1)) + 1e-9)


def normalize(pcd):
    """各自按自身中位半径归一 → 去掉尺度（相似口径，测形状）。"""
    p = copy.deepcopy(pcd)
    p.translate(-p.get_center())
    p.scale(1.0 / _median_radius(p), center=(0, 0, 0))
    return p


def normalize_common(gt, pred):
    """都按 GT 中位半径归一（同一标尺）→ pred 保留相对 GT 的尺度误差（刚体口径）。
    返回 (gt_n, pred_n, scale_factor)；scale_factor=pred半径/GT半径，≈1 即尺度正确。"""
    g = copy.deepcopy(gt); p = copy.deepcopy(pred)
    g.translate(-g.get_center()); p.translate(-p.get_center())
    rg = _median_radius(g); rp = _median_radius(p)
    g.scale(1.0 / rg, center=(0, 0, 0))
    p.scale(1.0 / rg, center=(0, 0, 0))      # 关键：pred 也用 GT 标尺
    return g, p, rp / rg


def global_then_icp(src, tgt):
    """归一化后 FPFH+RANSAC 求粗位姿，再 ICP 精配；多初始取最优。"""
    vox = 0.03
    s = src.voxel_down_sample(vox); t = tgt.voxel_down_sample(vox)
    for q in (s, t):
        q.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=vox * 3, max_nn=30))
    fs = o3d.pipelines.registration.compute_fpfh_feature(
        s, o3d.geometry.KDTreeSearchParamHybrid(radius=vox * 5, max_nn=100))
    ft = o3d.pipelines.registration.compute_fpfh_feature(
        t, o3d.geometry.KDTreeSearchParamHybrid(radius=vox * 5, max_nn=100))
    est = o3d.pipelines.registration.TransformationEstimationPointToPoint()
    best, best_fit = np.eye(4), -1.0

    # ① FPFH + RANSAC 多次
    for _ in range(4):
        try:
            r = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
                s, t, fs, ft, True, vox * 1.5,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(False), 3,
                [o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                 o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(vox * 1.5)],
                o3d.pipelines.registration.RANSACConvergenceCriteria(200000, 0.999))
            ic = o3d.pipelines.registration.registration_icp(src, tgt, vox * 2,
                                                             r.transformation, est)
            if ic.fitness > best_fit:
                best_fit, best = ic.fitness, ic.transformation
        except Exception:
            pass

    # ② 多旋转初始 + ICP（FPFH 在噪声数据上常不稳，做兜底）
    def Rz(a):
        c, sn = np.cos(a), np.sin(a)
        T = np.eye(4); T[:3, :3] = [[c, -sn, 0], [sn, c, 0], [0, 0, 1]]; return T
    def Rx(a):
        c, sn = np.cos(a), np.sin(a)
        T = np.eye(4); T[:3, :3] = [[1, 0, 0], [0, c, -sn], [0, sn, c]]; return T
    inits = []
    for az in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        for fx in (0.0, np.pi):
            inits.append(Rz(az) @ Rx(fx))
    for T0 in inits:
        try:
            ic = o3d.pipelines.registration.registration_icp(src, tgt, vox * 2, T0, est)
            if ic.fitness > best_fit:
                best_fit, best = ic.fitness, ic.transformation
        except Exception:
            pass
    return best, best_fit


def metrics(pred, gt, taus):
    d_pg = np.asarray(pred.compute_point_cloud_distance(gt))   # 精度: pred→gt
    d_gp = np.asarray(gt.compute_point_cloud_distance(pred))   # 完整: gt→pred
    out = {
        "accuracy_mean": float(d_pg.mean()),
        "completeness_mean": float(d_gp.mean()),
        "chamfer_L1": float(d_pg.mean() + d_gp.mean()),
    }
    for tau in taus:
        P = float((d_pg < tau).mean()); R = float((d_gp < tau).mean())
        F = 2 * P * R / (P + R) if (P + R) > 0 else 0.0
        out[f"F@{tau:g}"] = round(F, 4)
        out[f"precision@{tau:g}"] = round(P, 4)
        out[f"recall@{tau:g}"] = round(R, 4)
    return out, d_pg, d_gp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--align", choices=["similarity", "rigid", "both"],
                    default="both",
                    help="similarity=去尺度测形状; rigid=同标尺含尺度误差(测尺度模糊)")
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    gt_raw = load_as_pcd(args.gt, N)
    pr_raw = load_as_pcd(args.pred, N)
    print(f"[eval] GT {len(gt_raw.points)} 点 | Pred {len(pr_raw.points)} 点", flush=True)
    pr_fg = isolate_foreground(pr_raw)
    print(f"[eval] 前景隔离: Pred {len(pr_raw.points)} → {len(pr_fg.points)}", flush=True)

    taus = [0.02, 0.05, 0.1]   # GT 中位半径=1 下的阈值
    M = {}
    viz = None

    if args.align in ("similarity", "both"):
        g = normalize(gt_raw); p = normalize(pr_fg)
        T, fit = global_then_icp(p, g); p.transform(T)
        mm, _, _ = metrics(p, g, taus)
        for k, v in mm.items():
            M[f"sim_{k}"] = v
        M["sim_registration_fitness"] = round(float(fit), 4)
        print(f"[eval] similarity 配准 fitness={fit:.4f} (形状,去尺度)", flush=True)
        viz = (p, g)

    if args.align in ("rigid", "both"):
        g2, p2, sf = normalize_common(gt_raw, pr_fg)
        T2, fit2 = global_then_icp(p2, g2); p2.transform(T2)
        mm2, _, _ = metrics(p2, g2, taus)
        for k, v in mm2.items():
            M[f"rigid_{k}"] = v
        M["rigid_registration_fitness"] = round(float(fit2), 4)
        M["scale_factor"] = round(float(sf), 4)
        M["scale_err_abs_log"] = round(float(abs(np.log(max(sf, 1e-9)))), 4)
        print(f"[eval] rigid 配准 fitness={fit2:.4f}  "
              f"scale_factor={sf:.4f}  scale_err|log|="
              f"{M['scale_err_abs_log']:.4f} (尺度模糊指标)", flush=True)
        if viz is None:
            viz = (p2, g2)

    M["note"] = ("sim_*=去尺度(测形状,尺度无关); rigid_*=同 GT 标尺(含尺度误差); "
                 "scale_factor≈1 表示尺度正确, 偏离越多尺度模糊越重; "
                 "rigid 与 sim 的 Chamfer 差距=尺度模糊贡献。pred 已前景隔离。")
    print("[eval] === 指标 ===", flush=True)
    for k, v in M.items():
        print(f"  {k}: {v}", flush=True)
    (out / "metrics.json").write_text(json.dumps(M, ensure_ascii=False, indent=2))
    p, g = viz

    # 对齐可视化(pred 橙, GT 蓝)
    pv = copy.deepcopy(p); pv.paint_uniform_color([0.95, 0.5, 0.15])
    gv = copy.deepcopy(g); gv.paint_uniform_color([0.15, 0.4, 0.9])
    vis = o3d.visualization.Visualizer(); vis.create_window(visible=False, width=1200, height=480)
    vis.add_geometry(pv); vis.add_geometry(gv)
    ro = vis.get_render_option(); ro.background_color = np.array([1, 1, 1]); ro.point_size = 2.0
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ims = []
    for _ in range(3):
        vis.get_view_control().rotate(380, 0.0)
        vis.poll_events(); vis.update_renderer()
        ims.append(np.asarray(vis.capture_screen_float_buffer(True)))
    vis.destroy_window()
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    for a, im in zip(ax, ims):
        a.imshow(np.clip(im, 0, 1)); a.axis("off")
    ax[1].set_title("orange=pred(aligned)  blue=GT")
    fig.tight_layout(); fig.savefig(out / "alignment.png", dpi=120); plt.close(fig)
    print(f"[eval] 指标 → {out}/metrics.json  对齐图 → {out}/alignment.png", flush=True)


if __name__ == "__main__":
    main()
