#!/usr/bin/env python3
"""直观 3D 对比：把 Dog 真正重建成点云并渲染成图。
两行(干净L0 / 纹理抹平L4 输入) × 三列(GT真值 | baselineVGGT | M3)。
点云按法线打光渲染成"黏土雕塑"样子，最像三维重建该有的样子。
用法: python viz_3d_compare.py --out outputs/exp_v2/recon_3d_compare.png --res 518 --views 6
"""
import argparse, copy, sys
from pathlib import Path
import numpy as np
import torch
import open3d as o3d
import robustness_common as rc
from texture_degrade import degrade

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "external" / "vggt"))
from vggt.utils.geometry import unproject_depth_map_to_point_map

GT_PLY = str(ROOT / "data/dog/data_image/dog_ground-truth/dog_ground-truth.ply")


@torch.no_grad()
def reconstruct(model, use_adapter, level, res, n_views):
    imgs, _ = rc.dog_images(n_views, res)
    imgs = degrade(imgs.to(rc.DEV), level)
    if use_adapter:
        pr = model(imgs)
    else:
        with model.vggt.disable_adapter():
            pr = model(imgs)
    depth = pr["depth"][0].cpu().numpy()                 # (S,H,W,1)
    conf = pr["depth_conf"][0].cpu().numpy()             # (S,H,W)
    extr = pr["extrinsic"][0].cpu().numpy()              # (S,3,4)
    intr = pr["intrinsic"][0].cpu().numpy()              # (S,3,3)
    pts = unproject_depth_map_to_point_map(depth, extr, intr)   # (S,H,W,3)
    thr = np.percentile(conf, 55)
    P, C = [], []
    img_np = imgs.cpu().numpy()                          # (S,3,H,W)
    for s in range(depth.shape[0]):
        m = (conf[s] > thr) & np.isfinite(pts[s]).all(-1) & (depth[s, ..., 0] > 0)
        P.append(pts[s][m]); C.append(np.transpose(img_np[s], (1, 2, 0))[m])
    P = np.concatenate(P); C = np.clip(np.concatenate(C), 0, 1)
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(P.astype(np.float64))
    pc, _ = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    return isolate_fg(pc)


def isolate_fg(pcd):
    """去主背景平面 + 保留最大簇（与 eval_geometry 同思路）。"""
    n0 = len(pcd.points)
    if n0 < 200:
        return pcd
    p = copy.deepcopy(pcd)
    diag = float(np.linalg.norm(p.get_axis_aligned_bounding_box().get_extent())) + 1e-9
    try:
        _, inl = p.segment_plane(distance_threshold=diag * 0.012, ransac_n=3, num_iterations=400)
        if 0.08 * n0 < len(inl) < 0.6 * n0:
            p = p.select_by_index(inl, invert=True)
    except Exception:
        pass
    try:
        lab = np.array(p.cluster_dbscan(eps=diag * 0.02, min_points=10))
        if lab.max() >= 0:
            best = np.bincount(lab[lab >= 0]).argmax()
            cand = p.select_by_index(np.where(lab == best)[0])
            if len(cand.points) >= max(1500, 0.05 * n0):
                p = cand
    except Exception:
        pass
    return p if len(p.points) >= max(1500, 0.05 * n0) else pcd


def render(geom, is_mesh=False, az=30.0, el=-25.0):
    g = copy.deepcopy(geom)
    g.translate(-g.get_center())
    if is_mesh:
        g.compute_vertex_normals()
        g.paint_uniform_color([0.78, 0.78, 0.82])
    else:
        g.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=30))
        g.paint_uniform_color([0.80, 0.80, 0.84])
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=560, height=560)
    vis.add_geometry(g)
    ro = vis.get_render_option()
    ro.background_color = np.array([1, 1, 1]); ro.point_size = 3.2; ro.light_on = True
    vc = vis.get_view_control()
    vc.rotate(az * 5.0, el * 5.0)     # Open3D rotate 单位≈像素
    vis.poll_events(); vis.update_renderer()
    img = np.asarray(vis.capture_screen_float_buffer(True))
    vis.destroy_window()
    return np.clip(img, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/exp_v2/recon_3d_compare.png")
    ap.add_argument("--res", type=int, default=518)
    ap.add_argument("--views", type=int, default=6)
    args = ap.parse_args()
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    model = rc.load_wrapper(adapter_pt="outputs/exp_v2/m3/adapter_last.pt")
    print("[3d] 读 GT mesh...", flush=True)
    gt = o3d.io.read_triangle_mesh(GT_PLY)
    gt_img = render(gt, is_mesh=True)

    panels = {}
    for level, tag in [(0, "L0 干净输入"), (4, "L4 纹理抹平")]:
        print(f"[3d] 重建 baselineVGGT {tag}...", flush=True)
        panels[("base", level)] = render(reconstruct(model, False, level, args.res, args.views))
        print(f"[3d] 重建 M3 {tag}...", flush=True)
        panels[("m3", level)] = render(reconstruct(model, True, level, args.res, args.views))

    fig, ax = plt.subplots(2, 3, figsize=(13, 9))
    rows = [(0, "输入=干净图(L0)"), (4, "输入=纹理抹平图(L4)")]
    cols = ["GT 真值(标准答案)", "baselineVGGT 重建", "M3 重建"]
    for r, (lv, rname) in enumerate(rows):
        ax[r, 0].imshow(gt_img);
        ax[r, 1].imshow(panels[("base", lv)])
        ax[r, 2].imshow(panels[("m3", lv)])
        for c in range(3):
            ax[r, c].axis("off")
            if r == 0:
                ax[r, c].set_title(cols[c], fontsize=13)
        ax[r, 0].set_ylabel(rname, fontsize=12)
    fig.suptitle("Dog 三维重建点云：GT真值 vs baselineVGGT vs M3（上=干净输入，下=纹理抹平输入）", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120); plt.close(fig)
    print(f"[3d] → {args.out}", flush=True)


if __name__ == "__main__":
    main()
