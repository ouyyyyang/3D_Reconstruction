#!/usr/bin/env python3
"""Milestone 1：多视角纹理投影 + 纹理空洞构造（Route B 纹理补全的基础）。
- VGGT(几何) 从 N 视角重建 → TSDF mesh（顶点）。
- 把输入照片颜色按"可见性(光线遮挡测试)+最正视"投到每个顶点：
    · 用"全部视角"上色 = 完整纹理(当作 GT 外观参考)；
    · 只用"部分视角(held-in)"上色 = 制造纹理空洞(其余几何在场但无色=灰洞) → 这就是"纹理缺失"。
- 渲染对比图：GT纹理 | 缺纹理(带洞) | 空洞高亮。后续用 diffusion 把洞补上。

用法: python texture_project.py --cat teddybear --geo_views 8 --hold_frac 0.5 --out outputs/exp_v2/texture
"""
import argparse, sys, copy
from pathlib import Path
import numpy as np
import torch
import open3d as o3d
import robustness_common as rc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "external" / "vggt"))
sys.path.insert(0, str(ROOT / "src" / "train"))


@torch.no_grad()
def reconstruct(cat, n_views, res, seed=0, geo_source="gt"):
    """重建几何 + 返回各视角(图/外参/内参/深度)。
    geo_source='gt' 用 Co3D 真值深度+位姿(干净,可多视角); 'vggt' 用 VGGT 预测(Mac 上较碎)。"""
    from co3d_data import Co3dSeqs
    import random
    ds = Co3dSeqs("data/3d_cv/CO3D_DIR", "data/3d_cv/CO3D_ANNO_3cat", split="train", res=res)
    seqs = [s for s in ds.seqs if s[0] == cat] or ds.seqs
    ds.seqs = [seqs[0]]
    b = ds.sample(n_views, rng=random.Random(seed))
    images = b["images"].numpy()                        # (N,3,R,R) 0..1
    intr = b["intrinsic"][0].numpy()                    # (N,3,3)
    extr = b["extrinsic"][0].numpy()[:, :3, :4]         # (N,3,4) world->cam(OpenCV)
    if geo_source == "gt":
        depth = b["gt_depth"][0].numpy().astype(np.float32)        # (N,R,R,1) Co3D 真值
        mask = b["mask"][0].numpy()                                # (N,R,R) 物体+可靠深度
        depth[~mask.astype(bool)] = 0                              # 掩成前景物体
        conf = np.ones(depth.shape[:3], np.float32)
        mesh = tsdf_mesh(depth, conf, extr, intr, images, cthr=-1.0, trunc_pct=99, vox_div=420)
    else:
        imgs = b["images"].to(rc.DEV); model = rc.load_wrapper(adapter_pt=None)
        with model.vggt.disable_adapter():
            pr = model(imgs)
        depth = pr["depth"][0].cpu().numpy(); conf = pr["depth_conf"][0].cpu().numpy()
        extr = pr["extrinsic"][0].cpu().numpy(); intr = pr["intrinsic"][0].cpu().numpy()
        mesh = tsdf_mesh(depth, conf, extr, intr, images)
    return mesh, dict(depth=depth, extr=extr, intr=intr, images=images, conf=conf, seq=b["seq"])


def tsdf_mesh(depth, conf, extr, intr, images, conf_pct=50, trunc_pct=92, vox_div=350, cthr=None):
    d = depth[..., 0].astype(np.float32); S, H, W = d.shape
    if cthr is None:
        cthr = np.percentile(conf, conf_pct)
    valid = d[(conf > cthr) & (d > 0)]
    dtrunc = float(np.percentile(valid, trunc_pct)); vox = dtrunc / vox_div
    vol = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=vox, sdf_trunc=5 * vox,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    for s in range(S):
        col = (np.clip(np.transpose(images[s], (1, 2, 0)), 0, 1) * 255).astype(np.uint8)
        dep = d[s].copy(); dep[(conf[s] <= cthr) | (dep <= 0) | (dep > dtrunc)] = 0
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(col)),
            o3d.geometry.Image(np.ascontiguousarray(dep)), depth_scale=1.0,
            depth_trunc=dtrunc, convert_rgb_to_intensity=False)
        K = intr[s]
        cam = o3d.camera.PinholeCameraIntrinsic(W, H, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
        T = np.eye(4); T[:3, :4] = extr[s]
        vol.integrate(rgbd, cam, T)
    mesh = vol.extract_triangle_mesh()
    # 清理：去退化/小连通块 + Taubin 平滑（让渲染干净些）
    mesh.remove_degenerate_triangles(); mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices(); mesh.remove_unreferenced_vertices()
    try:
        ids, cnt, _ = mesh.cluster_connected_triangles()
        ids = np.asarray(ids); cnt = np.asarray(cnt)
        if len(cnt) > 1:
            keep = np.where(cnt > max(2000, 0.1 * cnt.max()))[0]
            mesh.remove_triangles_by_mask(~np.isin(ids, keep))
            mesh.remove_unreferenced_vertices()
    except Exception as e:
        print("[tex] 连通块清理跳过:", e, flush=True)
    mesh = mesh.filter_smooth_taubin(number_of_iterations=12)
    mesh.compute_vertex_normals()
    return mesh


def recolor(mesh, views, use_idx):
    """按可见性(raycast 遮挡) + 最正视，用 use_idx 这些视角给每个顶点上色。
    返回 (colors Nx3, has_color N bool)。"""
    V = np.asarray(mesh.vertices); Nrm = np.asarray(mesh.vertex_normals)
    n = len(V)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    best_score = np.full(n, -1e9); colors = np.full((n, 3), 0.5); has = np.zeros(n, bool)
    depth = views["depth"]; extr = views["extr"]; intr = views["intr"]; images = views["images"]
    R = images.shape[-1]
    for s in use_idx:
        Rt = extr[s][:3, :3]; t = extr[s][:3, 3]; K = intr[s]
        C = -Rt.T @ t                                   # 相机中心
        Xc = (Rt @ V.T).T + t                           # 顶点到相机系
        z = Xc[:, 2]
        front = z > 1e-4
        u = K[0, 0] * Xc[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
        v = K[1, 1] * Xc[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
        inb = (u >= 0) & (u < R - 1) & (v >= 0) & (v < R - 1) & front
        # 遮挡测试：从相机中心射向顶点，命中距离≈到顶点距离才算可见
        dirs = V - C[None]; dist = np.linalg.norm(dirs, axis=1) + 1e-9
        dirs = dirs / dist[:, None]
        rays = np.concatenate([np.repeat(C[None], n, 0), dirs], axis=1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        visible = inb & (np.abs(hit - dist) < 0.02 * dist)
        # 评分=正视程度(法线朝向相机)
        vdir = (C[None] - V); vdir = vdir / (np.linalg.norm(vdir, axis=1, keepdims=True) + 1e-9)
        score = (Nrm * vdir).sum(1)
        take = visible & (score > best_score)
        if take.any():
            ui = np.clip(u[take].astype(int), 0, R - 1); vi = np.clip(v[take].astype(int), 0, R - 1)
            img = np.transpose(images[s], (1, 2, 0))    # R,R,3
            colors[take] = img[vi, ui]; best_score[take] = score[take]; has[take] = True
    return np.clip(colors, 0, 1), has


def render(mesh, colors, az=25, el=-20, hole_mask=None, hole_color=(0.55, 0.55, 0.58)):
    m = copy.deepcopy(mesh)
    c = colors.copy()
    if hole_mask is not None:
        c[~hole_mask] = hole_color                       # 洞涂灰
    m.vertex_colors = o3d.utility.Vector3dVector(c)
    m.translate(-m.get_center())
    vis = o3d.visualization.Visualizer(); vis.create_window(visible=False, width=560, height=560)
    vis.add_geometry(m)
    ro = vis.get_render_option(); ro.background_color = np.array([1, 1, 1]); ro.light_on = False
    vis.get_view_control().rotate(az * 5, el * 5)
    vis.poll_events(); vis.update_renderer()
    img = np.asarray(vis.capture_screen_float_buffer(True)); vis.destroy_window()
    return np.clip(img, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat", default="teddybear")
    ap.add_argument("--geo_source", choices=["gt", "vggt"], default="gt")
    ap.add_argument("--geo_views", type=int, default=16)
    ap.add_argument("--hold_frac", type=float, default=0.5, help="留作'未观测'的视角比例(制造纹理洞)")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--out", default="outputs/exp_v2/texture")
    args = ap.parse_args()
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    print(f"[tex] 重建 {args.cat} ({args.geo_views} 视角, res={args.res}, 几何={args.geo_source})...", flush=True)
    mesh, views = reconstruct(args.cat, args.geo_views, args.res, geo_source=args.geo_source)
    print(f"[tex] mesh: {len(mesh.vertices)} 顶点 {len(mesh.triangles)} 面 seq={views['seq']}", flush=True)

    N = views["images"].shape[0]
    all_idx = list(range(N))
    # 按相机环绕方位角排序，held-in 取连续一段弧(一侧)，held-out 是对侧 → 制造"未观测的另一面"=连片纹理洞
    extr = views["extr"]
    centers = np.array([-(extr[i][:3, :3].T @ extr[i][:3, 3]) for i in range(N)])
    c0 = centers.mean(0); Xc = centers - c0
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)      # 轨道平面 = 前两主成分
    proj = Xc @ vt[:2].T
    az = np.arctan2(proj[:, 1], proj[:, 0])
    order = list(np.argsort(az))
    k = max(1, int(round(N * (1 - args.hold_frac))))
    held_in = sorted(order[:k]); held_out = sorted(order[k:])
    print(f"[tex] 上色: 全部{all_idx} | held-in(用于上色){held_in} | held-out(制造洞){held_out}", flush=True)

    col_full, has_full = recolor(mesh, views, all_idx)         # 完整纹理(GT外观)
    col_part, has_part = recolor(mesh, views, held_in)         # 缺纹理(带洞)
    holes = has_full & (~has_part)                              # 有几何、全量能上色、但held-in上不了 = 洞
    print(f"[tex] 顶点: 全量上色 {has_full.sum()} | held-in上色 {has_part.sum()} | 纹理洞 {holes.sum()} "
          f"({100*holes.sum()/max(has_full.sum(),1):.1f}%)", flush=True)

    img_full = render(mesh, col_full)
    img_holes = render(mesh, col_part, hole_mask=has_part)      # 洞涂灰
    img_hl = render(mesh, np.where(holes[:, None], [[1, 0, 0]], col_part))  # 洞高亮红

    fig, ax = plt.subplots(1, 3, figsize=(15, 5.2))
    for a, im, t in zip(ax, [img_full, img_holes, img_hl],
                        ["① 完整纹理(全部视角上色)=GT外观", "② 缺纹理(部分视角)→灰洞=纹理缺失", "③ 纹理洞位置(红)"]):
        a.imshow(im); a.axis("off"); a.set_title(t, fontsize=12)
    fig.suptitle(f"纹理缺失构造：{args.cat} 几何在、但部分表面无色(灰洞) → 待 diffusion 补全", fontsize=13)
    fig.tight_layout(); fig.savefig(out / "texture_holes.png", dpi=120); plt.close(fig)

    o3d.io.write_triangle_mesh(str(out / "mesh_full.ply"),
                               _colored(mesh, col_full))
    o3d.io.write_triangle_mesh(str(out / "mesh_holes.ply"),
                               _colored(mesh, np.where(has_part[:, None], col_part, 0.5)))
    np.savez(out / "tex_state.npz", col_full=col_full, col_part=col_part,
             has_full=has_full, has_part=has_part, holes=holes,
             held_in=np.array(held_in), held_out=np.array(held_out),
             **{k: views[k] for k in ["depth", "extr", "intr", "images"]})
    print(f"[tex] → {out}/texture_holes.png  +  mesh_full.ply / mesh_holes.ply / tex_state.npz", flush=True)


def _colored(mesh, colors):
    m = copy.deepcopy(mesh); m.vertex_colors = o3d.utility.Vector3dVector(np.clip(colors, 0, 1)); return m


if __name__ == "__main__":
    main()
