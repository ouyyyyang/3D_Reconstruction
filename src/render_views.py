#!/usr/bin/env python3
"""把 mesh/点云渲染成"带光照的真实着色"多视角 PNG（而非顶点散点）。
优先用 Open3D 隐藏窗口离屏渲染；失败则回退 matplotlib 三角面着色（网格抽稀）。
用法：
  .venv/bin/python src/render_views.py --in outputs/dog/mesh_8v/mesh.ply \
      --out outputs/dog/mesh_8v/mesh_render.png --kind mesh
"""
import argparse
from pathlib import Path
import numpy as np


def via_open3d(geom, out, kind):
    import open3d as o3d
    vis = o3d.visualization.Visualizer()
    if not vis.create_window(visible=False, width=1280, height=480):
        raise RuntimeError("create_window 失败")
    if kind == "mesh":
        geom.compute_vertex_normals()
    vis.add_geometry(geom)
    opt = vis.get_render_option()
    opt.background_color = np.array([1, 1, 1])
    opt.light_on = False  # 关光照→平涂真实顶点色
    if kind == "mesh" and not geom.has_vertex_colors():
        opt.mesh_color_option = o3d.visualization.MeshColorOption.Normal
    imgs = []
    ctr = vis.get_view_control()
    for ry in (0.0, 0.6, -1.2):
        ctr.rotate(ry * 600.0, 0.0)
        vis.poll_events(); vis.update_renderer()
        imgs.append(np.asarray(vis.capture_screen_float_buffer(True)))
    vis.destroy_window()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(imgs), figsize=(15, 5))
    for a, im in zip(ax, imgs):
        a.imshow(np.clip(im, 0, 1)); a.axis("off")
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def via_matplotlib(path_in, out, kind):
    import open3d as o3d, matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    if kind == "mesh":
        m = o3d.io.read_triangle_mesh(path_in)
        if len(m.triangles) > 8000:
            m = m.simplify_quadric_decimation(8000)
        m.compute_vertex_normals()
        V = np.asarray(m.vertices); T = np.asarray(m.triangles)
        fig = plt.figure(figsize=(15, 5))
        for i, (az, el) in enumerate([(0, 90), (60, 20), (-120, 20)]):
            ax = fig.add_subplot(1, 3, i + 1, projection="3d")
            pc = Poly3DCollection(V[T], alpha=1.0)
            pc.set_facecolor((0.7, 0.7, 0.72)); pc.set_edgecolor("none")
            ax.add_collection3d(pc)
            mn, mx = V.min(0), V.max(0)
            ax.set_xlim(mn[0], mx[0]); ax.set_ylim(mn[1], mx[1]); ax.set_zlim(mn[2], mx[2])
            ax.view_init(elev=el, azim=az); ax.set_axis_off()
        fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)
    else:
        p = o3d.io.read_point_cloud(path_in)
        V = np.asarray(p.points); C = np.asarray(p.colors)
        fig = plt.figure(figsize=(15, 5))
        for i, (az, el) in enumerate([(0, 90), (60, 20), (-120, 20)]):
            ax = fig.add_subplot(1, 3, i + 1, projection="3d")
            n = min(60000, len(V)); idx = np.random.choice(len(V), n, replace=False)
            ax.scatter(V[idx, 0], V[idx, 1], V[idx, 2], s=0.5,
                       c=np.clip(C[idx], 0, 1) if len(C) else None)
            ax.view_init(elev=el, azim=az); ax.set_axis_off()
        fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", choices=["mesh", "pcd"], default="mesh")
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    try:
        import open3d as o3d
        g = (o3d.io.read_triangle_mesh(args.inp) if args.kind == "mesh"
             else o3d.io.read_point_cloud(args.inp))
        via_open3d(g, args.out, args.kind)
        print(f"[render] Open3D 离屏渲染 OK → {args.out}", flush=True)
    except Exception as e:
        print(f"[render] Open3D 离屏失败({e})，回退 matplotlib 着色", flush=True)
        via_matplotlib(args.inp, args.out, args.kind)
        print(f"[render] matplotlib 着色渲染 OK → {args.out}", flush=True)


if __name__ == "__main__":
    main()
