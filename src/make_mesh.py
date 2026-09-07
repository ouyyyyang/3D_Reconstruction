#!/usr/bin/env python3
"""阶段1：点云 → 三维网格模型（任务书"重建模型"）。
Open3D Poisson 在 Apple Silicon 偶发段错误，故用子进程逐级降配重试
（Poisson depth 8→7→6，点数递减；全失败回退 Ball-Pivoting；再不行仅出点云）。
预览用 matplotlib（无 OpenGL）。
用法：
  .venv/bin/python src/make_mesh.py --pcd outputs/dog/pointcloud/points_4v.ply \
      --out_dir outputs/dog/mesh_4v
"""
import argparse, subprocess, sys
from pathlib import Path
import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORKER = Path(__file__).resolve().parent / "_mesh_worker.py"
ATTEMPTS = [  # (method, param, max_points) 由稳到更稳
    ("poisson", "8", 150000),
    ("poisson", "8", 80000),
    ("poisson", "7", 80000),
    ("poisson", "6", 60000),
    ("bpa", "1.5", 60000),
]


def save_preview(xyz, colors, path, title):
    if xyz is None or len(xyz) == 0:
        return
    fig = plt.figure(figsize=(12, 4))
    for i, (az, el) in enumerate([(0, 90), (60, 20), (-120, 20)]):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        n = min(40000, len(xyz))
        idx = (np.random.choice(len(xyz), n, replace=False)
               if len(xyz) > n else np.arange(len(xyz)))
        cc = np.clip(colors[idx], 0, 1) if colors is not None and len(colors) else None
        ax.scatter(xyz[idx, 0], xyz[idx, 1], xyz[idx, 2], s=0.5, c=cc)
        ax.view_init(elev=el, azim=az); ax.set_title(f"{title} v{i}")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcd", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    mesh_ply = out / "mesh.ply"

    pc = o3d.io.read_point_cloud(args.pcd)
    print(f"[mesh] 读入点云 {len(pc.points)} 点  法线={pc.has_normals()}", flush=True)
    save_preview(np.asarray(pc.points),
                 np.asarray(pc.colors) if pc.has_colors() else None,
                 out / "pointcloud_preview.png", "pcd")

    ok = False
    for method, param, mp in ATTEMPTS:
        print(f"[mesh] 尝试 {method} param={param} maxpts={mp} ...", flush=True)
        r = subprocess.run([sys.executable, str(WORKER), args.pcd, str(mesh_ply),
                            method, param, str(mp)], capture_output=True, text=True)
        print("   " + (r.stdout or "").strip().replace("\n", "\n   "))
        if r.returncode == 0 and mesh_ply.exists():
            ok = True
            print(f"[mesh] ✅ 成功: {method} param={param}", flush=True)
            break
        print(f"[mesh] ✗ 失败(exit={r.returncode}; 段错误=139)，降配重试", flush=True)

    if not ok:
        print("[mesh] ⚠ 所有网格化尝试失败 → 仅交付点云(任务书'三维点云'仍满足)", flush=True)
        return

    m = o3d.io.read_triangle_mesh(str(mesh_ply))
    m.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(out / "mesh.obj"), m)
    save_preview(np.asarray(m.vertices),
                 np.asarray(m.vertex_colors) if m.has_vertex_colors() else None,
                 out / "mesh_preview.png", "mesh")
    ext = m.get_axis_aligned_bounding_box().get_extent()
    print(f"[mesh] {len(m.vertices)}v/{len(m.triangles)}f  bbox={np.round(ext,4)}", flush=True)
    print(f"[mesh] 已保存 {mesh_ply} / mesh.obj / 预览图", flush=True)


if __name__ == "__main__":
    main()
