#!/usr/bin/env python3
"""测试：把带洞的 TSDF 物体 mesh 用 Poisson 重建成实心水密表面(填几何洞→渲染更干净)。"""
import sys, copy
from pathlib import Path
import numpy as np
import open3d as o3d
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "exp"))
from texture_project import render

m = o3d.io.read_triangle_mesh("outputs/exp_v2/texture_hyd_d30/mesh_full.ply")
m.compute_vertex_normals()
print("原 TSDF mesh:", len(m.vertices), "顶点", len(m.triangles), "面")

# 取顶点为点云 + 法线 → Poisson
pcd = o3d.geometry.PointCloud()
pcd.points = m.vertices; pcd.normals = m.vertex_normals; pcd.colors = m.vertex_colors
pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
try:
    pm, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=9)
    dens = np.asarray(dens)
    pm.remove_vertices_by_mask(dens < np.quantile(dens, 0.06))   # 去低密度外扩
    # 裁到原物体 bbox(去 Poisson 远处膨胀)
    bb = pcd.get_axis_aligned_bounding_box(); bb.scale(1.1, bb.get_center())
    pm = pm.crop(bb)
    pm.compute_vertex_normals()
    print("Poisson mesh:", len(pm.vertices), "顶点", len(pm.triangles), "面")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cols_t = np.asarray(m.vertex_colors)
    cols_p = np.full((len(pm.vertices), 3), 0.8)
    a = render(m, cols_t, az=90, el=-12)
    b = render(pm, cols_p, az=90, el=-12)
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(a); ax[0].axis("off"); ax[0].set_title(f"TSDF (带洞) {len(m.triangles)}面")
    ax[1].imshow(b); ax[1].axis("off"); ax[1].set_title(f"Poisson (实心) {len(pm.triangles)}面")
    fig.tight_layout(); fig.savefig("outputs/exp_v2/poisson_test.png", dpi=120)
    o3d.io.write_triangle_mesh("outputs/exp_v2/texture_hyd_d30/mesh_poisson.ply", pm)
    print("→ outputs/exp_v2/poisson_test.png + mesh_poisson.ply")
except Exception as e:
    print("Poisson 失败:", e)
