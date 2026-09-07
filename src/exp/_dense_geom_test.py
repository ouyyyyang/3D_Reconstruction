#!/usr/bin/env python3
"""测试：用 Co3D 官方稠密点云(672k) 裁到物体 + Poisson → 实心干净 mesh。"""
import sys, copy
from pathlib import Path
import numpy as np
import open3d as o3d
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "exp"))
from texture_project import render

pcd = o3d.io.read_point_cloud("data/3d_cv/CO3D_DIR/hydrant/411_56064_108483/pointcloud.ply")
print("场景点云:", len(pcd.points), "有法线:", pcd.has_normals())
# 用 TSDF 物体 mesh 的 bbox 裁出物体(同 COLMAP 世界系)
m = o3d.io.read_triangle_mesh("outputs/exp_v2/texture_hyd_d30/mesh_full.ply")
bb = m.get_axis_aligned_bounding_box(); bb.scale(1.15, bb.get_center())
obj = pcd.crop(bb)
print("裁到物体 bbox 后:", len(obj.points), "点")
if len(obj.points) < 5000:
    print("裁出太少→坐标系可能不一致(pointcloud 与 annotation 位姿不同源)。FALLBACK 信号。"); sys.exit(0)
obj, _ = obj.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
# DBSCAN 保留最大簇(去残留背景)
lab = np.array(obj.cluster_dbscan(eps=float(np.linalg.norm(bb.get_extent()))*0.02, min_points=10))
if lab.max() >= 0:
    best = np.bincount(lab[lab >= 0]).argmax()
    obj = obj.select_by_index(np.where(lab == best)[0])
print("最大簇:", len(obj.points), "点")
if not obj.has_normals():
    obj.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=30))
    obj.orient_normals_consistent_tangent_plane(30)
pm, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(obj, depth=9)
dens = np.asarray(dens); pm.remove_vertices_by_mask(dens < np.quantile(dens, 0.05))
pm = pm.crop(bb); pm.compute_vertex_normals()
print("Poisson 实心 mesh:", len(pm.vertices), "顶点", len(pm.triangles), "面")
o3d.io.write_triangle_mesh("outputs/exp_v2/texture_hyd_d30/mesh_dense_poisson.ply", pm)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
b = render(pm, np.full((len(pm.vertices), 3), 0.8), az=90, el=-12)
b2 = render(pm, np.full((len(pm.vertices), 3), 0.8), az=180, el=-12)
fig, ax = plt.subplots(1, 2, figsize=(10, 5))
ax[0].imshow(b); ax[0].axis("off"); ax[1].imshow(b2); ax[1].axis("off")
fig.suptitle(f"dense pointcloud + Poisson: {len(pm.triangles)} faces (two views)")
fig.tight_layout(); fig.savefig("outputs/exp_v2/dense_geom_test.png", dpi=120)
print("→ outputs/exp_v2/dense_geom_test.png + mesh_dense_poisson.ply")
