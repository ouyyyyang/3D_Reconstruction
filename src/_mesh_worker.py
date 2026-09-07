#!/usr/bin/env python3
"""单次网格化尝试（被 make_mesh.py 以子进程调用，隔离 Open3D Poisson 段错误）。
用法： _mesh_worker.py <pcd_ply> <out_ply> <method> <param> <max_points>
  method=poisson param=depth(int)  |  method=bpa param=radius_mult(float)
成功 exit 0 并写 out_ply；失败/段错误 → 非 0 退出码（编排器据此降配重试）。
"""
import sys
import numpy as np
import open3d as o3d


def main():
    pcd_p, out_p, method, param, maxpts = sys.argv[1:6]
    maxpts = int(maxpts)
    pc = o3d.io.read_point_cloud(pcd_p)
    if len(pc.points) == 0:
        print("worker: 空点云"); sys.exit(2)
    pc, _ = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    # 控制点数（点越少 Poisson 越稳）
    if len(pc.points) > maxpts:
        every = int(np.ceil(len(pc.points) / maxpts))
        pc = pc.uniform_down_sample(every)
    print(f"worker: {method} param={param} 点数={len(pc.points)}", flush=True)
    if not pc.has_normals():
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=30))

    if method == "poisson":
        mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pc, depth=int(param), n_threads=1)
        dens = np.asarray(dens)
        if len(dens):
            mesh.remove_vertices_by_mask(dens < np.quantile(dens, 0.03))
    elif method == "bpa":
        d = pc.compute_nearest_neighbor_distance()
        r = float(param) * float(np.mean(d))
        mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
            pc, o3d.utility.DoubleVector([r, r * 2, r * 4]))
    else:
        print(f"worker: 未知 method {method}"); sys.exit(2)

    mesh.compute_vertex_normals()
    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        print("worker: 空网格"); sys.exit(3)
    o3d.io.write_triangle_mesh(out_p, mesh)
    print(f"worker: OK {len(mesh.vertices)}v/{len(mesh.triangles)}f → {out_p}", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
