#!/usr/bin/env python3
"""交互式 3D 预览（可旋转/缩放）。点云或网格都行。
用法：
  .venv/bin/python src/view.py outputs/dog/pointcloud/points_8v.ply [point_size]
操作：左键拖=旋转，滚轮=缩放，右键拖=平移，关窗口=结束。
"""
import sys
import numpy as np
import open3d as o3d


def main():
    if len(sys.argv) < 2:
        print("用法: view.py <ply/obj 路径> [point_size]"); sys.exit(1)
    path = sys.argv[1]
    psize = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0

    m = o3d.io.read_triangle_mesh(path)
    if len(m.triangles) > 0:
        m.compute_vertex_normals()
        geom, kind = m, f"网格 {len(m.vertices)}顶点/{len(m.triangles)}面"
    else:
        geom = o3d.io.read_point_cloud(path)
        kind = f"点云 {len(geom.points)}点"
    print(f"[view] {kind}  ←  {path}", flush=True)

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=f"{path}  ({kind})", width=1280, height=800)
    vis.add_geometry(geom)
    opt = vis.get_render_option()
    opt.point_size = psize                       # 点放大，看着像实体
    opt.background_color = np.array([1, 1, 1])    # 白底
    # 网格默认关光照→平涂真实顶点色（和点云一致）；窗口内按 L 可切换光照
    opt.light_on = False
    vis.run()          # 阻塞，直到关窗口
    vis.destroy_window()


if __name__ == "__main__":
    main()
