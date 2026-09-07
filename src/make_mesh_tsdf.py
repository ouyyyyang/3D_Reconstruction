#!/usr/bin/env python3
"""阶段1（改进）：用 VGGT 的 深度图+相机位姿 做 TSDF 体素积分 → 网格。
相比"点云 Poisson"，TSDF 尊重相机几何；置信度掩码 + depth_trunc 顺手切掉远背景。
用法：
  .venv/bin/python src/make_mesh_tsdf.py --vggt outputs/dog/vggt/pred_4v.npz \
      --out_dir outputs/dog/mesh_4v_tsdf --conf_percentile 50 --depth_trunc_pct 90
"""
import argparse
from pathlib import Path
import numpy as np
import open3d as o3d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vggt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--conf_percentile", type=float, default=50.0)
    ap.add_argument("--depth_trunc_pct", type=float, default=90.0,
                    help="深度截断分位：超过该分位的远点(多为背景)不积分")
    ap.add_argument("--voxel_div", type=float, default=400.0,
                    help="voxel_length = depth_trunc / voxel_div，越大越精细")
    args = ap.parse_args()

    d = np.load(args.vggt, allow_pickle=True)
    depth = d["depth"][..., 0].astype(np.float32)   # (S,H,W)
    conf = d["depth_conf"].astype(np.float32)        # (S,H,W)
    extr = d["extrinsic"].astype(np.float64)         # (S,3,4) world->cam (OpenCV)
    intr = d["intrinsic"].astype(np.float64)         # (S,3,3)
    imgs = d["images"]                               # (S,3,H,W) 0..1
    S, H, W = depth.shape

    cthr = np.percentile(conf, args.conf_percentile)
    valid_all = depth[(conf > cthr) & (depth > 0)]
    dtrunc = float(np.percentile(valid_all, args.depth_trunc_pct))
    voxel = dtrunc / args.voxel_div
    sdf_trunc = 5.0 * voxel
    print(f"[tsdf] S={S} H={H} W={W}  conf阈值={cthr:.3f}  "
          f"depth_trunc={dtrunc:.3f}  voxel={voxel:.5f}  sdf_trunc={sdf_trunc:.5f}",
          flush=True)

    vol = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel, sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)

    for s in range(S):
        col = (np.clip(np.transpose(imgs[s], (1, 2, 0)), 0, 1) * 255).astype(np.uint8)
        dep = depth[s].copy()
        dep[(conf[s] <= cthr) | (dep <= 0) | (dep > dtrunc)] = 0.0  # 掩掉低置信/远背景
        color_o3d = o3d.geometry.Image(np.ascontiguousarray(col))
        depth_o3d = o3d.geometry.Image(np.ascontiguousarray(dep.astype(np.float32)))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d, depth_scale=1.0, depth_trunc=dtrunc,
            convert_rgb_to_intensity=False)
        K = intr[s]
        cam = o3d.camera.PinholeCameraIntrinsic(
            W, H, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
        T = np.eye(4); T[:3, :4] = extr[s]              # world->camera 4x4
        vol.integrate(rgbd, cam, T)
        print(f"  view{s}: 积分 (有效像素 {(dep>0).sum()}/{dep.size})", flush=True)

    mesh = vol.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    nv, nf = len(mesh.vertices), len(mesh.triangles)
    print(f"[tsdf] 抽面 → {nv} 顶点 / {nf} 面", flush=True)
    if nv == 0:
        raise SystemExit("TSDF 抽面为空（检查 voxel/depth_trunc）")

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(out / "mesh.ply"), mesh)
    o3d.io.write_triangle_mesh(str(out / "mesh.obj"), mesh)
    ext = mesh.get_axis_aligned_bounding_box().get_extent()
    print(f"[tsdf] bbox={np.round(ext,4)}  已保存 {out}/mesh.ply /.obj", flush=True)


if __name__ == "__main__":
    main()
