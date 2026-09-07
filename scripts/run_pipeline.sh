#!/bin/sh
# 一键跑完整 Phase1 链路：VGGT 推理 → 点云 → 网格。
# 用法： sh scripts/run_pipeline.sh <num_views> <tag>
set -e
NV="${1:-16}"
TAG="${2:-${NV}v}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=".venv/bin/python"
export PYTORCH_ENABLE_MPS_FALLBACK=1

echo "=== [pipeline $TAG] VGGT 推理 ($NV 视角) ==="
$PY src/run_vggt.py --image_dir data/dog/data_image/Dog_RGB \
    --out "outputs/dog/vggt/pred_${TAG}.npz" --num_views "$NV"

echo "=== [pipeline $TAG] 点云 ==="
$PY src/make_pointcloud.py --vggt "outputs/dog/vggt/pred_${TAG}.npz" \
    --out "outputs/dog/pointcloud/points_${TAG}.ply" --conf_percentile 50

echo "=== [pipeline $TAG] 网格 ==="
$PY src/make_mesh.py --pcd "outputs/dog/pointcloud/points_${TAG}.ply" \
    --out_dir "outputs/dog/mesh_${TAG}"

echo "=== [pipeline $TAG] 完成 ==="
ls -lh "outputs/dog/mesh_${TAG}/" 2>/dev/null | awk '{print $5, $9}'
