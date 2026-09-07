#!/bin/sh
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT" || exit 1
PY=.venv/bin/python; export PYTORCH_ENABLE_MPS_FALLBACK=1
IMG=data/3d_cv/CO3D_DIR/hydrant/167_18184_34441/images
set -e
echo "=== 冻结推理(in-domain hydrant val) ==="
$PY src/run_vggt_lora.py --image_dir $IMG --out outputs/dog/vggt/pred_hyd_frozen.npz --num_views 4
echo "=== 训练后推理(载 Co3D adapter) ==="
$PY src/run_vggt_lora.py --image_dir $IMG --out outputs/dog/vggt/pred_hyd_trained.npz --num_views 4 --adapter outputs/lora_run_real
echo "=== TSDF mesh ==="
$PY src/make_mesh_tsdf.py --vggt outputs/dog/vggt/pred_hyd_frozen.npz  --out_dir outputs/hyd_frozen  >/dev/null 2>&1
$PY src/make_mesh_tsdf.py --vggt outputs/dog/vggt/pred_hyd_trained.npz --out_dir outputs/hyd_trained >/dev/null 2>&1
echo "=== 散点对比图 ==="
$PY src/train/viz_scatter.py \
  "outputs/hyd_frozen/mesh.ply:冻结 VGGT" \
  "outputs/hyd_trained/mesh.ply:训练后 LoRA" \
  --out outputs/hyd_scatter_compare.png 2>/dev/null | grep saved
echo DONE
