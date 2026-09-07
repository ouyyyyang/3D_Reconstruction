#!/bin/sh
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT" || exit 1
PY=.venv/bin/python; export PYTORCH_ENABLE_MPS_FALLBACK=1
echo "=== 1) 2000步重训(mask+绝对深度L1) ==="
$PY src/train/train_lora.py --real --views 3 --res 224 --steps 2000 --lr 2e-4 --out outputs/lora_run2 > logs/train_run2.log 2>&1
grep -E "loss .*→|REAL" logs/train_run2.log | tail -2
echo "=== 2) 同域 hydrant(val 167) 重建对比: baseline vs 训练后v2 ==="
IMG=data/3d_cv/CO3D_DIR/hydrant/167_18184_34441/images
$PY src/run_vggt_lora.py --image_dir $IMG --out outputs/dog/vggt/pred_hyd2_frozen.npz  --num_views 4 2>/dev/null
$PY src/run_vggt_lora.py --image_dir $IMG --out outputs/dog/vggt/pred_hyd2_trained.npz --num_views 4 --adapter outputs/lora_run2_real 2>/dev/null
$PY src/make_mesh_tsdf.py --vggt outputs/dog/vggt/pred_hyd2_frozen.npz  --out_dir outputs/hyd2_frozen  >/dev/null 2>&1
$PY src/make_mesh_tsdf.py --vggt outputs/dog/vggt/pred_hyd2_trained.npz --out_dir outputs/hyd2_trained >/dev/null 2>&1
$PY src/train/viz_scatter.py \
  "outputs/hyd2_frozen/mesh.ply:原版VGGT(baseline)" \
  "outputs/hyd2_trained/mesh.ply:训练后v2(mask+绝对深度)" \
  --out outputs/hyd2_scatter_compare.png 2>/dev/null | grep saved
echo DONE
