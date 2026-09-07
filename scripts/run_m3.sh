#!/bin/zsh
# 奖励轮 M3 = M2 纹理蒸馏 + 位姿保持(治 M2 位姿漂移副作用)。训练→评测(深度/网格)→可视化→汇总。
set +e
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT" || exit 1
export PYTORCH_ENABLE_MPS_FALLBACK=1
PY=.venv/bin/python; EXP=outputs/exp_v2; LOG=logs/m3.log
echo "===== M3 START $(date '+%H:%M:%S') =====" | tee $LOG
$PY src/train/train_texture_lora.py --mode distill --w_pose 1.0 --steps 1800 --n_views 3 \
    --lr 5e-4 --ckpt_every 400 --max_seconds 6600 --out $EXP/m3 >> $LOG 2>&1
echo "[M3] train done, eval depth..." | tee -a $LOG
$PY src/exp/eval_depth_robustness.py --adapter $EXP/m3/adapter_last.pt --tag m3 \
    --out $EXP/depth_m3.json --n_batches 8 --n_views 3 >> $LOG 2>&1
echo "[M3] eval mesh..." | tee -a $LOG
$PY src/exp/eval_mesh_robustness.py --adapter $EXP/m3/adapter_last.pt --tag m3 \
    --out $EXP/mesh_m3.json --n_views 4 >> $LOG 2>&1
$PY src/exp/viz_texture_compare.py --adapter $EXP/m3/adapter_last.pt \
    --out $EXP/texture_depth_compare_m3.png >> $LOG 2>&1
$PY src/exp/aggregate.py >> $LOG 2>&1
echo "===== M3 DONE $(date '+%H:%M:%S') =====" | tee -a $LOG