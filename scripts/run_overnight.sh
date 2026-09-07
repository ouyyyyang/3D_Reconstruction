#!/bin/zsh
# 无人值守过夜流水线：纹理缺失鲁棒性 + 尺度诚实再分析。
# 各阶段独立、可恢复(marker)、单阶段失败不中止其余。优先级：M0+M2(头条) 先于 M1。
set +e
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT" || exit 1
export PYTORCH_ENABLE_MPS_FALLBACK=1
PY=.venv/bin/python
EXP=outputs/exp_v2
MK=$EXP/markers
mkdir -p $MK logs
LOG=logs/overnight.log

say() { echo "\n===== [$(date '+%H:%M:%S')] $1 =====" | tee -a $LOG; }
done_ok() { touch $MK/$1.done; }
skip() { [ -f $MK/$1.done ] && echo "[skip] $1 已完成" | tee -a $LOG && return 0 || return 1; }

run_stage() {  # $1=marker $2=描述 ; 其后为命令
  local mk=$1; shift; local desc=$1; shift
  skip $mk && return
  say "$desc"
  "$@" >> $LOG 2>&1 && done_ok $mk && echo "[ok] $mk" | tee -a $LOG \
       || echo "[FAIL] $mk (见 $LOG)" | tee -a $LOG
}

say "OVERNIGHT START"

# ---- 不需训练的阶段（先跑，立即出结果）----
run_stage A_depth_frozen "Stage A: baselineVGGT 深度鲁棒性" \
  $PY src/exp/eval_depth_robustness.py --tag baseline --out $EXP/depth_baseline.json --n_batches 8 --n_views 3
run_stage B_classical "Stage B: 经典 SIFT 基线" \
  $PY src/exp/classical_baseline.py --out $EXP/classical.json --pairs 9
run_stage C_scale "Stage C: 尺度常数再分析" \
  $PY src/exp/scale_constant_analysis.py --out $EXP/scale_analysis.json --n_views 4
run_stage D_mesh_frozen "Stage D: baselineVGGT Dog 网格鲁棒性" \
  $PY src/exp/eval_mesh_robustness.py --adapter none --tag baseline --out $EXP/mesh_baseline.json --n_views 4
$PY src/exp/aggregate.py >> $LOG 2>&1   # 刷新部分结果

# ---- M2 蒸馏(本方法，头条) ----
run_stage E_train_m2 "Stage E: 训练 M2 纹理蒸馏 LoRA" \
  $PY src/train/train_texture_lora.py --mode distill --steps 2000 --n_views 3 --lr 5e-4 \
      --ckpt_every 400 --max_seconds 7200 --out $EXP/m2
run_stage F_depth_m2 "Stage F: M2 深度鲁棒性" \
  $PY src/exp/eval_depth_robustness.py --adapter $EXP/m2/adapter_last.pt --tag m2 --out $EXP/depth_m2.json --n_batches 8 --n_views 3
run_stage G_mesh_m2 "Stage G: M2 Dog 网格鲁棒性" \
  $PY src/exp/eval_mesh_robustness.py --adapter $EXP/m2/adapter_last.pt --tag m2 --out $EXP/mesh_m2.json --n_views 4
$PY src/exp/aggregate.py >> $LOG 2>&1

# ---- M1 naive(对照，复现前作过拟合) ----
run_stage E2_train_m1 "Stage E2: 训练 M1 naive LoRA(对照)" \
  $PY src/train/train_texture_lora.py --mode naive --w_gt 1.0 --steps 1200 --n_views 3 --lr 5e-4 \
      --ckpt_every 400 --max_seconds 4500 --out $EXP/m1
run_stage F2_depth_m1 "Stage F2: M1 深度鲁棒性" \
  $PY src/exp/eval_depth_robustness.py --adapter $EXP/m1/adapter_last.pt --tag m1 --out $EXP/depth_m1.json --n_batches 8 --n_views 3
run_stage G2_mesh_m1 "Stage G2: M1 Dog 网格鲁棒性" \
  $PY src/exp/eval_mesh_robustness.py --adapter $EXP/m1/adapter_last.pt --tag m1 --out $EXP/mesh_m1.json --n_views 4

# ---- 汇总 ----
say "Stage H: 汇总 → RESULTS.md"
$PY src/exp/aggregate.py >> $LOG 2>&1 && echo "[ok] aggregate" | tee -a $LOG
say "OVERNIGHT DONE"
