#!/bin/bash
# Rerun Qwen3-4B nat_rand (shuffled labels) with per-step loss logging and
# checkpoints, so the matched-loss comparison uses a smoothed loss level for
# both arms instead of a rolling-5 mean that rare spikes can inflate.
# Usage: _run_mloss_rand_4b.sh GPU OUTDIR SEED...
set -u
cd /home/liyang/agent_idea/pilot || exit 1
export TD_MODEL=/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507
export REPAIR_STEPS=${REPAIR_STEPS:-560} TD_BS=2 TD_PREFIX=${TD_PREFIX:-mlossr4b-}
export CUDA_VISIBLE_DEVICES=$1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
OUT=$2
shift 2
for seed in "$@"; do
  echo "[mloss-rand-4b] seed $seed start $(date)"
  /home/liyang/agent_idea/.venv/bin/python -I train_ckpt.py nat_rand "$seed" 0 "$OUT"
  echo "[mloss-rand-4b] seed $seed rc=$? $(date)"
done
echo "[mloss-rand-4b] ALL_DONE $(date)"