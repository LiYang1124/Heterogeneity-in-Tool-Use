#!/bin/bash
# Matched-loss checkpoints for Qwen3-4B nat_sil (no gradient accumulation).
# Usage: _run_mloss_4b.sh GPU OUTDIR SEED...
set -u
cd /home/liyang/agent_idea/pilot || exit 1
export TD_MODEL=/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507
export REPAIR_STEPS=${REPAIR_STEPS:-560} TD_BS=2 TD_PREFIX=${TD_PREFIX:-mloss4b-}
export CUDA_VISIBLE_DEVICES=$1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
OUT=$2
shift 2
for seed in "$@"; do
  echo "[mloss-4b] seed $seed start $(date)"
  /home/liyang/agent_idea/.venv/bin/python -I train_ckpt.py nat_sil "$seed" 0 "$OUT"
  echo "[mloss-4b] seed $seed rc=$? $(date)"
done
echo "[mloss-4b] ALL_DONE $(date)"
