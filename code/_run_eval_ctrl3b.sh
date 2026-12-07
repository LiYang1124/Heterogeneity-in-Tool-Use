#!/bin/bash
# Evaluate the Qwen2.5-3B control adapters (nat_pos, nat_rand) at 32
# episodes/cell. Rows go to a side file first and are appended to the
# Qwen2.5-3B e32 file afterwards, so episode seeds stay matched inside
# analyze_e32.py.
# Usage: _run_eval_ctrl3b.sh GPU EVAL_OUT LABEL...
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=$1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=$2
shift 2
for label in "$@"; do
  echo "[$(date +%H:%M:%S)] START $label -> $OUT"
  TD_MODEL=$M TD_NSEEDS=32 EVAL_OUT=$OUT "$PY" -I eval_adapters.py 0 "$label" \
    || echo "[$(date +%H:%M:%S)] FAIL $label"
done
echo "[$(date +%H:%M:%S)] ALL_DONE $OUT"
