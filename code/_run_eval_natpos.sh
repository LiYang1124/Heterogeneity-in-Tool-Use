#!/bin/bash
# Evaluate the no-negative (nat_pos) adapters at 32 episodes/cell and append
# the rows to the Qwen3-4B e32 file, so the same base rows and episode seeds
# are available for matched comparisons inside analyze_e32.py.
# Run after _run_natpos_4b.sh has saved adapters/q34bL-nat_pos-s{0,1,2}.
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M=/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507
OUT=sft_mcpnat_results_q34bL_e32.jsonl
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${1:-2} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() {
  echo "[$(date +%H:%M:%S)] START $1 (append to $OUT)"
  TD_MODEL=$M TD_NSEEDS=32 EVAL_OUT=$OUT "$PY" -I eval_adapters.py 0 "$1" \
    || echo "[$(date +%H:%M:%S)] FAIL $1"
}
for s in 0 1 2; do run "q34bL-nat_pos-s$s"; done
echo "[$(date +%H:%M:%S)] ALL_DONE"