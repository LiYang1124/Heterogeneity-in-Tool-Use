#!/bin/bash
# Expanded evaluation (32 episodes/cell) for the non-Qwen cross-family control.
# Eval-only: adapters are unchanged; only NSEEDS and the output file differ.
# GPU2 is free; the cuda:0->cuda:N bug is handled inside eval_adapters.py
# (weights are staged through CPU and lora_B is asserted non-zero).
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M=/home/liyang/agent_idea/_models_dl/models/Hermes-3-Llama-3.1-8B
OUT=sft_mcpnat_results_hermes8b_e32.jsonl
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: > "$OUT"
run() {
  echo "[$(date +%H:%M:%S)] START $1"
  TD_MODEL=$M TD_NSEEDS=32 EVAL_OUT=$OUT "$PY" -I eval_adapters.py 0 "$1" \
    || echo "[$(date +%H:%M:%S)] FAIL $1"
}
run hermes8b-nat_base
for s in 0 1 2 3 4 5; do run "hermes8b--nat_sil-s$s"; done
for s in 0 1 2 3 4 5; do run "hermes8b--nat_neg-s$s"; done
echo "[$(date +%H:%M:%S)] ALL_DONE"