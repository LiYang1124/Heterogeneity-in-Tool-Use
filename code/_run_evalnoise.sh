#!/bin/bash
# Evaluation-sampling control: same adapters, different episode seeds.
# If the between-seed differences in the main evaluation were mostly
# evaluation noise, these two samples would differ as much as different
# training seeds do.
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
OUT=sft_mcpnat_results_evalnoise_e32.jsonl
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${1:-2} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: > "$OUT"
run() {
  echo "[$(date +%H:%M:%S)] START $3 (offset 9000)"
  TD_MODEL=$1 TD_NSEEDS=32 TD_EVAL_SEED0=9000 EVAL_OUT=$OUT "$PY" -I eval_adapters.py 0 "$3" \
    || echo "[$(date +%H:%M:%S)] FAIL $3"
}
run /home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507 "$OUT" q34bL-nat_sil-s0
run /home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507 "$OUT" q34bL-nat_neg-s0
run /home/liyang/agent_idea/_models_dl/models/Hermes-3-Llama-3.1-8B "$OUT" hermes8b--nat_sil-s4
run /home/liyang/agent_idea/_models_dl/models/Hermes-3-Llama-3.1-8B "$OUT" hermes8b--nat_neg-s0
echo "[$(date +%H:%M:%S)] ALL_DONE"