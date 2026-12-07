#!/bin/bash
# Expanded evaluation (32 episodes/cell) for the Qwen matched-loss runs and 7B.
# Eval-only; adapters unchanged.  Runs on GPU3.
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() {  # $1=model dir  $2=out file  $3=label
  echo "[$(date +%H:%M:%S)] START $3"
  TD_MODEL=$1 TD_NSEEDS=32 EVAL_OUT=$2 "$PY" -I eval_adapters.py 0 "$3" \
    || echo "[$(date +%H:%M:%S)] FAIL $3"
}
M38=/home/liyang/agent_idea/_models_dl/models/Qwen3-8B
M34=/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507
M3B=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
M7B=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-7B-Instruct
O38=sft_mcpnat_results_q38bL_e32.jsonl
O34=sft_mcpnat_results_q34bL_e32.jsonl
O3B=sft_mcpnat_results_q25_3bL_e32.jsonl
O7B=sft_mcpnat_results_7b_e32.jsonl
: > "$O38"; : > "$O34"; : > "$O3B"; : > "$O7B"
run $M38 $O38 q38bL-nat_base
for s in 0 1 2; do run $M38 $O38 "q38bL-nat_sil-s$s"; done
for s in 0 1 2; do run $M38 $O38 "q38bL-nat_neg-s$s"; done
run $M34 $O34 q34bL-nat_base
for s in 0 1 2; do run $M34 $O34 "q34bL-nat_sil-s$s"; done
for s in 0 1 2; do run $M34 $O34 "q34bL-nat_neg-s$s"; done
run $M3B $O3B q25_3bL-nat_base
for s in 0 1 2; do run $M3B $O3B "q25_3bL-nat_sil-s$s"; done
for s in 0 1 2; do run $M3B $O3B "q25_3bL-nat_neg-s$s"; done
run $M7B $O7B nat_base
for s in 0 1 2 3 4 5; do run $M7B $O7B "nat_sil-s$s"; done
for s in 0 1 2 3 4 5; do run $M7B $O7B "nat_neg-s$s"; done
echo "[$(date +%H:%M:%S)] ALL_DONE"