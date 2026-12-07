#!/bin/bash
# Disjoint threshold selection (9000+) vs calibration evaluation (9500+).
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M3=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() {  # arm label outfile [base]
  local arm=$1 label=$2 out=$3 base=${4:-}
  local envs="CAL_N=24 EVAL_N=32 CAL_SEED0=9000 CAL_EVAL_SEED0=9500 CAL_EVAL_N=24"
  [ -n "$base" ] && envs="$envs PROBE_BASE=1"
  env $envs TD_MODEL="$M3" CUDA_VISIBLE_DEVICES=1 \
    "$PY" -I calibrate_read2.py 0 "$arm" "$label" >> "$out" 2>&1
  echo "done $label $(date +%H:%M)" >> _calib3_status.txt
}
: > _calib3_status.txt
run nat_sil        fs3b-nat_sil-s0       _calib3_a.jsonl &
run nat_frac250    fs3bR-nat_frac250-s0  _calib3_b.jsonl &
wait
run nat_frac250    fs3bR-nat_frac250-s2  _calib3_c.jsonl &
run nat_rand       fs3bR-nat_rand-s0     _calib3_d.jsonl &
wait
run nat_base       fs3b-base             _calib3_e.jsonl base
echo "ALL DONE $(date +%H:%M)" >> _calib3_status.txt
