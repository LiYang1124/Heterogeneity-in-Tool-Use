#!/bin/bash
# Rerun decision-threshold calibration on truly held-out worlds.
# Calibration stream 9000+13s is disjoint from training (RNG 42) and from
# evaluation (EVAL_SEED0 + 37*ci + 13*s = 5000..6003).
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M3=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run() {  # gpu arm label outfile [base]
  local gpu=$1 arm=$2 label=$3 out=$4 base=${5:-}
  local envs="CAL_N=12 EVAL_N=32 CAL_SEED0=9000"
  [ -n "$base" ] && envs="$envs PROBE_BASE=1"
  env $envs TD_MODEL="$M3" CUDA_VISIBLE_DEVICES="$gpu" \
    "$PY" -I calibrate_read.py 0 "$arm" "$label" >> "$out" 2>&1
  echo "done $label $(date +%H:%M)" >> _calib2_status.txt
}

wave1() {
  run 0 nat_sil        fs3b-nat_sil-s0      _calib2_gpu0.jsonl &
  run 1 nat_frac250    fs3bR-nat_frac250-s0 _calib2_gpu1.jsonl &
  run 2 nat_frac250    fs3bR-nat_frac250-s2 _calib2_gpu2.jsonl &
  wait
}
wave2() {
  run 0 nat_rand       fs3bR-nat_rand-s0    _calib2_gpu0.jsonl &
  run 1 nat_base       fs3b-base            _calib2_gpu1.jsonl base &
  wait
}
: > _calib2_status.txt
wave1
wave2
echo "ALL DONE $(date +%H:%M)" >> _calib2_status.txt