#!/bin/bash
# Fill the memory-server calibration table for 4B and 7B, which currently
# exists only for 3B.  Inference only; no retraining.  Two serial lanes:
#   gpu0: 4B paired (3) then 4B shuffled (3)
#   gpu2: 7B paired (3)
# Same calibration protocol as _memseed.sh (CAL_N=24, eval on disjoint 24).
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M4=/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507
M7=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-7B-Instruct
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: > _memcal47_status.txt

wait_gpu() {
  local g=$1
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$g" 2>/dev/null | tr -d ' ')
    if [ -n "$free" ] && [ "$free" -ge 8000 ]; then return 0; fi
    sleep 120
  done
}

cal() {  # gpu model arm label out
  local g=$1 model=$2 arm=$3 label=$4 out=$5
  wait_gpu "$g"
  env CAL_N=24 EVAL_N=32 CAL_SEED0=21000 CAL_EVAL_SEED0=21500 CAL_EVAL_N=24 \
    TD_MODEL="$model" CUDA_VISIBLE_DEVICES=$g \
    "$PY" -I calibrate_read_mem2.py 0 "$arm" "$label" >> "$out" 2>&1
  echo "$label done $(date +%H:%M)" >> _memcal47_status.txt
}

lane_4b() {
  for sd in 0 1 2; do
    cal 0 "$M4" nat_sil "q34bL-nat_sil-s$sd" "_memcal_4b_s$sd.jsonl"
  done
  for sd in 0 1 2; do
    cal 0 "$M4" nat_rand "q34bL-nat_rand-s$sd" "_memcal_4b_r$sd.jsonl"
  done
}

lane_7b() {
  for sd in 0 1 2; do
    cal 2 "$M7" nat_sil "q7bL--nat_sil-s$sd" "_memcal_7b_s$sd.jsonl"
  done
}

lane_4b & PA=$!
lane_7b & PB=$!
wait $PA $PB
echo "ALL DONE $(date +%H:%M)" >> _memcal47_status.txt