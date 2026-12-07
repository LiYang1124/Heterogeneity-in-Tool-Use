#!/bin/bash
# Finish the 7B filesystem mechanism cells:
#   paired nat_sil seeds 1,2 (seed 0 is already trained/evaluated)
#   shuffled nat_rand seeds 0,1,2
#   steering + probe on every new adapter
# Two lanes, one 7B job per free T4 at a time.  A lane waits for >=12 GiB
# free before each launch, which is what the bs=2 7B protocol needs.
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M7=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-7B-Instruct
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: > _7bfs_rest_status.txt

wait_gpu() {
  local g=$1
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$g" 2>/dev/null | tr -d ' ')
    if [ -n "$free" ] && [ "$free" -ge 12000 ]; then return 0; fi
    sleep 120
  done
}

steer_probe() {  # gpu arm label tag
  local g=$1 arm=$2 label=$3 tag=$4
  wait_gpu "$g"
  env ALPHAS="-5,-2,0,2,5" FIT_N=24 EVAL_N=12 TD_MODEL="$M7" CUDA_VISIBLE_DEVICES=$g \
    "$PY" -I steer_cell.py 0 "$arm" "$label" >> "_7bfs_steer_${tag}_v2.jsonl" 2>&1
  echo "steer $label done $(date +%H:%M)" >> _7bfs_rest_status.txt
  env PROBE_N=32 TD_MODEL="$M7" CUDA_VISIBLE_DEVICES=$g \
    "$PY" -I probe_linear.py 0 "$arm" "$label" >> "_7bfs_probe_${tag}_v2.jsonl" 2>&1
  echo "probe $label done $(date +%H:%M)" >> _7bfs_rest_status.txt
}

train_pair() {  # gpu sd
  local g=$1 sd=$2
  wait_gpu "$g"
  echo "train paired s$sd gpu$g start $(date +%H:%M)" >> _7bfs_rest_status.txt
  env TD_MODEL="$M7" TD_TAG=fs7b TD_SUFFIX=_7bfs_paired_s$sd REPAIR_STEPS=140 \
    TD_SEED0=$sd TD_BS=2 CUDA_VISIBLE_DEVICES=$g \
    "$PY" -I sft_mcpfs.py nat_sil $((sd+1)) 0 >> "_train7b_fs_s$sd.log" 2>&1
  echo "train paired s$sd done $(date +%H:%M)" >> _7bfs_rest_status.txt
  steer_probe "$g" nat_sil "fs7b-nat_sil-s$sd" "s$sd"
}

train_rand() {  # gpu sd
  local g=$1 sd=$2
  wait_gpu "$g"
  echo "train rand s$sd gpu$g start $(date +%H:%M)" >> _7bfs_rest_status.txt
  env TD_MODEL="$M7" TD_TAG=fs7bR TD_SUFFIX=_7bfs_rand_s$sd REPAIR_STEPS=140 \
    TD_SEED0=$sd TD_BS=2 CUDA_VISIBLE_DEVICES=$g \
    "$PY" -I sft_mcpfs.py nat_rand $((sd+1)) 0 >> "_train7b_fs_rand_s$sd.log" 2>&1
  echo "train rand s$sd done $(date +%H:%M)" >> _7bfs_rest_status.txt
  steer_probe "$g" nat_rand "fs7bR-nat_rand-s$sd" "rand_s$sd"
}

lane_a() { train_pair 0 1; train_rand 0 0; train_rand 0 2; }
lane_b() { train_pair 2 2; train_rand 2 1; }

lane_a & PA=$!
lane_b & PB=$!
wait $PA $PB
echo "ALL DONE $(date +%H:%M)" >> _7bfs_rest_status.txt