#!/bin/bash
# Option 3: cross-task (MCP memory server) steering + calibration.
# All worlds: fit 20000+13s, calibration 21000+13s, eval 5000+37*ci+13*s.
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M3=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TD_MODEL="$M3"

steer() {  # gpu arm label alphas outfile
  CUDA_VISIBLE_DEVICES="$1" FIT_N=24 EVAL_N=12 ALPHAS="$4" \
    "$PY" -I steer_cell_mem.py 0 "$2" "$3" >> "$5" 2>&1
  echo "done steer $3 $(date +%H:%M)" >> _mem3_status.txt
}
cal() {  # gpu arm label outfile
  CUDA_VISIBLE_DEVICES="$1" CAL_N=12 EVAL_N=32 CAL_SEED0=21000 \
    "$PY" -I calibrate_read_mem.py 0 "$2" "$3" >> "$4" 2>&1
  echo "done cal $3 $(date +%H:%M)" >> _mem3_status.txt
}

: > _mem3_status.txt
steer 0 nat_sil  q25_3bL-nat_sil-s0  "-20,-10,-5,0,5,10,20" _mem_steer_paired.jsonl &
steer 1 nat_rand q25_3bL-nat_rand-s2 "-5,-2,0,2,5"         _mem_steer_shuffled.jsonl &
cal   2 nat_sil  q25_3bL-nat_sil-s0  _mem_cal_paired.jsonl &
wait
cal   0 nat_rand q25_3bL-nat_rand-s2 _mem_cal_shuffled.jsonl &
cal   1 nat_pos  q25_3bL-nat_pos-s0  _mem_cal_posonly.jsonl &
wait
echo "ALL DONE $(date +%H:%M)" >> _mem3_status.txt