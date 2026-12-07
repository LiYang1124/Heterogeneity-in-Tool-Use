#!/bin/bash
# Second task family (filesystem server): resumable, multi-card queue.
#
# Each task is one (model, arm, seed) training run followed by a 32-episode
# evaluation on the same card.  Base evaluations are tasks with arm=base.
# A worker claims a task by creating _fs_claimed/<idx>, picks a card with
# enough free memory, and holds /tmp/fs_gpu_<n>.lock for the whole job.
#
# Usage: _queue_fs.sh [workers]   (default 3)
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M4=/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507
M3=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
OUT=sft_mcpfs_results_fs_e32.jsonl
STATUS=_queue_fs.txt
TASKS=_queue_fs_tasks.txt
CLAIM=_fs_claimed
NEED=6000
WORKERS=${1:-3}
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() { echo "[$(date +%m-%d\ %H:%M)] $*" >> "$STATUS"; }

mkdir -p "$CLAIM"
if [ ! -f "$TASKS" ]; then
  cat > "$TASKS" <<EOF
1 fs4b base 0 0 $M4
2 fs3b base 0 0 $M3
3 fs4b nat_sil 0 560 $M4
4 fs4b nat_sil 1 560 $M4
5 fs4b nat_sil 2 560 $M4
6 fs4b nat_neg 0 560 $M4
7 fs4b nat_neg 1 560 $M4
8 fs4b nat_neg 2 560 $M4
9 fs3b nat_sil 0 560 $M3
10 fs3b nat_sil 1 560 $M3
11 fs3b nat_sil 2 560 $M3
12 fs3b nat_neg 0 560 $M3
13 fs3b nat_neg 1 560 $M3
14 fs3b nat_neg 2 560 $M3
15 fs4b nat_rand 0 560 $M4
16 fs4b nat_rand 1 560 $M4
17 fs4b nat_rand 2 560 $M4
18 fs4b nat_pos 0 560 $M4
19 fs4b nat_pos 1 560 $M4
20 fs4b nat_pos 2 560 $M4
21 fs3b nat_rand 0 560 $M3
22 fs3b nat_rand 1 560 $M3
23 fs3b nat_rand 2 560 $M3
24 fs3b nat_pos 0 560 $M3
25 fs3b nat_pos 1 560 $M3
26 fs3b nat_pos 2 560 $M3
EOF
fi

free_mb() {
  nvidia-smi -i "$1" --query-gpu=memory.total,memory.used \
    --format=csv,noheader,nounits | awk -F', ' '{print $1-$2}'
}

pick_gpu() {
  local g free p
  while :; do
    # Prefer the card with the most free memory, so a fully free card is used
    # before the shared card that only has the minimum headroom.
    while read -r free g; do
      [ "${free:-0}" -ge "$NEED" ] || continue
      if mkdir "/tmp/fs_gpu_${g}.lockdir" 2>/dev/null; then
        echo $$ > "/tmp/fs_gpu_${g}.lockdir/pid"
        GPU=$g
        return 0
      fi
      # Reclaim a lock whose owning worker is gone.
      p=$(cat "/tmp/fs_gpu_${g}.lockdir/pid" 2>/dev/null)
      if [ -n "$p" ] && ! kill -0 "$p" 2>/dev/null; then
        rm -rf "/tmp/fs_gpu_${g}.lockdir"
      fi
    done < <(for g in 0 1 2 3; do echo "$(free_mb "$g") $g"; done | sort -rn)
    sleep 120
  done
}

release_gpu() {
  if [ -n "${GPU:-}" ]; then
    rm -rf "/tmp/fs_gpu_${GPU}.lockdir"
    GPU=""
  fi
}

have_rows() {  # have_rows LABEL
  [ -f "$OUT" ] && grep -q "\"arm\": \"$1\"" "$OUT"
}

run_eval() {  # run_eval LABEL MODEL GPU
  local label=$1 model=$2 gpu=$3 rc
  TD_MODEL="$model" TD_NSEEDS=32 EVAL_OUT="$OUT" CUDA_VISIBLE_DEVICES="$gpu" \
    "$PY" -I eval_fs.py 0 "$label" >> "_log_fs_eval_${label}.log" 2>&1
  rc=$?
  return $rc
}

run_task() {  # run_task IDX TAG ARM SEED STEPS MODEL
  local idx=$1 tag=$2 arm=$3 seed=$4 steps=$5 model=$6
  local label rc tries=0 pick gpu fd
  if [ "$arm" = base ]; then label="${tag}-nat_base"; else label="${tag}-${arm}-s${seed}"; fi

  if have_rows "$label"; then
    log "SKIP $label (rows exist)"
    return 0
  fi
  if [ "$arm" != base ] && [ -d "adapters/$label" ]; then
    log "EVAL_ONLY $label (adapter exists, no rows)"
    while [ $tries -lt 3 ]; do
      pick_gpu || return 1
      gpu=$GPU
      run_eval "$label" "$model" "$gpu"
      rc=$?
      release_gpu
      [ $rc -eq 0 ] && have_rows "$label" && { log "EVAL_DONE $label gpu$gpu"; return 0; }
      tries=$((tries+1)); log "EVAL_FAIL $label gpu$gpu rc=$rc try=$tries"
      sleep 60
    done
    return 1
  fi

  while [ $tries -lt 4 ]; do
    pick_gpu || return 1
    gpu=$GPU
    if [ "$arm" = base ]; then
      log "START $label base gpu$gpu"
      run_eval "$label" "$model" "$gpu"; rc=$?
    else
      log "START $label gpu$gpu steps=$steps try=$((tries+1))"
      # Micro-batch 1 with accumulation 2 keeps the paper's effective batch of
      # two while fitting the shared 6 GB headroom on every card.
      TD_BS=1 TD_GA=2 TD_MODEL="$model" TD_TAG="$tag" TD_SUFFIX=_fs_e32 \
        TD_NSEEDS=32 REPAIR_STEPS="$steps" TD_SEED0="$seed" \
        CUDA_VISIBLE_DEVICES="$gpu" \
        "$PY" -I sft_mcpfs.py "$arm" $((seed + 1)) 0 >> "_log_fs_${label}.log" 2>&1
      rc=$?
    fi
    release_gpu
    if [ $rc -eq 0 ] && have_rows "$label"; then
      log "DONE $label gpu$gpu"
      return 0
    fi
    tries=$((tries+1))
    log "FAIL $label gpu$gpu rc=$rc try=$tries"
    sleep 60
  done
  return 1
}

worker() {
  local idx tag arm seed steps model
  trap 'release_gpu' EXIT INT TERM
  while :; do
    idx=""
    while read -r i t a s st m; do
      if mkdir "$CLAIM/$i" 2>/dev/null; then
        idx=$i; tag=$t; arm=$a; seed=$s; steps=$st; model=$m
        break
      fi
    done < "$TASKS"
    [ -z "$idx" ] && return 0
    run_task "$idx" "$tag" "$arm" "$seed" "$steps" "$model"
  done
}

log "QUEUE_START workers=$WORKERS need=${NEED}MB"
for w in $(seq 1 "$WORKERS"); do
  worker &
done
wait
log "QUEUE_ALL_DONE"