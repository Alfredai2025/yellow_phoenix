#!/bin/bash
# chain_rebuild_sharded.sh — 4-way parallel rebuild of index_10m_hashes.bin,
# then merge + the standard tail (verify -> extend -> exam -> big-n).
# Safe to re-run: finished shards are no-ops (state-file resume), merge is
# atomic-check-then-write, and the tail is skipped once QUEUE COMPLETE exists.
set -u
# single-orchestrator lock (macOS has no flock): a resumed copy must never
# run alongside the original — concurrent appenders corrupt shard files.
LOCKD=/tmp/.chain_orchestrator.lock.d
if ! mkdir "$LOCKD" 2>/dev/null; then
  age=$(( $(date +%s) - $(stat -f%m "$LOCKD" 2>/dev/null || echo 0) ))
  if [ "$age" -lt 7200 ]; then
    echo "[chain] $(date +%H:%M:%S) another orchestrator holds the lock — exiting" >> /tmp/chain_after_bge.log
    exit 0
  fi
  rm -rf "$LOCKD" && mkdir "$LOCKD" 2>/dev/null || exit 0
fi
trap 'rm -rf "$LOCKD"' EXIT
export PYTHONPATH=/Users/mac/yellow_phoenix
export KMP_DUPLICATE_LIB_OK=TRUE
cd /Users/mac/yellow_phoenix
LOG=/tmp/chain_after_bge.log

if grep -q "QUEUE COMPLETE" "$LOG" 2>/dev/null; then
  echo "[chain] $(date +%H:%M:%S) queue already complete — nothing to do" >> "$LOG"
  exit 0
fi

echo "[chain] $(date +%H:%M:%S) sharded rebuild: 2 parallel ranges (moderate fans)" >> "$LOG"
pids=()
ranges=("1 2836518" "2836519 5673035")
i=0
for r in "${ranges[@]}"; do
  set -- $r
  OMP_NUM_THREADS=4 nohup python3 scripts/build_index_10m_shard.py \
      --start "$1" --end "$2" --device cpu \
      --out data/index_10m_shard_$i.bin \
      --state data/index_10m_shard_$i""_state.json >> "$LOG" 2>&1 &
  pids+=($!)
  i=$((i+1))
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done

# verify each shard file actually holds what its state claims; rerun short
# shards once (they self-repair their tail at startup) before merging
for round in 1 2; do
  short=""
  i=0
  for r in "${ranges[@]}"; do
    set -- $r
    exp=$(python3 -c "import json,os;s=json.load(open('data/index_10m_shard_${i}_state.json'));f='data/index_10m_shard_${i}.bin';d=(os.path.getsize(f)-14)//72 if os.path.exists(f) else -1;print(f'{s[\"hashed\"]} {d}')" 2>/dev/null)
    h=$(echo "$exp" | awk '{print $1}'); d=$(echo "$exp" | awk '{print $2}')
    if [ "${h:-0}" != "${d:--1}" ]; then short="$short $i"; fail=1; fi
    i=$((i+1))
  done
  [ -z "$short" ] && break
  echo "[chain] $(date +%H:%M:%S) shards short:$short — rerunning (self-repair)" >> "$LOG"
  pids=()
  for i in $short; do
    set -- $(echo "${ranges[$i]}")
    OMP_NUM_THREADS=4 nohup python3 scripts/build_index_10m_shard.py \
        --start "$1" --end "$2" --device cpu \
        --out data/index_10m_shard_$i.bin \
        --state data/index_10m_shard_$i""_state.json >> "$LOG" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
done

echo "[chain] $(date +%H:%M:%S) merging shards" >> "$LOG"
python3 scripts/merge_index_shards.py >> "$LOG" 2>&1
mrc=$?
[ "$fail" = "1" ] && [ "$mrc" = "0" ] && mrc=2   # shards paused/incomplete but merge ok shouldn't happen; flag anyway
echo "[chain] rebuild rc=$mrc" >> "$LOG"
[ "$mrc" != "0" ] && exit "$mrc"

# tail runs once; its own rc lines are logged for the guardian — never retried here
bash scripts/chain_tail.sh || true
exit 0
