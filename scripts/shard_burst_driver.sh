#!/bin/bash
# shard_burst_driver.sh — runs the sharded rebuild in 5-minute bursts with
# 2-minute drain pauses. WHY: encoder processes (torch/MiniLM) inflate kernel
# wired memory to ~12GB with no RSS owner; killing them lets it drain in ~2min
# (measured 2026-10-01: free pages 22MB -> 11.8GB after kill). Lossless: shards
# resume from state files. Exits when the queue completes or the orchestrator
# finishes (guardian owns failure handling after that).
FLAG=/Users/mac/yellow_phoenix/data/.chain_armed
LOG=/tmp/chain_after_bge.log
cd /Users/mac/yellow_phoenix
cycle=0
MAX_CYCLES=45
while true; do
  [ -f "$FLAG" ] || exit 0
  grep -q "QUEUE COMPLETE" "$LOG" 2>/dev/null && exit 0
  cycle=$((cycle+1))
  if [ "$cycle" -gt "$MAX_CYCLES" ]; then
    { echo "ALERT $(date '+%H:%M:%S'): burst driver hit $MAX_CYCLES cycles without completing — human needed."
      tail -5 "$LOG"
    } > /tmp/chain_alert.txt
    exit 1
  fi
  echo "[burst] cycle $cycle start $(date '+%H:%M:%S')" >> "$LOG"
  bash scripts/chain_rebuild_sharded.sh >> "$LOG" 2>&1 &
  orc=$!
  sleep 300
  if kill -0 "$orc" 2>/dev/null; then
    kill "$orc" 2>/dev/null
    pkill -f build_index_10m_shard.py 2>/dev/null
    echo "[burst] cycle $cycle drained $(date '+%H:%M:%S')" >> "$LOG"
    sleep 120
  else
    echo "[burst] orchestrator finished $(date '+%H:%M:%S')" >> "$LOG"
    exit 0   # merge+tail done (or tail failed -> guardian's job now)
  fi
done
