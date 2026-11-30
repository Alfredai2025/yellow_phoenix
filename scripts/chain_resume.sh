#!/bin/bash
# chain_resume.sh — SELF-HEALING recovery for the overnight queue.
# Ensures the burst driver (sharded rebuild + tail) is running exactly once.
# The driver is the retry loop; failures past the rebuild phase belong to the
# guardian. Idempotent: stale-lock guarded; safe from guardian AND boot agent.
FLAG=/Users/mac/yellow_phoenix/data/.chain_armed
LOCK=/tmp/.chain_resume.lock
LOG=/tmp/chain_after_bge.log
cd /Users/mac/yellow_phoenix
[ -f "$FLAG" ] || exit 0
if [ -f "$LOCK" ]; then
  age=$(( $(date +%s) - $(stat -f%m "$LOCK") ))
  [ "$age" -lt 3600 ] && exit 0   # a resume ran recently; give it time
fi
touch "$LOCK"
if ! pgrep -f shard_burst_driver.sh >/dev/null; then
  echo "[resume] launching burst driver $(date '+%H:%M:%S')" >> "$LOG"
  nohup bash scripts/shard_burst_driver.sh >> "$LOG" 2>&1 &
fi
rm -f "$LOCK"
