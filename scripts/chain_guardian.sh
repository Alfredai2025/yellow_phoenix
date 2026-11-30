#!/bin/bash
# chain_guardian.sh v2 — self-healing watchdog for the overnight queue.
#   - keeps the machine awake while armed (system sleep is set to 1 min!)
#   - rebuild rc!=0  -> kill chain, AUTO-RESUME via chain_resume.sh
#   - verify rc!=0   -> if rebuild incomplete, auto-resume; if complete but
#                       failed determinism, STOP (bad data must not reach graph)
#   - extend rc!=0   -> STOP before exam (.bak intact)
#   - QUEUE COMPLETE -> disarm: remove flag, stop caffeinate, exit
FLAG=/Users/mac/yellow_phoenix/data/.chain_armed
LOG=/tmp/chain_after_bge.log
ALERT=/tmp/chain_alert.txt
seen_r=""; seen_v=""; seen_e=""
while true; do
  if [ -f "$FLAG" ] && ! pgrep -x caffeinate >/dev/null; then
    /usr/bin/caffeinate -s >/dev/null 2>&1 &
  fi
  if [ -f "$LOG" ]; then
    r=$(grep -oE "rebuild rc=[0-9]+" "$LOG" | tail -1)
    v=$(grep -oE "verify rc=[0-9]+" "$LOG" | tail -1)
    e=$(grep -oE "extend rc=[0-9]+" "$LOG" | tail -1)
    if [ -n "$r" ] && [ "$r" != "rebuild rc=0" ] && [ "$seen_r" != "$r" ]; then
      seen_r="$r"
      # burst-mode: rebuild rc!=0 each cycle is EXPECTED (driver retries).
      # Only auto-resume if the driver itself is gone.
      if ! pgrep -f shard_burst_driver.sh >/dev/null; then
        pkill -f chain_after_bge_v2.sh; pkill -f extend_hnsw_vines10m.py; pkill -f vines_10m_max_exam.py
        echo "GUARDIAN $(date '+%H:%M:%S'): rebuild failed ($r), driver missing — auto-resume" >> "$LOG"
        nohup bash /Users/mac/yellow_phoenix/scripts/chain_resume.sh >/dev/null 2>&1 &
      fi
    fi
    if [ -n "$v" ] && [ "$v" != "verify rc=0" ] && [ "$seen_v" != "$v" ]; then
      seen_v="$v"
      pkill -f chain_after_bge_v2.sh; pkill -f chain_tail.sh; pkill -f chain_resume.sh
      pkill -f extend_hnsw_vines10m.py
      cnt=$(python3 -c "import struct;f=open('/Users/mac/yellow_phoenix/data/index_10m_hashes.bin','rb');f.read(5);print(struct.unpack('<Q',f.read(8))[0])" 2>/dev/null)
      if [ "$cnt" != "5660333" ]; then
        echo "GUARDIAN $(date '+%H:%M:%S'): verify failed, rebuild incomplete (count=$cnt) — auto-resume" >> "$LOG"
        nohup bash /Users/mac/yellow_phoenix/scripts/chain_resume.sh >/dev/null 2>&1 &
      else
        { echo "ALERT $(date '+%H:%M:%S'): $v with COMPLETE file — rebuilt hashes failed determinism vs .bak."
          echo "Do NOT extend the graph. Human needed."
        } > "$ALERT"
      fi
    fi
    if [ -n "$e" ] && [ "$e" != "extend rc=0" ] && [ "$seen_e" != "$e" ]; then
      seen_e="$e"
      pkill -f chain_after_bge_v2.sh; pkill -f chain_tail.sh; pkill -f vines_10m_max_exam.py
      { echo "ALERT $(date '+%H:%M:%S'): $e — STOPPED before exam. Graph .bak intact; recovery possible."; } > "$ALERT"
    fi
    if grep -q "QUEUE COMPLETE" "$LOG"; then
      rm -f "$FLAG"
      pkill -x caffeinate 2>/dev/null
      exit 0
    fi
  fi
  sleep 30
done
