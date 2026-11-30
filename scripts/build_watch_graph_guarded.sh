#!/bin/bash
# Guarded watch-graph build: retry on crash, memory log, auto-verify output.
SRC=/Users/mac/yellow_phoenix/data/index_10m_hashes.bin
N=4900000
OUT=/Users/mac/yellow_phoenix/data/watch_ceiling/graph_49m_new512_v5.bin
PAYLOAD=/Users/mac/yellow_phoenix/data/watch_ceiling/payload_49m_new512.json
BIN=/tmp/yp_build/target/release/examples/build_watch_graph
LOG=/tmp/graph49_build.log
MAX_TRIES=3

# memory logger alongside
( while true; do
    vm_stat | awk -v t="$(date '+%H:%M')" '/Pages free/{f=$3} /wired/{w=$4} END{gsub(/\./,"",f);gsub(/\./,"",w); printf "%s free=%.1fGB wired=%.1fGB\n", t, f*16384/1073741824, w*16384/1073741824}' >> "$LOG.mem"
    sleep 300
  done ) &
MEMPID=$!

try=0
while [ "$try" -lt "$MAX_TRIES" ]; do
  try=$((try+1))
  echo "[guard] attempt $try start $(date '+%H:%M:%S')" >> "$LOG"
  "$BIN" "$SRC" "$N" "$OUT" "$PAYLOAD" 12 200 --v5 >> "$LOG" 2>&1
  rc=$?
  echo "[guard] attempt $try rc=$rc end $(date '+%H:%M:%S')" >> "$LOG"
  if [ "$rc" -eq 0 ] && [ -s "$OUT" ]; then break; fi
  rm -f "$OUT" "$PAYLOAD"
  echo "[guard] retrying after 30s" >> "$LOG"
  sleep 30
done
kill $MEMPID 2>/dev/null

# auto-verify: magic, size, payload consistency
python3 - << 'EOF' >> "$LOG" 2>&1
import json, os
out = "/Users/mac/yellow_phoenix/data/watch_ceiling/graph_49m_new512_v5.bin"
pay = "/Users/mac/yellow_phoenix/data/watch_ceiling/payload_49m_new512.json"
size = os.path.getsize(out)
head = open(out, "rb").read(8)
print(f"[verify] graph size={size:,} magic={head.hex()}")
d = json.load(open(pay))
print(f"[verify] payload record_count={d.get('record_count')} n_queries={d.get('n_queries')}")
assert size > 1_000_000_000, "graph suspiciously small"
assert d.get("record_count") == 4900000, "payload record_count mismatch"
print("[verify] PASS")
EOF
echo "[guard] ALL DONE $(date '+%H:%M:%S')" >> "$LOG"
