#!/bin/bash
# chain_tail.sh — steps 2-5 of the overnight queue WITHOUT the rebuild:
# verify -> extend graph -> A1 max exam -> A3 big-n.
# Used by chain_resume.sh (auto-recovery); appends to the shared chain log.
set -u
export PYTHONPATH=/Users/mac/yellow_phoenix
export OMP_NUM_THREADS=8
export KMP_DUPLICATE_LIB_OK=TRUE
cd /Users/mac/yellow_phoenix
LOG=/tmp/chain_after_bge.log

echo "[chain] $(date +%H:%M:%S) verifying rebuilt file" >> "$LOG"
python3 - << 'EOF' >> "$LOG" 2>&1
import os, sys, struct, sqlite3
import numpy as np
sys.path.insert(0, "/Users/mac/yellow_phoenix"); os.chdir("/Users/mac/yellow_phoenix")
from yp_bridge import BinaryHNSW, MiniLMITQHasher
with open("data/index_10m_hashes.bin", "rb") as f:
    assert f.read(4) == b"YISM"; f.read(1)
    cnt = struct.unpack("<Q", f.read(8))[0]; f.read(1)
assert cnt == 5_660_333, f"count {cnt:,} != 5,660,333"
pids = open("data/vines_10m/corpus_pids.txt").read().splitlines()
db = sqlite3.connect("file:data/phoenix_arxiv_1m.db?mode=ro", uri=True)
h = MiniLMITQHasher(); h._load()
idx = BinaryHNSW(); idx.load("data/binary_hnsw_vines10m.bin.bak")
with open("data/index_10m_hashes.bin", "rb") as f:
    f.seek(14)
    raw = np.frombuffer(f.read(cnt * 72), dtype=np.uint8).reshape(cnt, 72)
ok = 0
for p in [0, 12345, 999999, 3000000, 5646334]:
    rid = db.execute("SELECT rowid FROM papers WHERE id = ?", (pids[p].split(":")[-1],)).fetchone()
    if rid is None:
        rid = db.execute("SELECT rowid FROM papers WHERE id = ?", (pids[p],)).fetchone()
    row = db.execute("SELECT title, abstract FROM papers WHERE rowid = ?", (rid[0],)).fetchone()
    t = (row[0] or "").strip(); a = (row[1] or "").strip()
    text = f"{t}. {a}"[:512] if a else t
    qh = np.packbits(h.encode(text)).tobytes()
    r = idx.search(qh, 10)
    n0 = sum(1 for x in r if x[1] == 0)
    if rid[0] in [x[0] for x in r[:max(n0, 1)]]: ok += 1
print(f"verify: count={cnt:,}, replay determinism {ok}/5")
assert ok >= 4, "rebuilt file failed determinism check"
EOF
echo "[chain] verify rc=$?" >> "$LOG"

echo "[chain] $(date +%H:%M:%S) extending production HNSW with correct hashes" >> "$LOG"
python3 scripts/extend_hnsw_vines10m.py >> "$LOG" 2>&1
echo "[chain] extend rc=$?" >> "$LOG"

echo "[chain] $(date +%H:%M:%S) A1: max exam @5,660,333" >> "$LOG"
python3 scripts/vines_10m_max_exam.py >> "$LOG" 2>&1
echo "[chain] A1 exam rc=$?" >> "$LOG"

echo "[chain] $(date +%H:%M:%S) A3: big-n validation" >> "$LOG"
python3 scripts/big_n_validation.py >> "$LOG" 2>&1
echo "[chain] A3 big-n rc=$? — QUEUE COMPLETE $(date +%H:%M:%S)" >> "$LOG"
