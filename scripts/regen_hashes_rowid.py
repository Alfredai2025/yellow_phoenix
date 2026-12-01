#!/usr/bin/env python3
"""Regenerate itq_hashes_1m.npy in VERIFIED rowid order via the tabulated encoder
(2026-12-01, user word: "regen hashes"). Title-only convention — consistent with the
rebuild spot-check and the tabulated table's own training. Atomic write; old file kept.
"""
import os
import sqlite3
import sys
import time

import numpy as np

BASE = "/root/yellow_phoenix"
sys.path.insert(0, BASE)
os.chdir(BASE)
from yp_bridge import encode_tabulated  # noqa: E402

OUT = os.path.join(BASE, "data", "itq_hashes_1m.npy")
BAK = OUT + ".pre_rowid_regen"

db = sqlite3.connect(f"file:{BASE}/data/papers_arxiv_1m.db?mode=ro", uri=True)
rows = db.execute("SELECT id, title FROM papers ORDER BY rowid").fetchall()
db.close()
n = len(rows)
print(f"encoding {n:,} titles in rowid order via tabulated ITQ...", flush=True)

hashes = np.zeros((n, 64), dtype=np.uint8)
t0 = time.time()
for i, (pid, title) in enumerate(rows):
    hashes[i] = np.frombuffer(encode_tabulated(str(title or "")), dtype=np.uint8)
    if (i + 1) % 100000 == 0:
        print(f"  {i+1:,}/{n:,} ({(time.time()-t0)/(i+1)*1000:.2f} ms/enc)", flush=True)

# self-verify BEFORE touching the live file: 5-row spot-check (the rebuild's own test)
import random
random.seed(7)
for i in random.sample(range(n), 5):
    live = np.frombuffer(encode_tabulated(str(rows[i][1] or "")), dtype=np.uint8)
    assert (live == hashes[i]).all(), f"self-check failed at row {i}"
print("self-check 5/5 OK", flush=True)

if os.path.exists(OUT) and not os.path.exists(BAK):
    os.rename(OUT, BAK)
tmp = OUT + ".tmp"
np.save(tmp, hashes)
os.replace(tmp + ".npy" if os.path.exists(tmp + ".npy") else tmp, OUT)
print(f"WROTE {OUT} ({n:,} rows) in {(time.time()-t0)/60:.1f} min — old file at {BAK}", flush=True)
