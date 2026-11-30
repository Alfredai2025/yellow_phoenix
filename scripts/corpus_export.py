#!/usr/bin/env python3
"""Corpus export: reconstruct corpus-order pid/text mapping by replaying the
build rules (rowid order, quarantine skip, non-empty text). Self-checks against
build_state.json emitted count. Writes three artifacts:
  data/vines_10m/corpus_pids.txt     one pid per line (corpus order)
  data/vines_10m/corpus_texts.jsonl  {"i": idx, "t": text}
  data/vines_10m/corpus_texthash.u64 normalized-text md5[:8] per doc
Gate for ① independent-cluster validation and ③ BGE encode."""
import os, sys, time, json, sqlite3, hashlib, re
import numpy as np

ROOT = "/Users/mac/yellow_phoenix"; os.chdir(ROOT); sys.path.insert(0, ROOT)
EXPECTED = 5_660_333  # build_state.json emitted @ cap 5,673,035 (index extended 2026-10-01)
CAP_ROWID = 5_673_035   # corpus build cutoff (build_state.json); 10,019 rows added since
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.0f}s]", *a, flush=True)

from scripts.enforce_quarantine import is_quarantined
db = sqlite3.connect("file:data/phoenix_arxiv_1m.db?mode=ro", uri=True)
fp = open("data/vines_10m/corpus_pids.txt", "w")
ft = open("data/vines_10m/corpus_texts.jsonl", "w")
fh = open("data/vines_10m/corpus_texthash.u64", "wb")
n = 0; last = 0
ws = re.compile(r"\s+")
while True:
    rows = db.execute("SELECT rowid, id, title, abstract FROM papers WHERE rowid > ? AND rowid <= ? ORDER BY rowid LIMIT 20000", (last, CAP_ROWID)).fetchall()
    if not rows: break
    for rowid, pid, title, abstract in rows:
        last = rowid
        if is_quarantined(pid): continue
        t = (title or "").strip(); a = (abstract or "").strip()
        text = f"{t}. {a}"[:512] if a else t
        if not text: continue
        fp.write(f"{pid}\n")
        ft.write(json.dumps({"i": n, "t": text}) + "\n")
        norm = ws.sub(" ", text.lower()).strip()
        fh.write(hashlib.md5(norm.encode()).digest()[:8])
        n += 1
    if n and n % 500_000 == 0: log(f"emitted {n:,}")
db.close(); fp.close(); ft.close(); fh.close()
log(f"emitted total: {n:,} (expected {EXPECTED:,}) -> {'MATCH ✅' if n == EXPECTED else 'MISMATCH ❌'}")
