#!/usr/bin/env python3
"""BGE-small full-corpus encode (cool-mode 4 threads). Writes
data/vines_10m/embeddings_bge.bin (f32, 384-dim, normalized) — NON-production
file for the 5.65M ceiling probe vs MiniLM's 87.8."""
import os, sys, time, json
import numpy as np

ROOT = "/Users/mac/yellow_phoenix"; os.chdir(ROOT); sys.path.insert(0, ROOT)
N = 5_646_336; DIM = 384; CHUNK = 8192  # corpus max index is 5,646,335 (was off-by-one)
PREFIX = "Represent this sentence for searching relevant passages: "
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.0f}s]", *a, flush=True)

out = np.memmap("data/vines_10m/embeddings_bge.bin", dtype=np.float32, mode="r+", shape=(N, DIM))
# auto-resume: find first all-zero row (kernel may have flushed past the last
# explicit flush); re-encode starts there — completed rows are never redone
CH = 100_000
start = 0
for s in range(0, N, CH):
    e = min(s + CH, N)
    nonempty = np.abs(np.asarray(out[s:e])).sum(axis=1) > 0
    if not nonempty.all():
        start = s + int(np.argmin(nonempty)); break
    start = e
log(f"resume point: row {start:,}/{N:,} (file kept from previous run)")
from sentence_transformers import SentenceTransformer
m = SentenceTransformer("BAAI/bge-small-en-v1.5", local_files_only=True)
log("model ready (offline, cached)")

buf_i, buf_t = [], []
done = start
with open("data/vines_10m/corpus_texts.jsonl") as f:
    for line in f:
        r = json.loads(line)
        if r["i"] < start: continue          # already encoded before any interruption
        buf_i.append(r["i"]); buf_t.append(PREFIX + r["t"])
        if len(buf_i) >= CHUNK:
            e = m.encode(buf_t, batch_size=128, convert_to_numpy=True, normalize_embeddings=True)
            out[buf_i] = e.astype(np.float32)
            done += len(buf_i); buf_i, buf_t = [], []
            if done % (CHUNK * 10) == 0:
                out.flush()   # crash-honesty, amortized: flush every ~82k docs
                log(f"encoded {done:,}/{N:,} (flushed)")
if buf_i:
    e = m.encode(buf_t, batch_size=128, convert_to_numpy=True, normalize_embeddings=True)
    out[buf_i] = e.astype(np.float32)
    out.flush()
    done += len(buf_i)
out.flush()
log(f"ENCODE DONE: {done:,}/{N:,} -> data/vines_10m/embeddings_bge.bin")
if done < N:
    log("FATAL: encode incomplete — file has zero holes; delete and rerun")
    sys.exit(1)
log("next: python3 scripts/bge_probe_5m.py (slabbed verdict probe, ~2 min)")

# ceiling probe lives in scripts/bge_probe_5m.py (slabbed, single disk pass).
# Original inline probe removed 2026-10-01: it re-read the 8.7GB matrix 1000x.
log("PILOT 5.65M ENCODE PHASE DONE — run probe separately")
