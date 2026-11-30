#!/usr/bin/env python3
"""One-off: file was sized N=5,646,335 but corpus has index up to 5,646,335
(off-by-one). Rows 0..5,644,287 are on disk; final 2,048-doc buffer never
got written. Extend file by one row, encode docs [first_empty..5,646,335]."""
import os, sys, time, json
import numpy as np

ROOT = "/Users/mac/yellow_phoenix"; os.chdir(ROOT); sys.path.insert(0, ROOT)
DIM = 384; PREFIX = "Represent this sentence for searching relevant passages: "
N_OLD = 5_646_335; N_NEW = 5_646_336
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)

path = "data/vines_10m/embeddings_bge.bin"
# 1) chunked scan from 5.2M to find first empty row (tail only, light I/O)
mm = np.memmap(path, dtype=np.float32, mode="r", shape=(N_OLD, DIM))
start_scan = 5_200_000; first_empty = None; CH = 100_000
for s in range(start_scan, N_OLD, CH):
    e = min(s + CH, N_OLD)
    nonempty = np.abs(np.asarray(mm[s:e])).sum(axis=1) > 0
    if not nonempty.all():
        first_empty = s + int(np.argmin(nonempty)); break
if first_empty is None:
    # whole tail nonzero -> only the out-of-bounds row missing
    first_empty = N_OLD
    log(f"tail scan: all rows >= {start_scan:,} present; missing only row {N_OLD}")
else:
    log(f"tail scan: first empty row = {first_empty:,}")
del mm

# 2) extend file by one row
with open(path, "r+b") as f:
    f.truncate(N_NEW * DIM * 4)
out = np.memmap(path, dtype=np.float32, mode="r+", shape=(N_NEW, DIM))

# 3) collect missing docs from corpus_texts.jsonl
missing = {}
with open("data/vines_10m/corpus_texts.jsonl") as f:
    for line in f:
        r = json.loads(line)
        if first_empty <= r["i"] < N_NEW:
            missing[r["i"]] = r["t"]
log(f"missing docs to encode: {len(missing):,} (indices {first_empty}..{max(missing) if missing else '-'})")
assert len(missing) == N_NEW - first_empty, f"count mismatch: {len(missing)} vs {N_NEW-first_empty}"

# 4) encode + write
if missing:
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("BAAI/bge-small-en-v1.5", local_files_only=True)
    idx = sorted(missing)
    texts = [PREFIX + missing[i] for i in idx]
    for s in range(0, len(idx), 8192):
        e = min(s + 8192, len(idx))
        enc = m.encode(texts[s:e], batch_size=256, convert_to_numpy=True, normalize_embeddings=True)
        out[idx[s:e]] = enc.astype(np.float32)
    out.flush()
    log(f"wrote rows {idx[0]:,}..{idx[-1]:,}, flushed")
# 5) verify
chk = np.abs(np.asarray(out[N_NEW-1])).sum()
log("final row nonzero:" if chk > 0 else "FINAL ROW STILL EMPTY", f"(|sum|={chk:.3f})")
log("DONE")
