#!/usr/bin/env python3
"""BGE f32 ceiling probe @5.65M (probe-only; encode finished 2026-10-01 12:45).
1000 queries (seed 31337), exact cosine, single slabbed pass over
embeddings_bge.bin (8.7GB) — same math as bge_encode_5m.py's inline probe,
~100x fewer disk passes. Writes /tmp/bge_5m_margins.npy."""
import os, sys, time
import numpy as np

ROOT = "/Users/mac/yellow_phoenix"; os.chdir(ROOT)
N = 5_646_335; DIM = 384; EVAL_Q = 1000; SLAB = 500_000
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.0f}s]", *a, flush=True)

emb = np.memmap("data/vines_10m/embeddings_bge.bin", dtype=np.float32, mode="r").reshape(N, DIM)
rng = np.random.default_rng(31337)
qs = rng.choice(N, EVAL_Q, replace=False)
Q = np.stack([np.asarray(emb[q]) for q in qs])          # (1000, 384) — normalized

best_s = np.full(EVAL_Q, -2.0); best_i = np.zeros(EVAL_Q, dtype=np.int64)
for s in range(0, N, SLAB):
    e = min(s + SLAB, N)
    sc = Q @ np.asarray(emb[s:e]).T                     # (1000, slab)
    for j, q in enumerate(qs):                          # mask self within slab
        if s <= q < e: sc[j, q - s] = -2.0
    bi = sc.argmax(axis=1); bs = sc[np.arange(EVAL_Q), bi]
    upd = bs > best_s
    best_i[upd] = bi[upd] + s; best_s[upd] = bs[upd]
    log(f"slab {e:,}/{N:,}")

r1 = int((best_i == qs).sum())
margins = 1.0 - best_s                                  # 1 - cos to top-1 (self-sim is 1.0)
log("=" * 64)
log(f"BGE f32 own-space R@1 ceiling @5.65M (n=1000): {r1/EVAL_Q*100:.1f}%  "
    f"(MiniLM probe-1 reference: 87.8%)")
log(f"margin p50/p90/p99: {np.percentile(margins, 50):.4f}/"
    f"{np.percentile(margins, 90):.4f}/{np.percentile(margins, 99):.4f}")
np.save("/tmp/bge_5m_margins.npy", margins)
log("PILOT 5.65M DONE")
