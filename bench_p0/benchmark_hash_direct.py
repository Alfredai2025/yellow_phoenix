#!/usr/bin/env python3
"""Benchmark O(1) direct hash lookup (Path A)."""
import numpy as np
import time

SCALES = [100_000, 1_000_000, 10_000_000, 40_000_000]
HASH_BITS = 384
BUCKET_BITS = 20
N_QUERIES = 10_000
WARMUP = 1_000
np.random.seed(42)

# Deterministic random projection matrix for 384-bit semantic-style hashes
rng = np.random.default_rng(42)
proj = rng.standard_normal((384, HASH_BITS), dtype=np.float32)
_, _, Vh = np.linalg.svd(proj)
R = Vh[:HASH_BITS].T.astype(np.float32)

def make_hashes(n_docs, chunk=1_000_000):
    """Generate 384-bit hashes in memory-friendly chunks."""
    n_uint64 = HASH_BITS // 64  # 6
    packed = np.empty((n_docs, n_uint64), dtype=np.uint64)
    for start in range(0, n_docs, chunk):
        end = min(start + chunk, n_docs)
        batch = rng.standard_normal((end - start, 384), dtype=np.float32)
        batch /= np.linalg.norm(batch, axis=1, keepdims=True) + 1e-10
        bits = (batch @ R >= 0).astype(np.uint8)
        packed[start:end] = np.packbits(bits, axis=1).view(np.uint64)
    return packed

print("=" * 60)
print("YELLOW PHOENIX -- Path A: Direct Hash Lookup")
print("=" * 60)

q_emb = rng.standard_normal((N_QUERIES, 384), dtype=np.float32)
q_emb /= np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-10
Q = np.packbits((q_emb @ R >= 0).astype(np.uint8), axis=1).view(np.uint64)

bucket_mask = (1 << BUCKET_BITS) - 1

for N_DOCS in SCALES:
    t_build0 = time.time()
    packed = make_hashes(N_DOCS)

    buckets = {}
    for i in range(N_DOCS):
        buckets.setdefault(int(packed[i, 0] & bucket_mask), []).append(i)
    t_build = time.time() - t_build0

    for i in range(WARMUP):
        _ = buckets.get(int(Q[i % N_QUERIES, 0] & bucket_mask), [])

    times = np.empty(N_QUERIES, dtype=np.int64)
    for i in range(N_QUERIES):
        t0 = time.perf_counter_ns()
        _ = buckets.get(int(Q[i, 0] & bucket_mask), [])
        times[i] = time.perf_counter_ns() - t0

    us = times / 1000.0
    print("\n{:>10,} docs | Build: {:>5.2f}s | P50: {:>6.3f} us | P99: {:>6.3f} us | Mean: {:>6.3f} us | QPS: {:>10,.0f}".format(
        N_DOCS, t_build, np.percentile(us, 50), np.percentile(us, 99), us.mean(), 1e6/us.mean()))

print("\n" + "=" * 60)
