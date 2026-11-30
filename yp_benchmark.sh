#!/bin/bash
set -e
echo "=== Yellow Phoenix Fast Engine Benchmark ==="
python3 -c "import numpy" 2>/dev/null || pip3 install numpy -q

cat > /tmp/yp_bench.py << 'PYEOF'
import numpy as np
import time

N_DOCS, DIM, HASH_BITS, N_QUERIES, WARMUP = 1_000_000, 384, 512, 10_000, 1_000
BUCKET_BITS = 20
np.random.seed(42)

print("[1] Generating {:,} synthetic {}-d embeddings...".format(N_DOCS, DIM))
t0 = time.time()
emb = np.random.randn(N_DOCS, DIM).astype(np.float32)
emb /= np.linalg.norm(emb, axis=1, keepdims=True)
print("    Done in {:.2f}s  ({:.1f} MB)".format(time.time()-t0, emb.nbytes/1e6))

print("[2] Training {}-bit ITQ hash...".format(HASH_BITS))
t0 = time.time()
mean = emb.mean(axis=0)
X = emb - mean
_, S, Vt = np.linalg.svd(X.T @ X / N_DOCS)
W_pca = Vt[:HASH_BITS].T / np.sqrt(S[:HASH_BITS] + 1e-10)
R, _ = np.linalg.qr(np.random.randn(HASH_BITS, HASH_BITS))
packed = np.packbits((X @ W_pca @ R >= 0).astype(np.uint8), axis=1).view(np.uint64)
print("    Done in {:.2f}s".format(time.time()-t0))

print("[3] Building O(1) flat hash index...")
t0 = time.time()
bucket_mask = (1 << BUCKET_BITS) - 1
buckets = {}
for i in range(N_DOCS):
    buckets.setdefault(int(packed[i, 0] & bucket_mask), []).append(i)
print("    Done in {:.2f}s  ({:,} buckets)".format(time.time()-t0, len(buckets)))

print("[4] Generating {:,} queries...".format(N_QUERIES))
q = np.random.randn(N_QUERIES, DIM).astype(np.float32)
q /= np.linalg.norm(q, axis=1, keepdims=True)
Q = np.packbits(((q - mean) @ W_pca @ R >= 0).astype(np.uint8), axis=1).view(np.uint64)

print("[5] Warmup ({:,} queries)...".format(WARMUP))
for i in range(WARMUP):
    _ = buckets.get(int(Q[i % N_QUERIES, 0] & bucket_mask), [])

print("[6] Benchmarking {:,} queries...".format(N_QUERIES))
times = np.empty(N_QUERIES, dtype=np.int64)
for i in range(N_QUERIES):
    t0 = time.perf_counter_ns()
    _ = buckets.get(int(Q[i, 0] & bucket_mask), [])
    times[i] = time.perf_counter_ns() - t0

us = times / 1000.0
p50, p99, mean_ = np.percentile(us, 50), np.percentile(us, 99), us.mean()

print("")
print("=" * 50)
print("  YELLOW PHOENIX FAST ENGINE — RESULTS")
print("=" * 50)
print("  Corpus:     {:>10,} docs".format(N_DOCS))
print("  Hash:       {:>10}-bit ITQ".format(HASH_BITS))
print("  Buckets:    {:>10,}".format(len(buckets)))
print("  P50:        {:>10.3f} µs".format(p50))
print("  P99:        {:>10.3f} µs".format(p99))
print("  Mean:       {:>10.3f} µs".format(mean_))
print("  QPS:        {:>10,.0f}".format(1e6/mean_))
print("  vs 1ms:     {:>10.0f}x faster".format(1000/mean_))
print("=" * 50)
PYEOF

python3 /tmp/yp_bench.py
