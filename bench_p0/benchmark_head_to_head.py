#!/usr/bin/env python3
"""Head-to-head: YP Direct Hash vs FAISS Flat vs FAISS HNSW."""
import numpy as np
import time
import sys

try:
    import faiss
except ImportError:
    print("Installing faiss-cpu...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "faiss-cpu", "-q"])
    import faiss

try:
    import hnswlib
except ImportError:
    print("Installing hnswlib...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "hnswlib", "-q"])
    import hnswlib

N_DOCS = 1_000_000
DIM = 384
N_QUERIES = 1_000
WARMUP = 100
np.random.seed(42)

print("=" * 60)
print("YELLOW PHOENIX -- Head-to-Head: YP vs FAISS")
print("=" * 60)

emb = np.random.randn(N_DOCS, DIM).astype(np.float32)
emb /= np.linalg.norm(emb, axis=1, keepdims=True)
queries = np.random.randn(N_QUERIES, DIM).astype(np.float32)
queries /= np.linalg.norm(queries, axis=1, keepdims=True)

# YP Direct Hash
print("\n[1] YP Direct Hash (O(1))...")
HASH_BITS = 384
mean = emb.mean(axis=0)
X = emb - mean
_, S, Vt = np.linalg.svd(X.T @ X / N_DOCS)
W_pca = Vt[:HASH_BITS].T / np.sqrt(S[:HASH_BITS] + 1e-10)
R, _ = np.linalg.qr(np.random.randn(HASH_BITS, HASH_BITS))
packed = np.packbits((X @ W_pca @ R >= 0).astype(np.uint8), axis=1).view(np.uint64)

bucket_mask = (1 << 20) - 1
buckets = {}
for i in range(N_DOCS):
    buckets.setdefault(int(packed[i, 0] & bucket_mask), []).append(i)

Q = np.packbits(((queries - mean) @ W_pca @ R >= 0).astype(np.uint8), axis=1).view(np.uint64)

for i in range(WARMUP):
    _ = buckets.get(int(Q[i % N_QUERIES, 0] & bucket_mask), [])

times = np.empty(N_QUERIES, dtype=np.int64)
for i in range(N_QUERIES):
    t0 = time.perf_counter_ns()
    _ = buckets.get(int(Q[i, 0] & bucket_mask), [])
    times[i] = time.perf_counter_ns() - t0

yp_us = times / 1000.0
print("  P50: {:>6.3f} us | P99: {:>6.3f} us | QPS: {:>10,.0f}".format(
    np.percentile(yp_us, 50), np.percentile(yp_us, 99), 1e6/yp_us.mean()))

# FAISS Flat
print("\n[2] FAISS Flat (exact, O(n))...")
index_flat = faiss.IndexFlatIP(DIM)
index_flat.add(emb)

for i in range(WARMUP):
    _, _ = index_flat.search(queries[i % N_QUERIES:i % N_QUERIES+1], k=10)

times = np.empty(N_QUERIES, dtype=np.int64)
for i in range(N_QUERIES):
    t0 = time.perf_counter_ns()
    _, _ = index_flat.search(queries[i:i+1], k=10)
    times[i] = time.perf_counter_ns() - t0

faiss_us = times / 1000.0
print("  P50: {:>6.1f} us | P99: {:>6.1f} us | QPS: {:>10,.0f}".format(
    np.percentile(faiss_us, 50), np.percentile(faiss_us, 99), 1e6/faiss_us.mean()))

# FAISS HNSW
print("\n[3] FAISS HNSW (approximate, O(log n))...")
try:
    index_hnsw = faiss.IndexHNSWFlat(DIM, 16)
    index_hnsw.hnsw.efConstruction = 200
    index_hnsw.add(emb)
    index_hnsw.hnsw.efSearch = 50

    for i in range(WARMUP):
        _, _ = index_hnsw.search(queries[i % N_QUERIES:i % N_QUERIES+1], k=10)

    times = np.empty(N_QUERIES, dtype=np.int64)
    for i in range(N_QUERIES):
        t0 = time.perf_counter_ns()
        _, _ = index_hnsw.search(queries[i:i+1], k=10)
        times[i] = time.perf_counter_ns() - t0

    hnsw_us = times / 1000.0
    print("  P50: {:>6.1f} us | P99: {:>6.1f} us | QPS: {:>10,.0f}".format(
        np.percentile(hnsw_us, 50), np.percentile(hnsw_us, 99), 1e6/hnsw_us.mean()))
except Exception as e:
    print("  FAILED: {}".format(e))
    hnsw_us = np.array([float('inf')])

# Summary
print("\n" + "=" * 60)
print("SPEEDUP SUMMARY (YP Direct vs FAISS)")
print("=" * 60)
print("YP vs FAISS Flat:  {:>6.0f}x".format(np.percentile(faiss_us, 50) / np.percentile(yp_us, 50)))
try:
    print("YP vs FAISS HNSW:  {:>6.0f}x".format(np.percentile(hnsw_us, 50) / np.percentile(yp_us, 50)))
except:
    pass
print("=" * 60)
