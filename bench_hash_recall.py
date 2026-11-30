# Copyright (C) 2026 Marc John Sawyer
# SPDX-License-Identifier: AGPL-3.0-or-later

#!/usr/bin/env python3
"""Flat hash index benchmark with recall — synthetic data, smaller scale for speed."""
import numpy as np
import time
from sklearn.decomposition import PCA
from collections import defaultdict

N_DOCS = 100_000
DIM = 384
HASH_BITS = 384
N_QUERIES = 500
TOP_K = 10

np.random.seed(42)
print("[1] Generating synthetic data...")
docs = np.random.randn(N_DOCS, DIM).astype(np.float32)
docs /= np.linalg.norm(docs, axis=1, keepdims=True)
queries = np.random.randn(N_QUERIES, DIM).astype(np.float32)
queries /= np.linalg.norm(queries, axis=1, keepdims=True)

print("[2] Training simplified ITQ...")
pca = PCA(n_components=HASH_BITS)
proj = pca.fit_transform(docs)
R = np.linalg.qr(np.random.randn(HASH_BITS, HASH_BITS))[0]
for it in range(5):
    B = np.sign(proj @ R)
    U, _, Vt = np.linalg.svd(B.T @ proj)
    R = U @ Vt
    print(f"   ITQ iter {it+1}/5")
hash_docs = (np.sign(proj @ R) >= 0).astype(np.uint8)
hash_queries = (np.sign(pca.transform(queries) @ R) >= 0).astype(np.uint8)

print("[3] Building flat hash index...")
buckets = defaultdict(list)
for i, h in enumerate(hash_docs):
    key = bytes(np.packbits(h))
    buckets[key].append(i)
print(f"   Buckets: {len(buckets):,} (avg {N_DOCS/len(buckets):.1f} docs/bucket)")

print("[4] Computing brute-force ground truth...")
gt_indices = []
for q in queries:
    sims = docs @ q
    gt_indices.append(np.argsort(-sims)[:TOP_K])
gt_indices = np.array(gt_indices)

print("[5] Benchmarking hash index with re-rank...")
results = []
start = time.perf_counter()
for hq, qv in zip(hash_queries, queries):
    key = bytes(np.packbits(hq))
    candidates = buckets.get(key, [])
    if len(candidates) == 0:
        results.append(np.random.choice(N_DOCS, size=TOP_K, replace=False))
        continue
    cands = docs[candidates]
    scores = cands @ qv
    best = np.argsort(-scores)[:TOP_K]
    results.append(np.array(candidates)[best])
elapsed = time.perf_counter() - start

results = np.array(results)
per_query_us = (elapsed / N_QUERIES) * 1e6

print("[6] Computing recall...")
def recall_at_k(pred, gt, k):
    return len(set(pred[:k]) & set(gt[:k])) / k

r1 = np.mean([recall_at_k(r, g, 1) for r, g in zip(results, gt_indices)])
r5 = np.mean([recall_at_k(r, g, 5) for r, g in zip(results, gt_indices)])
r10 = np.mean([recall_at_k(r, g, 10) for r, g in zip(results, gt_indices)])

print("")
print("=" * 60)
print("  YELLOW PHOENIX — FLAT HASH INDEX + RECALL")
print("=" * 60)
print(f"  Corpus:     {N_DOCS:>12,} docs")
print(f"  Hash:       {HASH_BITS:>12}-bit ITQ")
print(f"  Buckets:    {len(buckets):>12,}")
print(f"  Mean:       {per_query_us:>12.3f} µs")
print(f"  QPS:        {1e6/per_query_us:>12,.0f}")
print(f"  R@1:        {r1*100:>12.1f}%")
print(f"  R@5:        {r5*100:>12.1f}%")
print(f"  R@10:       {r10*100:>12.1f}%")
print("=" * 60)
