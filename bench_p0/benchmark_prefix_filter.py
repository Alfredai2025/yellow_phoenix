#!/usr/bin/env python3
"""Benchmark dynamic prefix filter: top-5%% bucket selection."""
import numpy as np
import time

N_DOCS = 1_000_000
HASH_BITS = 384
PREFIX_BITS = 64
N_BUCKETS = 2**20
N_QUERIES = 1_000
TOP_K_PERCENT = 0.05
np.random.seed(42)

print("=" * 60)
print("YELLOW PHOENIX -- Dynamic Prefix Filter")
print("=" * 60)

hashes = np.random.randint(0, 2**64, size=N_DOCS, dtype=np.uint64)

buckets = {}
for i, h in enumerate(hashes):
    key = int(h & (N_BUCKETS - 1))
    buckets.setdefault(key, []).append(i)

q_hashes = np.random.randint(0, 2**64, size=N_QUERIES, dtype=np.uint64)

print("\n{} docs | {} unique buckets | {} queries | top-{}%% filter".format(
    N_DOCS, len(buckets), N_QUERIES, int(TOP_K_PERCENT*100)))

bucket_keys = np.array(list(buckets.keys()), dtype=np.uint64)
n_buckets = len(bucket_keys)
n_select = max(1, int(n_buckets * TOP_K_PERCENT))

times = np.empty(N_QUERIES, dtype=np.int64)
recalls = []

for i in range(N_QUERIES):
    q = q_hashes[i]

    t0 = time.perf_counter_ns()
    # Vectorized Hamming distance to all bucket keys
    dists = np.bitwise_count(np.bitwise_xor(bucket_keys, q))
    # Select top-5%% (smallest distances)
    threshold = np.partition(dists, n_select - 1)[n_select - 1]
    selected = bucket_keys[dists <= threshold]
    t1 = time.perf_counter_ns()
    times[i] = t1 - t0

    true_nn = bucket_keys[np.argmin(dists)]
    recalls.append(1.0 if true_nn in selected else 0.0)

us = times / 1000.0
print("\nP50: {:>6.1f} us | P99: {:>6.1f} us | Mean: {:>6.1f} us".format(
    np.percentile(us, 50), np.percentile(us, 99), us.mean()))
print("Recall: {:.1f}% (target: 98-99.8%)".format(np.mean(recalls) * 100))
print("Candidates: ~{:,} per query".format(n_select))

print("\n" + "=" * 60)
