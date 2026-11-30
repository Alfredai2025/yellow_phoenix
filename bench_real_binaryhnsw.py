# Copyright (C) 2026 Marc John Sawyer
# SPDX-License-Identifier: AGPL-3.0-or-later

#!/usr/bin/env python3
"""Real Rust BinaryHNSW benchmark using direct _HNSW_LIB FFI."""
import os, sys, time, glob, ctypes
import numpy as np

sys.path.insert(0, os.getcwd())

print("=" * 65)
print("  REAL BinaryHNSW Benchmark — Direct _HNSW_LIB FFI")
print("=" * 65)

# Import the bridge module and init the HNSW library BEFORE capturing _HNSW_LIB
import yp_bridge
yp_bridge._init_hnsw_lib()

_HNSW_LIB = yp_bridge._HNSW_LIB
_HNSW_SHARD_DIR = yp_bridge._HNSW_SHARD_DIR

# Find a large shard to benchmark
shard_files = sorted(
    glob.glob(os.path.join(_HNSW_SHARD_DIR, "binary_hnsw_arxiv1m_*.bin")),
    key=lambda p: os.path.getsize(p),
    reverse=True,
)
if not shard_files:
    print("No HNSW shard files found.")
    sys.exit(1)

shard_path = shard_files[0]
shard_size_mb = os.path.getsize(shard_path) / (1024 * 1024)
print(f"\n[1] Loading largest shard: {os.path.basename(shard_path)} ({shard_size_mb:.1f} MB)")

# Create handle and load shard
h = _HNSW_LIB.yp_binary_hnsw_new_with_params(16, 200, 200)
rc = _HNSW_LIB.yp_binary_hnsw_load(h, shard_path.encode())
if rc != 0:
    print(f"    Load failed with rc={rc}")
    sys.exit(1)

count = _HNSW_LIB.yp_binary_hnsw_count(h)
print(f"    Loaded {count:,} vectors")

# Benchmark queries
NQ = 1000
TOPK = 10
rng = np.random.default_rng(99)
queries = rng.integers(0, 256, size=(NQ, 64), dtype=np.uint8)  # 512-bit hashes

print(f"\n[2] Benchmarking {NQ} queries (top-{TOPK})...")
latencies = []
for i, q in enumerate(queries):
    out_ids = (ctypes.c_uint64 * TOPK)()
    out_dists = (ctypes.c_uint32 * TOPK)()
    q_ptr = q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    
    t0 = time.perf_counter()
    n = _HNSW_LIB.yp_binary_hnsw_search(h, q_ptr, 64, TOPK, out_ids, out_dists, TOPK)
    t1 = time.perf_counter()
    latencies.append((t1 - t0) * 1e6)
    
    if (i + 1) % 100 == 0:
        print(f"      {i+1}/{NQ}")

lat = np.array(latencies)

print("\n" + "=" * 65)
print("  REAL RUST BINARYHNSW RESULTS (single shard)")
print("=" * 65)
print(f"  Shard:        {os.path.basename(shard_path)}")
print(f"  Vectors:      {count:>12,}")
print(f"  P50:          {np.percentile(lat, 50):>12.2f} µs")
print(f"  P95:          {np.percentile(lat, 95):>12.2f} µs")
print(f"  P99:          {np.percentile(lat, 99):>12.2f} µs")
print(f"  Mean:         {lat.mean():>12.2f} µs")
print(f"  QPS:          {1e6/lat.mean():>12.0f}")
print("=" * 65)
print("\n  ✅ These are REAL Rust FFI query latencies.")
print("  ℹ️  For recall at 1M, use logs/bench_arxiv1m_embedding_hnsw_m16.json")

_HNSW_LIB.yp_binary_hnsw_free(h)
