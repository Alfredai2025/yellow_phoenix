# Copyright (C) 2026 Marc John Sawyer
# SPDX-License-Identifier: AGPL-3.0-or-later

#!/usr/bin/env python3
"""Quick head-to-head: FAISS Flat IP vs YP direct hash on identical 13K corpus."""
import numpy as np
import faiss
import time
import sys
import os
import json
import ctypes

sys.path.insert(0, '.')
from yp_bridge import RustBridge

N_DB = 13166
N_Q = 1000
K = 1
D = 384

print("=" * 70)
print("HEAD-TO-HEAD: FAISS Flat IP vs Yellow Phoenix Direct Hash")
print("=" * 70)

# Load data
embs = np.load("paper_embeddings.npy").astype(np.float32)
hashes = np.load("paper_hashes_512.npy").astype(np.uint8)
assert len(embs) == N_DB and len(hashes) == N_DB, f"shape mismatch {embs.shape} {hashes.shape}"

q_idx = np.random.choice(N_DB, N_Q, replace=False)
queries_emb = embs[q_idx]
queries_hash = hashes[q_idx]

# ── FAISS Flat IP ──
print("\n[1/3] FAISS Flat IP...")
index = faiss.IndexFlatIP(D)
t0 = time.perf_counter()
index.add(embs)
faiss_build = time.perf_counter() - t0
print(f"  Build: {faiss_build:.3f}s | ntotal: {index.ntotal}")

# Warmup
index.search(queries_emb[:10], K)
t0 = time.perf_counter()
D_faiss, I_faiss = index.search(queries_emb, K)
faiss_query = time.perf_counter() - t0
faiss_p50 = (faiss_query / N_Q) * 1e6
faiss_qps = N_Q / faiss_query
faiss_recall = sum(I_faiss[i][0] == q_idx[i] for i in range(N_Q)) / N_Q
print(f"  P50: {faiss_p50:.1f} µs | QPS: {faiss_qps:.0f} | R@1: {faiss_recall:.3f}")

# ── Yellow Phoenix Direct Hash (512-bit mesh) ──
print("\n[2/3] Yellow Phoenix direct hash...")
rb = RustBridge()
handle = rb.mesh_512
if not handle:
    print("  ERROR: YP 512-bit mesh handle not available")
    sys.exit(1)

t0 = time.perf_counter()
for i in range(N_DB):
    rb.yp_unified_mesh_insert_512(handle, str(i + 1), hashes[i].tobytes().hex())
yp_build = time.perf_counter() - t0
print(f"  Insert: {yp_build:.3f}s")

t0 = time.perf_counter()
rb.yp_unified_mesh_build_edges(handle, 0)
yp_edge = time.perf_counter() - t0
print(f"  Build edges: {yp_edge:.3f}s")

def yp_query(hash_bytes):
    hash_hex_b = hash_bytes.hex().encode('utf-8')
    raw = rb.yp_unified_mesh_query_fast(handle, hash_hex_b, len(hash_hex_b), K)
    if not raw:
        return []
    try:
        data = json.loads(raw)
        return [r['id'] for r in data.get('results', [])]
    except Exception:
        return []

# Warmup
for i in range(10):
    yp_query(queries_hash[i].tobytes())

t0 = time.perf_counter()
yp_results = [yp_query(queries_hash[i].tobytes()) for i in range(N_Q)]
yp_query_time = time.perf_counter() - t0
yp_p50 = (yp_query_time / N_Q) * 1e6
yp_qps = N_Q / yp_query_time
yp_recall = sum(str(yp_results[i][0]) == str(q_idx[i] + 1) for i in range(N_Q) if yp_results[i]) / N_Q
print(f"  P50: {yp_p50:.1f} µs | QPS: {yp_qps:.0f} | R@1: {yp_recall:.3f}")

# ── Summary ──
speedup = faiss_p50 / yp_p50
print("\n" + "=" * 70)
print(f"FAISS Flat IP   P50: {faiss_p50:7.1f} µs | QPS: {faiss_qps:7.0f} | R@1: {faiss_recall:.3f}")
print(f"YP Direct Hash  P50: {yp_p50:7.1f} µs | QPS: {yp_qps:7.0f} | R@1: {yp_recall:.3f}")
print(f"YP speedup: {speedup:.1f}x")
print("=" * 70)
