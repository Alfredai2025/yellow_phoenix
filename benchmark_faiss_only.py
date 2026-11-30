#!/usr/bin/env python3
"""Standalone FAISS benchmark — runs in a separate process."""
import faiss, numpy as np, time, sys
from pathlib import Path

YP_ROOT = Path.home() / "yellow_phoenix"
emb_path = YP_ROOT / "data" / "paper_embeddings.npy"
idx_path = YP_ROOT / "data" / "faiss_index.bin"

if not emb_path.exists():
    print("Embeddings not found")
    sys.exit(1)

emb = np.load(emb_path)
n, dim = emb.shape
print(f"Embeddings: {n} vectors, dim={dim}")

if idx_path.exists():
    print(f"Loading existing FAISS index: {idx_path}")
    index = faiss.read_index(str(idx_path))
else:
    print("Building FAISS Flat-IP index...")
    index = faiss.IndexFlatIP(dim)
    index.add(emb.astype('float32'))
    faiss.write_index(index, str(idx_path))
    print(f"Saved: {idx_path}")

# Warm-up
dummy = np.random.randn(1, dim).astype('float32')
index.search(dummy, 10)

# Benchmark 306 queries
N = 306
times = []
for i in range(N):
    q = emb[i % n].reshape(1, -1).astype('float32')  # real vectors
    t0 = time.perf_counter()
    D, I = index.search(q, 10)
    t1 = time.perf_counter()
    times.append((t1 - t0) * 1e6)

times = np.array(times)
print(f"\nFAISS Index-Only Search ({N} queries, top_k=10)")
print(f"  P50:  {np.percentile(times, 50):.1f} µs")
print(f"  P95:  {np.percentile(times, 95):.1f} µs")
print(f"  P99:  {np.percentile(times, 99):.1f} µs")
print(f"  Mean: {times.mean():.1f} µs")
print(f"  Min/Max: {times.min():.1f} / {times.max():.1f} µs")
