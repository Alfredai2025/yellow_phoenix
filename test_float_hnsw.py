#!/usr/bin/env python3
"""Quick recall test for Rust FloatHNSW."""
import numpy as np, time, random, sys
sys.path.insert(0, '/Users/mac/yellow_phoenix')
from yp_bridge import RustBridge, FloatHNSW
from sentence_transformers import SentenceTransformer

N = 100_000
DIM = 384
M = 16
EF_CONSTRUCT = 200
EF_SEARCH = 128

print(f"Loading first {N} embeddings...")
embs = np.load("data/paper_embeddings_unified.npy", mmap_mode='r')[:N].astype(np.float32)
print(embs.shape)

print("Building Rust FloatHNSW...")
rust = RustBridge()
h = FloatHNSW(rust, m=M, ef_construction=EF_CONSTRUCT, ef_search=EF_SEARCH)
t0 = time.time()
ids = np.arange(N, dtype=np.uint64)
for i in range(N):
    h.insert(ids[i], embs[i])
    if i % 10000 == 0:
        print(f"  {i}/{N}")
print(f"Built in {time.time()-t0:.1f}s")

# Queries
rng = random.Random(42)
short = ["transformer","attention","optimization","embedding","clustering"]
medium = ["neural network optimization","deep reinforcement learning","attention mechanism survey"]
long = ["large language model scaling laws and emergent abilities","efficient attention mechanisms for long sequence modeling"]
queries = (rng.choices(short, k=10) + rng.choices(medium, k=10) + rng.choices(long, k=10))
enc = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu', local_files_only=True)
qvecs = enc.encode(queries, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
qvecs /= np.linalg.norm(qvecs, axis=1, keepdims=True) + 1e-10

# Ground truth brute force
print("Ground truth...")
gt = [np.argsort(-(embs @ qv))[:10] for qv in qvecs]

print("Searching...")
recalls = []
latencies = []
for qv, g in zip(qvecs, gt):
    t0 = time.perf_counter()
    res = h.search(qv, k=10)
    latencies.append((time.perf_counter()-t0)*1000)
    pred = [int(r[0]) for r in res]
    recalls.append(len(set(pred) & set(g)) / 10)
print(f"Rust FloatHNSW: P50={np.median(latencies):.2f}ms, R@10={np.mean(recalls)*100:.1f}%")

# hnswlib baseline
print("hnswlib baseline...")
import hnswlib
index = hnswlib.Index(space='cosine', dim=DIM)
index.init_index(max_elements=N+1000, ef_construction=EF_CONSTRUCT, M=M)
index.add_items(embs)
index.set_ef(EF_SEARCH)
hrec = []
hlat = []
for qv, g in zip(qvecs, gt):
    t0 = time.perf_counter()
    labels, _ = index.knn_query(qv, k=10)
    hlat.append((time.perf_counter()-t0)*1000)
    hrec.append(len(set(labels[0]) & set(g)) / 10)
print(f"hnswlib: P50={np.median(hlat):.2f}ms, R@10={np.mean(hrec)*100:.1f}%")
