#!/usr/bin/env python3
"""
Build semantic k-NN graph from MiniLM embeddings.
Falls back to 512-bit ITQ hashes if MiniLM not available.
"""
import numpy as np
import json
import os
import sys

K = 10  # neighbors per paper

# Try MiniLM embeddings first
emb_paths = [
    os.path.expanduser('~/yellow_phoenix/data/paper_embeddings.npy'),
    os.path.expanduser('~/yellow_phoenix/data/embeddings.npy'),
    os.path.expanduser('~/yellow_phoenix/paper_embeddings.npy'),
]

embeddings = None
for p in emb_paths:
    if os.path.exists(p):
        print(f"Loading embeddings: {p}")
        embeddings = np.load(p)
        break

# Fallback: 512-bit ITQ binary hashes
if embeddings is None:
    hash_paths = [
        os.path.expanduser('~/yellow_phoenix/data/itq_hashes.npy'),
        os.path.expanduser('~/yellow_phoenix/data/hashes.npy'),
    ]
    for p in hash_paths:
        if os.path.exists(p):
            print(f"Loading ITQ hashes: {p}")
            hashes = np.load(p)
            print(f"Hashes shape: {hashes.shape}")
            embeddings = hashes.astype(np.float32)
            break

if embeddings is None:
    print("ERROR: No embeddings or hashes found.")
    print("Searched:")
    for p in emb_paths + hash_paths:
        print(f"  {p}")
    sys.exit(1)

n, dim = embeddings.shape
print(f"Papers: {n}, Dimensions: {dim}")

# Normalize for cosine similarity
norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
norms[norms == 0] = 1
embeddings = embeddings / norms

# k-NN using brute force (n=13K is small enough)
from sklearn.neighbors import NearestNeighbors
print(f"Building {K}-NN graph...")
nn = NearestNeighbors(n_neighbors=K+1, metric='cosine', algorithm='brute')
nn.fit(embeddings)
distances, indices = nn.kneighbors(embeddings)

# Build weighted edges
edges = []
for i in range(n):
    for j_idx in range(1, K+1):  # skip self (index 0)
        j = int(indices[i, j_idx])
        dist = distances[i, j_idx]
        sim = max(0.0, 1.0 - dist)
        if sim > 0.3:
            edges.append([str(i), str(j), round(float(sim), 4)])

print(f"Edges before dedup: {len(edges)}")

# Deduplicate (undirected)
seen = set()
deduped = []
for e in edges:
    key = tuple(sorted((e[0], e[1])))
    if key not in seen:
        seen.add(key)
        deduped.append([e[0], e[1], e[2]])

edges = deduped
print(f"Edges after dedup: {len(edges)}")

# Stats
weights = [e[2] for e in edges]
print(f"Weight range: {min(weights):.4f} to {max(weights):.4f}")
print(f"Unique weights: {len(set([round(w,3) for w in weights]))}")

# Export
mesh = {
    'nodes': [str(i) for i in range(n)],
    'edges': edges,
    'node_count': n,
    'edge_count': len(edges)
}

out_path = os.path.expanduser('~/yellow_phoenix/experiments/spectral_zeta/semantic_mesh.json')
with open(out_path, 'w') as f:
    json.dump(mesh, f)

print(f"\nSaved semantic mesh: {out_path}")
print(f"  {n} nodes, {len(edges)} edges, avg degree {2*len(edges)/n:.2f}")
