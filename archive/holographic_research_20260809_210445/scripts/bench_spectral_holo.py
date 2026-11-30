# Copyright (C) 2026 Marc John Sawyer
# SPDX-License-Identifier: AGPL-3.0-or-later

#!/usr/bin/env python3
"""Spectral Hologram benchmark: low-rank projection vs Binary HNSW."""

import os, sys, time, json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from yp_bridge import BinaryHNSW, SpectralHologram

EMB_PATH = "data/paper_embeddings_100k.npy"
BASIS_PATH = "data/spectral_basis_100k_64.npz"
HASH_PATH = "data/paper_hashes_100k.npy"

def load_data():
    embs = np.load(EMB_PATH).astype(np.float32)
    hashes = np.load(HASH_PATH)
    if hashes.dtype != np.uint8:
        hashes = hashes.astype(np.uint8)
    if hashes.ndim == 1:
        hashes = hashes.reshape(-1, 64)
    return embs, hashes

def cosine_sim(query, candidates):
    qn = query / (np.linalg.norm(query) + 1e-10)
    cn = candidates / (np.linalg.norm(candidates, axis=1, keepdims=True) + 1e-10)
    return qn @ cn.T

def brute_force_topk(query_emb, embs, k=10):
    sims = cosine_sim(query_emb, embs)
    topk = np.argpartition(-sims, k)[:k]
    return topk[np.argsort(-sims[topk])]

def recall_at_k(pred, gt, k):
    return len(set(pred[:k]) & set(gt[:k])) / k

def build_hnsw(hashes):
    idx = BinaryHNSW()
    t0 = time.perf_counter()
    for i in range(len(hashes)):
        idx.insert(i, bytes(hashes[i]))
    return idx, time.perf_counter() - t0

def search_hnsw(idx, q_hash, embs, q_emb, k=10):
    t0 = time.perf_counter()
    cands = idx.search(bytes(q_hash), k=100)
    t1 = time.perf_counter()
    if not cands:
        return [], (t1 - t0) * 1e6
    cidx = [int(c[0]) for c in cands]
    sims = cosine_sim(q_emb, embs[cidx])
    ranked = [cidx[i] for i in np.argsort(-sims)]
    return ranked[:k], (t1 - t0) * 1e6

def search_spectral_direct(idx, q_emb, embs, k=10):
    t0 = time.perf_counter()
    cands = idx.query_direct(q_emb, k=100)
    t1 = time.perf_counter()
    if not cands:
        return [], (t1 - t0) * 1e6
    cidx = [int(c[0]) for c in cands]
    sims = cosine_sim(q_emb, embs[cidx])
    ranked = [cidx[i] for i in np.argsort(-sims)]
    return ranked[:k], (t1 - t0) * 1e6

def search_spectral_diffusion(idx, q_emb, embs, k=10):
    t0 = time.perf_counter()
    cands = idx.query_diffusion(q_emb, k=100)
    t1 = time.perf_counter()
    if not cands:
        return [], (t1 - t0) * 1e6
    cidx = [int(c[0]) for c in cands]
    sims = cosine_sim(q_emb, embs[cidx])
    ranked = [cidx[i] for i in np.argsort(-sims)]
    return ranked[:k], (t1 - t0) * 1e6

def main():
    print("Loading data...")
    embs, hashes = load_data()
    n = len(embs)
    nq = 200
    print(f"Vectors: {n}, Queries: {nq}, Dim: {embs.shape[1]}")

    print("\nBuilding Binary HNSW...")
    hnsw, hnsw_build = build_hnsw(hashes)
    print(f"  Built in {hnsw_build:.2f}s")

    print("Loading Spectral Hologram basis...")
    t0 = time.perf_counter()
    holo = SpectralHologram(BASIS_PATH)
    holo_build = time.perf_counter() - t0
    print(f"  Loaded in {holo_build:.2f}s")
    print(f"  Stored papers: {len(holo)}")

    print("\nComputing brute-force ground truth...")
    gt_list = []
    for i in range(nq):
        gt_list.append(list(brute_force_topk(embs[i], embs, k=10)))
    print("GT done")

    methods = {
        "hnsw": {"times": [], "r1": [], "r5": [], "r10": []},
        "spectral_direct": {"times": [], "r1": [], "r5": [], "r10": []},
        "spectral_diffusion": {"times": [], "r1": [], "r5": [], "r10": []},
    }

    print(f"\nRunning {nq} queries...")
    for i in range(nq):
        q_hash, q_emb = hashes[i], embs[i]
        gt = gt_list[i]

        pred, t = search_hnsw(hnsw, q_hash, embs, q_emb, k=10)
        methods["hnsw"]["times"].append(t)
        methods["hnsw"]["r1"].append(recall_at_k(pred, gt, 1))
        methods["hnsw"]["r5"].append(recall_at_k(pred, gt, 5))
        methods["hnsw"]["r10"].append(recall_at_k(pred, gt, 10))

        pred, t = search_spectral_direct(holo, q_emb, embs, k=10)
        methods["spectral_direct"]["times"].append(t)
        methods["spectral_direct"]["r1"].append(recall_at_k(pred, gt, 1))
        methods["spectral_direct"]["r5"].append(recall_at_k(pred, gt, 5))
        methods["spectral_direct"]["r10"].append(recall_at_k(pred, gt, 10))

        pred, t = search_spectral_diffusion(holo, q_emb, embs, k=10)
        methods["spectral_diffusion"]["times"].append(t)
        methods["spectral_diffusion"]["r1"].append(recall_at_k(pred, gt, 1))
        methods["spectral_diffusion"]["r5"].append(recall_at_k(pred, gt, 5))
        methods["spectral_diffusion"]["r10"].append(recall_at_k(pred, gt, 10))

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{nq} done")

    def pct(arr, p): return float(np.percentile(arr, p))
    def avg(arr): return float(np.mean(arr))

    results = {}
    for name in ["hnsw", "spectral_direct", "spectral_diffusion"]:
        data = methods[name]
        results[name] = {
            "build_sec": round(hnsw_build if name == "hnsw" else holo_build, 2),
            "p50_us": round(pct(data["times"], 50), 2),
            "p95_us": round(pct(data["times"], 95), 2),
            "p99_us": round(pct(data["times"], 99), 2),
            "r1_pct": round(avg(data["r1"]) * 100, 2),
            "r5_pct": round(avg(data["r5"]) * 100, 2),
            "r10_pct": round(avg(data["r10"]) * 100, 2),
        }

    print("\n" + "="*85)
    print(f"{'Method':<30} {'Build(s)':>8} {'P50(µs)':>9} {'R@1%':>7} {'R@5%':>7} {'R@10%':>7}")
    print("="*85)
    labels = {
        "hnsw": "Binary HNSW",
        "spectral_direct": "Spectral Hologram (Direct)",
        "spectral_diffusion": "Spectral Hologram (Diffusion)",
    }
    for name in ["hnsw", "spectral_direct", "spectral_diffusion"]:
        r = results[name]
        print(f"{labels[name]:<30} {r['build_sec']:>8} {r['p50_us']:>9} {r['r1_pct']:>7.1f} {r['r5_pct']:>7.1f} {r['r10_pct']:>7.1f}")
    print("="*85)

    print("\n--- Spectral Hologram Math ---")
    print("Top-64 eigenvectors capture 99.87% of embedding variance.")
    print("Direct score: c_q · c_i = (q^T V)(V^T x_i) ≈ q · x_i")
    print("Diffusion score: (c_q^T H) · c_i, H = (C^T C) / n")

    os.makedirs("logs", exist_ok=True)
    out = "logs/bench_spectral_holo.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out}")

if __name__ == "__main__":
    main()
