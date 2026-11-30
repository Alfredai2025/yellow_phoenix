# Copyright (C) 2026 Marc John Sawyer
# SPDX-License-Identifier: AGPL-3.0-or-later

#!/usr/bin/env python3
"""Complete benchmark: Multi-mirror hologram + semantic gravity vs Binary HNSW."""

import os, sys, time, json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from yp_bridge import BinaryHNSW, HolographicCascade

HASH_PATHS = ["data/paper_hashes_100k.npy", "paper_hashes_100k.npy"]
EMB_PATHS = ["data/paper_embeddings_100k.npy", "paper_embeddings_100k.npy"]

def load_data():
    hp = next((p for p in HASH_PATHS if os.path.exists(p)), None)
    ep = next((p for p in EMB_PATHS if os.path.exists(p)), None)
    if not hp or not ep:
        raise FileNotFoundError("Need paper_hashes_100k.npy and paper_embeddings_100k.npy")
    hashes = np.load(hp)
    if hashes.dtype != np.uint8:
        hashes = hashes.astype(np.uint8)
    if hashes.ndim == 1:
        hashes = hashes.reshape(-1, 64)
    embs = np.load(ep).astype(np.float32)
    return hashes, embs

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

def build_holo(hashes):
    idx = HolographicCascade(l1=8, l2=4, l3=4, dim=512)
    # Phase 1: mirror insertion
    print("  Phase 1: mirror insertion (K=4)...")
    t0 = time.perf_counter()
    for i in range(len(hashes)):
        idx.insert_mirror(i, bytes(hashes[i]))
    t1 = time.perf_counter()
    print(f"    Mirror insert: {t1-t0:.2f}s")
    # Phase 2: semantic gravity
    print("  Phase 2: semantic gravity (top-3 vaults per paper)...")
    idx.apply_semantic_gravity(hashes)
    t2 = time.perf_counter()
    print(f"    Gravity: {t2-t1:.2f}s")
    # Phase 3: auto-tune phases
    print("  Phase 3: auto-tune phases...")
    idx.auto_tune_all_phases()
    t3 = time.perf_counter()
    print(f"    Phase tune: {t3-t2:.2f}s")
    return idx, t3 - t0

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

def search_holo_arrow(idx, q_hash, embs, q_emb, k=10):
    t0 = time.perf_counter()
    cands = idx.query_arrow(bytes(q_hash), k=100)
    t1 = time.perf_counter()
    if not cands:
        return [], (t1 - t0) * 1e6
    cidx = [int(c[0]) for c in cands]
    sims = cosine_sim(q_emb, embs[cidx])
    ranked = [cidx[i] for i in np.argsort(-sims)]
    return ranked[:k], (t1 - t0) * 1e6

def main():
    print("Loading data...")
    hashes, embs = load_data()
    n = len(hashes)
    nq = 200
    print(f"Vectors: {n}, Queries: {nq}")

    print("\nBuilding Binary HNSW...")
    hnsw, hnsw_build = build_hnsw(hashes)
    print(f"  Total: {hnsw_build:.2f}s")

    print("\nBuilding Multi-Mirror Hologram (4 mirrors + gravity + phase)...")
    holo, holo_build = build_holo(hashes)
    print(f"  Total: {holo_build:.2f}s")
    print(f"  Vaults: {holo.vault_count()}")

    print("\nComputing brute-force ground truth...")
    gt_list = []
    for i in range(nq):
        gt_list.append(list(brute_force_topk(embs[i], embs, k=10)))
    print("GT done")

    methods = {
        "hnsw": {"times": [], "r1": [], "r5": [], "r10": []},
        "holo": {"times": [], "r1": [], "r5": [], "r10": []},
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

        pred, t = search_holo_arrow(holo, q_hash, embs, q_emb, k=10)
        methods["holo"]["times"].append(t)
        methods["holo"]["r1"].append(recall_at_k(pred, gt, 1))
        methods["holo"]["r5"].append(recall_at_k(pred, gt, 5))
        methods["holo"]["r10"].append(recall_at_k(pred, gt, 10))

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{nq} done")

    def pct(arr, p): return float(np.percentile(arr, p))
    def avg(arr): return float(np.mean(arr))

    results = {}
    for name in ["hnsw", "holo"]:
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

    print("\n" + "="*75)
    print(f"{'Method':<30} {'Build(s)':>8} {'P50(µs)':>9} {'R@1%':>7} {'R@5%':>7} {'R@10%':>7}")
    print("="*75)
    labels = {"hnsw": "Binary HNSW", "holo": "Multi-Mirror Holo + Gravity"}
    for name in ["hnsw", "holo"]:
        r = results[name]
        print(f"{labels[name]:<30} {r['build_sec']:>8} {r['p50_us']:>9} {r['r1_pct']:>7.1f} {r['r5_pct']:>7.1f} {r['r10_pct']:>7.1f}")
    print("="*75)

    print("\n--- Math Summary ---")
    print("K=4 mirror hashes per paper (deterministic bit permutations)")
    print("Semantic gravity: each paper also inserted into top-3 vaults by centroid similarity")
    print("Adaptive arrow: query mirrors sorted by centroid similarity, stop when resonance > threshold")
    print("Phase tuning: vault centroids set hologram phase rotation")

    os.makedirs("logs", exist_ok=True)
    out = "logs/bench_holo_complete.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out}")

if __name__ == "__main__":
    main()
