# Copyright (C) 2026 Marc John Sawyer
# SPDX-License-Identifier: AGPL-3.0-or-later

#!/usr/bin/env python3
"""Final pattern-hologram benchmark vs Binary HNSW on 100K real embeddings.

Condition: if PatternHologram R@10 < 50%, hologram work stops permanently.
"""

import os, sys, time, json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from yp_bridge import BinaryHNSW, PatternHologram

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

def build_pattern_holo(embs):
    idx = PatternHologram(l1=8, l2=4, l3=4, dim=512)
    print("  Inserting embeddings into 4-channel pattern hologram...")
    t0 = time.perf_counter()
    for i in range(len(embs)):
        idx.insert(i, embs[i])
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

def search_pattern_holo(idx, q_emb, embs, k=10):
    t0 = time.perf_counter()
    cands = idx.query(q_emb, k=100)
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
    n = len(embs)
    nq = 200
    print(f"Vectors: {n}, Queries: {nq}, Dim: {embs.shape[1]}")

    print("\nBuilding Binary HNSW...")
    hnsw, hnsw_build = build_hnsw(hashes)
    print(f"  Total: {hnsw_build:.2f}s")

    print("\nBuilding PatternHologram (Power2/Prime/Fibonacci/Cube)...")
    holo, holo_build = build_pattern_holo(embs)
    print(f"  Total: {holo_build:.2f}s")
    print(f"  Vaults: {holo.vault_count()}")

    print("\nComputing brute-force ground truth...")
    gt_list = []
    for i in range(nq):
        gt_list.append(list(brute_force_topk(embs[i], embs, k=10)))
    print("GT done")

    methods = {
        "hnsw": {"times": [], "r1": [], "r5": [], "r10": []},
        "pattern_holo": {"times": [], "r1": [], "r5": [], "r10": []},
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

        pred, t = search_pattern_holo(holo, q_emb, embs, k=10)
        methods["pattern_holo"]["times"].append(t)
        methods["pattern_holo"]["r1"].append(recall_at_k(pred, gt, 1))
        methods["pattern_holo"]["r5"].append(recall_at_k(pred, gt, 5))
        methods["pattern_holo"]["r10"].append(recall_at_k(pred, gt, 10))

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{nq} done")

    def pct(arr, p): return float(np.percentile(arr, p))
    def avg(arr): return float(np.mean(arr))

    results = {}
    for name in ["hnsw", "pattern_holo"]:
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

    print("\n" + "="*80)
    print(f"{'Method':<30} {'Build(s)':>8} {'P50(µs)':>9} {'R@1%':>7} {'R@5%':>7} {'R@10%':>7}")
    print("="*80)
    labels = {"hnsw": "Binary HNSW", "pattern_holo": "PatternHologram (4-channel)"}
    for name in ["hnsw", "pattern_holo"]:
        r = results[name]
        print(f"{labels[name]:<30} {r['build_sec']:>8} {r['p50_us']:>9} {r['r1_pct']:>7.1f} {r['r5_pct']:>7.1f} {r['r10_pct']:>7.1f}")
    print("="*80)

    r10_holo = results["pattern_holo"]["r10_pct"]
    print(f"\nPatternHologram R@10 = {r10_holo:.1f}%")
    if r10_holo >= 50.0:
        print("RESULT: VIABLE — R@10 ≥ 50%. Hologram stays in the race.")
    else:
        print("RESULT: MUSEUM — R@10 < 50%. Hologram work stops permanently. HNSW ships.")

    print("\n--- Pattern Math ---")
    print("4 channels: Power-of-2, Prime, Fibonacci, Cube sampling from embeddings")
    print("Routing: Power2-key prefix (L1/L2/L3 cascade)")
    print("Consensus: a paper must hit in ≥2 channels to be returned")

    os.makedirs("logs", exist_ok=True)
    out = "logs/bench_pattern_holo.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out}")

if __name__ == "__main__":
    main()
