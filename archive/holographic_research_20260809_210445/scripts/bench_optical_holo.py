# Copyright (C) 2026 Marc John Sawyer
# SPDX-License-Identifier: AGPL-3.0-or-later

#!/usr/bin/env python3
"""Complex optical hologram benchmark: 4 colors, progressive harmonics, consensus."""

import os, sys, time, json, hashlib
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from yp_bridge import BinaryHNSW, OpticalHologram

EMB_PATHS = ["data/paper_embeddings_100k.npy", "paper_embeddings_100k.npy"]

def load_data():
    ep = next((p for p in EMB_PATHS if os.path.exists(p)), None)
    if not ep:
        raise FileNotFoundError("Need paper_embeddings_100k.npy")
    embs = np.load(ep).astype(np.float32)
    return embs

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

def emb_to_hash(emb):
    return hashlib.sha512(emb.tobytes()).digest()[:64]

def build_hnsw(embs):
    idx = BinaryHNSW()
    t0 = time.perf_counter()
    for i in range(len(embs)):
        idx.insert(i, emb_to_hash(embs[i]))
    return idx, time.perf_counter() - t0

def build_optical(embs):
    idx = OpticalHologram(l1=8, l2=4, l3=4)
    t0 = time.perf_counter()
    for i in range(len(embs)):
        idx.insert(i, embs[i])
    return idx, time.perf_counter() - t0

def search_hnsw(idx, q_emb, embs, k=10):
    t0 = time.perf_counter()
    cands = idx.search(emb_to_hash(q_emb), k=100)
    t1 = time.perf_counter()
    if not cands:
        return [], (t1 - t0) * 1e6
    cidx = [int(c[0]) for c in cands]
    sims = cosine_sim(q_emb, embs[cidx])
    ranked = [cidx[i] for i in np.argsort(-sims)]
    return ranked[:k], (t1 - t0) * 1e6

def search_optical_progressive(idx, q_emb, embs, k=10):
    t0 = time.perf_counter()
    cands = idx.query_progressive(q_emb, k=100)
    t1 = time.perf_counter()
    if not cands:
        return [], (t1 - t0) * 1e6
    cidx = [int(c[0]) for c in cands]
    sims = cosine_sim(q_emb, embs[cidx])
    ranked = [cidx[i] for i in np.argsort(-sims)]
    return ranked[:k], (t1 - t0) * 1e6

def search_optical_full(idx, q_emb, embs, k=10):
    t0 = time.perf_counter()
    cands = idx.query_full(q_emb, k=100)
    t1 = time.perf_counter()
    if not cands:
        return [], (t1 - t0) * 1e6
    cidx = [int(c[0]) for c in cands]
    sims = cosine_sim(q_emb, embs[cidx])
    ranked = [cidx[i] for i in np.argsort(-sims)]
    return ranked[:k], (t1 - t0) * 1e6

def main():
    print("Loading embeddings...")
    embs = load_data()
    n = len(embs)
    nq = 200
    print(f"Vectors: {n}, Queries: {nq}, Dim: {embs.shape[1]}")

    print("\nBuilding Binary HNSW (hash from embedding)...")
    hnsw, hnsw_build = build_hnsw(embs)
    print(f"  Built in {hnsw_build:.2f}s")

    print("Building Complex Optical Hologram...")
    optical, optical_build = build_optical(embs)
    print(f"  Built in {optical_build:.2f}s")
    print(f"  Vaults: {optical.vault_count()}")

    print("\nComputing brute-force ground truth...")
    gt_list = []
    for i in range(nq):
        gt_list.append(list(brute_force_topk(embs[i], embs, k=10)))
    print("GT done")

    methods = {
        "hnsw": {"times": [], "r1": [], "r5": [], "r10": []},
        "optical_prog": {"times": [], "r1": [], "r5": [], "r10": []},
        "optical_full": {"times": [], "r1": [], "r5": [], "r10": []},
    }

    print(f"\nRunning {nq} queries...")
    for i in range(nq):
        q_emb = embs[i]
        gt = gt_list[i]

        pred, t = search_hnsw(hnsw, q_emb, embs, k=10)
        methods["hnsw"]["times"].append(t)
        methods["hnsw"]["r1"].append(recall_at_k(pred, gt, 1))
        methods["hnsw"]["r5"].append(recall_at_k(pred, gt, 5))
        methods["hnsw"]["r10"].append(recall_at_k(pred, gt, 10))

        pred, t = search_optical_progressive(optical, q_emb, embs, k=10)
        methods["optical_prog"]["times"].append(t)
        methods["optical_prog"]["r1"].append(recall_at_k(pred, gt, 1))
        methods["optical_prog"]["r5"].append(recall_at_k(pred, gt, 5))
        methods["optical_prog"]["r10"].append(recall_at_k(pred, gt, 10))

        pred, t = search_optical_full(optical, q_emb, embs, k=10)
        methods["optical_full"]["times"].append(t)
        methods["optical_full"]["r1"].append(recall_at_k(pred, gt, 1))
        methods["optical_full"]["r5"].append(recall_at_k(pred, gt, 5))
        methods["optical_full"]["r10"].append(recall_at_k(pred, gt, 10))

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{nq} done")

    def pct(arr, p): return float(np.percentile(arr, p))
    def avg(arr): return float(np.mean(arr))

    results = {}
    for name in ["hnsw", "optical_prog", "optical_full"]:
        data = methods[name]
        results[name] = {
            "build_sec": round(hnsw_build if name == "hnsw" else optical_build, 2),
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
    labels = {
        "hnsw": "Binary HNSW",
        "optical_prog": "Optical Holo (Progressive)",
        "optical_full": "Optical Holo (Full Spectrum)",
    }
    for name in ["hnsw", "optical_prog", "optical_full"]:
        r = results[name]
        print(f"{labels[name]:<30} {r['build_sec']:>8} {r['p50_us']:>9} {r['r1_pct']:>7.1f} {r['r5_pct']:>7.1f} {r['r10_pct']:>7.1f}")
    print("="*80)

    print("\n--- Complex Optical Hologram Math ---")
    print("4 color channels: Red/Green/Blue/Violet (different phase encodings)")
    print("Prism: frequency band splitting (0-128, 0-256, 0-384, 0-512)")
    print("Progressive: coarse→fine query, stop when resonance > threshold")
    print("Consensus: paper must appear in ≥2 color channels")
    print("Complex math: amplitude + phase, wave interference, conjugate unbind")

    os.makedirs("logs", exist_ok=True)
    out = "logs/bench_optical_holo.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out}")

if __name__ == "__main__":
    main()
