# Copyright (C) 2026 Marc John Sawyer
# SPDX-License-Identifier: AGPL-3.0-or-later

#!/usr/bin/env python3
"""Metadata-enriched cymatics benchmark: title/date/word-count as fixed frequencies."""

import os, sys, time, json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from yp_bridge import BinaryHNSW, CymaticsHologram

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

def fake_title_from_id(pid):
    """Generate deterministic fake title from paper ID."""
    words = ["The", "Great", "Fire", "of", "London", "Quantum", "Neural", "Network", "Machine", "Learning",
             "Deep", "Reinforcement", "Attention", "Transformer", "BERT", "GPT", "Vision", "Language",
             "Graph", "Hologram", "Cymatics", "Harmonic", "Resonance", "Wave", "Pattern", "Frequency"]
    n_words = (pid % 5) + 2
    title_words = [words[(pid + i) % len(words)] for i in range(n_words)]
    return " ".join(title_words)

def build_hnsw(embs):
    import hashlib
    idx = BinaryHNSW()
    t0 = time.perf_counter()
    for i in range(len(embs)):
        h = hashlib.sha512(embs[i].tobytes()).digest()[:64]
        idx.insert(i, h)
    return idx, time.perf_counter() - t0

def build_cymatics(embs):
    idx = CymaticsHologram(l1=8, l2=4, l3=4)
    t0 = time.perf_counter()
    for i in range(len(embs)):
        title = fake_title_from_id(i)
        year = 2000 + (i % 26)
        idx.insert(i, embs[i], title=title, year=year)
    return idx, time.perf_counter() - t0

def search_hnsw(idx, q_emb, embs, k=10):
    import hashlib
    h = hashlib.sha512(q_emb.tobytes()).digest()[:64]
    t0 = time.perf_counter()
    cands = idx.search(h, k=100)
    t1 = time.perf_counter()
    if not cands:
        return [], (t1 - t0) * 1e6
    cidx = [int(c[0]) for c in cands]
    sims = cosine_sim(q_emb, embs[cidx])
    ranked = [cidx[i] for i in np.argsort(-sims)]
    return ranked[:k], (t1 - t0) * 1e6

def search_cymatics(idx, q_emb, q_id, embs, k=10):
    title = fake_title_from_id(q_id)
    year = 2000 + (q_id % 26)
    t0 = time.perf_counter()
    cands = idx.query(q_emb, title=title, year=year, k=100)
    t1 = time.perf_counter()
    if not cands:
        return [], (t1 - t0) * 1e6
    cidx = [int(c[0]) for c in cands]
    sims = cosine_sim(q_emb, embs[cidx])
    ranked = [cidx[i] for i in np.argsort(-sims)]
    return ranked[:k], (t1 - t0) * 1e6

def main():
    print("Loading data...")
    embs = load_data()
    n = len(embs)
    nq = 200
    print(f"Vectors: {n}, Queries: {nq}, Dim: {embs.shape[1]}")

    print("\nBuilding Binary HNSW...")
    hnsw, hnsw_build = build_hnsw(embs)
    print(f"  Built in {hnsw_build:.2f}s")

    print("Building Metadata-Cymatics Hologram...")
    cym, cym_build = build_cymatics(embs)
    print(f"  Built in {cym_build:.2f}s")
    print(f"  Fields: {cym.field_count()}")

    print("\nComputing brute-force ground truth...")
    gt_list = []
    for i in range(nq):
        gt_list.append(list(brute_force_topk(embs[i], embs, k=10)))
    print("GT done")

    methods = {
        "hnsw": {"times": [], "r1": [], "r5": [], "r10": []},
        "cymatics_meta": {"times": [], "r1": [], "r5": [], "r10": []},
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

        pred, t = search_cymatics(cym, q_emb, i, embs, k=10)
        methods["cymatics_meta"]["times"].append(t)
        methods["cymatics_meta"]["r1"].append(recall_at_k(pred, gt, 1))
        methods["cymatics_meta"]["r5"].append(recall_at_k(pred, gt, 5))
        methods["cymatics_meta"]["r10"].append(recall_at_k(pred, gt, 10))

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{nq} done")

    def pct(arr, p): return float(np.percentile(arr, p))
    def avg(arr): return float(np.mean(arr))

    results = {}
    for name in ["hnsw", "cymatics_meta"]:
        data = methods[name]
        results[name] = {
            "build_sec": round(hnsw_build if name == "hnsw" else cym_build, 2),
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
    labels = {"hnsw": "Binary HNSW", "cymatics_meta": "Cymatics + Metadata Freq"}
    for name in ["hnsw", "cymatics_meta"]:
        r = results[name]
        print(f"{labels[name]:<30} {r['build_sec']:>8} {r['p50_us']:>9} {r['r1_pct']:>7.1f} {r['r5_pct']:>7.1f} {r['r10_pct']:>7.1f}")
    print("="*75)

    print("\n--- Metadata-Cymatics Math ---")
    print("Composite frequency = embedding_angle + title_freq/2 + word_freq/4 + char_freq/8 + year_freq/16")
    print("Metadata bonus: exact first-letter match +50, word-count match +30, same 5-year block +20")
    print("This is the FINAL hologram experiment. Threshold: 50% R@10.")

    os.makedirs("logs", exist_ok=True)
    out = "logs/bench_cymatics_meta.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out}")

if __name__ == "__main__":
    main()
