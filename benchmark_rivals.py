#!/usr/bin/env python3
"""
YP vs Rivals Benchmark — 1M arXiv Corpus
Compares Yellow Phoenix against FAISS-HNSW and hnswlib.

Run from /Users/mac/yellow_phoenix/:
    python3 benchmark_rivals.py

Requires (optional):
    pip install faiss-cpu hnswlib psutil
"""

import gc
import json
import numpy as np
import time
import os
import sys
import psutil
import random
from pathlib import Path

from sentence_transformers import SentenceTransformer

sys.path.insert(0, '/Users/mac/yellow_phoenix')

# ── CONFIG ──────────────────────────────────────────────────────────
EMB_PATH = "/Users/mac/yellow_phoenix/data/paper_embeddings_unified.npy"
N_QUERIES = 100
TOP_K = 10
RANDOM_SEED = 42

# Query mix: short / medium / long (percentages)
QUERY_MIX = {"short": 0.33, "medium": 0.33, "long": 0.34}

SHORT_QUERIES = [
    "transformer", "attention", "optimization", "embedding",
    "clustering", "regularization", "backpropagation", "dropout",
    "batchnorm", "resnet", "bert", "gpt", "lstm", "gru",
    "adam", "sgd", "relu", "softmax", "crossentropy", "overfitting"
]

MEDIUM_QUERIES = [
    "neural network optimization", "deep reinforcement learning",
    "attention mechanism survey", "graph neural networks",
    "computer vision transformer", "natural language understanding",
    "federated learning privacy", "meta learning algorithms",
    "self supervised learning", "knowledge distillation",
    "transformer architecture", "generative modeling",
    "adversarial robustness", "causal inference methods",
    "multimodal learning", "continual learning",
    "neural architecture search", "sparse neural networks",
    "contrastive learning", "explainable ai"
]

LONG_QUERIES = [
    "large language model scaling laws and emergent abilities",
    "efficient attention mechanisms for long sequence modeling",
    "diffusion models for text to image generation survey",
    "reinforcement learning from human feedback alignment",
    "neural network interpretability via activation patching",
    "foundation models for scientific discovery applications",
    "parameter efficient fine tuning of pretrained transformers",
    "out of distribution generalization in deep learning",
    "retrieval augmented generation for knowledge intensive nlp",
    "mixture of experts scaling for large language models",
    "vision language models for multimodal understanding",
    "test time compute scaling for reasoning improvement",
    "autonomous agent frameworks with tool use capabilities",
    "biological sequence modeling with protein language models",
    "quantization aware training for edge deployment",
    "graph transformer networks for molecular property prediction",
    "uncertainty quantification in Bayesian deep learning",
    "causal representation learning from observational data",
    "neural radiance fields for novel view synthesis",
    "symbolic reasoning integration with neural networks"
]

# ── HELPERS ─────────────────────────────────────────────────────────
def brute_force_knn(q, embs, k=10):
    """Exact cosine nearest neighbors. embs must be L2-normalized."""
    scores = embs @ q
    return np.argsort(-scores)[:k]

def compute_recall(pred_ids, truth_ids, k=10):
    pred_set = set(pred_ids[:k])
    truth_set = set(truth_ids[:k])
    return len(pred_set & truth_set) / k

def format_ms(v):
    return f"{v:.2f} ms"

# ── MAIN ────────────────────────────────────────────────────────────
def main():
    print("=" * 72)
    print("YELLOW PHOENIX vs RIVALS BENCHMARK")
    print("=" * 72)

    # 1. Load embeddings
    print(f"\n[1] Loading embeddings: {EMB_PATH}")
    embs = np.load(EMB_PATH).astype('float32')
    n_docs, dim = embs.shape
    print(f"    Shape: {n_docs:,} x {dim}")

    # Verify normalization
    norms = np.linalg.norm(embs[:1000], axis=1)
    if np.allclose(norms, 1.0, atol=1e-3):
        print("    ✅ Embeddings are L2-normalized")
    else:
        print("    ⚠️  Normalizing embeddings...")
        embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-10)

    # 2. Build query set with text + vectors
    print(f"\n[2] Building {N_QUERIES} mixed queries...")
    rng = random.Random(RANDOM_SEED)

    text_queries = []
    text_queries += rng.choices(SHORT_QUERIES, k=int(N_QUERIES * QUERY_MIX["short"]))
    text_queries += rng.choices(MEDIUM_QUERIES, k=int(N_QUERIES * QUERY_MIX["medium"]))
    text_queries += rng.choices(LONG_QUERIES, k=int(N_QUERIES * QUERY_MIX["long"]))
    rng.shuffle(text_queries)
    text_queries = text_queries[:N_QUERIES]

    # Encode queries with the same MiniLM model used by YP (no engine needed yet)
    print("    Loading standalone MiniLM encoder...")
    encoder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',
                                  device='cpu', local_files_only=True)
    print("    Encoding queries...")
    query_vecs = encoder.encode(text_queries, convert_to_numpy=True,
                                show_progress_bar=False, batch_size=32)
    query_vecs = query_vecs.astype('float32')
    query_vecs = query_vecs / (np.linalg.norm(query_vecs, axis=1, keepdims=True) + 1e-10)
    print(f"    Query vectors: {query_vecs.shape}")

    # 3. Ground truth (exact cosine)
    print(f"\n[3] Computing exact ground truth (brute-force cosine, k={TOP_K})...")
    ground_truths = []
    for i, qv in enumerate(query_vecs):
        gt = brute_force_knn(qv, embs, k=TOP_K)
        ground_truths.append(gt)
        if (i + 1) % 20 == 0:
            print(f"    {i+1}/{N_QUERIES}")

    # 4. FAISS HNSW
    print(f"\n[4] FAISS HNSW (M=16, efConstruction=200, efSearch=128)")
    faiss_results = {"latencies": [], "recalls": [], "ok": False}
    try:
        import faiss
        index = faiss.IndexHNSWFlat(dim, 16)
        index.hnsw.efConstruction = 200
        print("    Adding vectors...")
        index.add(embs)
        index.hnsw.efSearch = 128

        for i, (qv, gt) in enumerate(zip(query_vecs, ground_truths)):
            t0 = time.perf_counter()
            D, I = index.search(qv.reshape(1, -1), TOP_K)
            faiss_results["latencies"].append((time.perf_counter() - t0) * 1000)
            faiss_results["recalls"].append(compute_recall(I[0], gt, k=TOP_K))
            if (i + 1) % 20 == 0:
                print(f"    Queried {i+1}/{N_QUERIES}")

        faiss_results["ok"] = True
        print(f"    P50: {np.median(faiss_results['latencies']):.2f} ms")
        print(f"    P99: {np.percentile(faiss_results['latencies'], 99):.2f} ms")
        print(f"    R@{TOP_K}: {np.mean(faiss_results['recalls'])*100:.1f}%")
    except ImportError:
        print("    ❌ faiss not installed. Run: pip install faiss-cpu")

    # 5. hnswlib
    print(f"\n[5] hnswlib (M=16, efConstruction=200, ef=128, space=cosine)")
    hnsw_results = {"latencies": [], "recalls": [], "ok": False}
    try:
        import hnswlib
        index = hnswlib.Index(space='cosine', dim=dim)
        index.init_index(max_elements=n_docs + 10000, ef_construction=200, M=16)
        print("    Adding vectors...")
        index.add_items(embs)
        index.set_ef(128)

        for i, (qv, gt) in enumerate(zip(query_vecs, ground_truths)):
            t0 = time.perf_counter()
            labels, distances = index.knn_query(qv, k=TOP_K)
            hnsw_results["latencies"].append((time.perf_counter() - t0) * 1000)
            hnsw_results["recalls"].append(compute_recall(labels[0], gt, k=TOP_K))
            if (i + 1) % 20 == 0:
                print(f"    Queried {i+1}/{N_QUERIES}")

        hnsw_results["ok"] = True
        print(f"    P50: {np.median(hnsw_results['latencies']):.2f} ms")
        print(f"    P99: {np.percentile(hnsw_results['latencies'], 99):.2f} ms")
        print(f"    R@{TOP_K}: {np.mean(hnsw_results['recalls'])*100:.1f}%")
    except ImportError:
        print("    ❌ hnswlib not installed. Run: pip install hnswlib")

    # 6. Free rival memory before loading YP (FAISS segfaults if YP is loaded first)
    print("\n[6] Freeing rival index memory before loading YP...")
    try:
        del index
    except Exception:
        pass
    try:
        del embs
    except Exception:
        pass
    gc.collect()
    print(f"    RSS after cleanup: {psutil.Process().memory_info().rss / (1024**3):.2f} GB")

    # 7. Yellow Phoenix (end-to-end from text)
    print(f"\n[7] Yellow Phoenix (end-to-end, LRU cleared each query)")
    yp_results = {"latencies": [], "recalls": [], "ok": False}
    from yp_bridge import YPEngine
    e = YPEngine()

    # Build reverse map: PID -> embedding index for recall calc
    pid_to_idx = getattr(e, '_paper_embed_pid_map', {})
    if not pid_to_idx:
        # fallback: try id_map
        id_map = getattr(e, 'id_map', {})
        pid_to_idx = {pid: idx for idx, pid in id_map.items()}

    for i, (q, gt) in enumerate(zip(text_queries, ground_truths)):
        if hasattr(e, '_query_lru'):
            e._query_lru.clear()
        t0 = time.perf_counter()
        results = e.search(q, top_k=TOP_K)
        yp_results["latencies"].append((time.perf_counter() - t0) * 1000)

        # Extract indices from results
        pred_indices = []
        for r in results:
            if isinstance(r, tuple) and len(r) > 1:
                pid = r[1][0] if isinstance(r[1], tuple) else r[1]
                idx = pid_to_idx.get(pid)
                if idx is not None:
                    pred_indices.append(idx)
            else:
                idx = pid_to_idx.get(str(r))
                if idx is not None:
                    pred_indices.append(idx)

        if len(pred_indices) >= TOP_K:
            yp_results["recalls"].append(compute_recall(pred_indices, gt, k=TOP_K))
        else:
            yp_results["recalls"].append(0.0)

        if (i + 1) % 20 == 0:
            print(f"    Queried {i+1}/{N_QUERIES}")

    yp_results["ok"] = True
    print(f"    P50: {np.median(yp_results['latencies']):.2f} ms")
    print(f"    P99: {np.percentile(yp_results['latencies'], 99):.2f} ms")
    print(f"    R@{TOP_K}: {np.mean(yp_results['recalls'])*100:.1f}%")

    # 7. Summary table
    print("\n" + "=" * 72)
    print("RESULTS SUMMARY")
    print("=" * 72)
    print(f"{'System':<20} {'P50 (ms)':<12} {'P99 (ms)':<12} {'R@10':<10} {'Status'}")
    print("-" * 72)

    def row(name, res):
        if res["ok"]:
            p50 = np.median(res["latencies"])
            p99 = np.percentile(res["latencies"], 99)
            rec = np.mean(res["recalls"]) * 100
            return f"{name:<20} {p50:<12.2f} {p99:<12.2f} {rec:<10.1f} ✅"
        return f"{name:<20} {'--':<12} {'--':<12} {'--':<10} ❌ not installed"

    print(row("FAISS-HNSW", faiss_results))
    print(row("hnswlib", hnsw_results))
    print(row("Yellow Phoenix", yp_results))

    print("\nNotes:")
    print("  • All systems use identical 384-d MiniLM embeddings")
    print("  • Ground truth = exact cosine nearest neighbors (brute force)")
    print("  • YP latency = end-to-end text query → results (includes encode when needed)")
    print("  • FAISS/hnswlib latency = index search only (pre-encoded vectors)")
    print("  • YP LRU cleared before every query (true cold start)")
    print("=" * 72)

    # Save JSON for paper
    out = {
        "n_queries": N_QUERIES,
        "top_k": TOP_K,
        "corpus_size": int(n_docs),
        "embedding_dim": int(dim),
        "systems": {}
    }
    for name, res in [("faiss_hnsw", faiss_results), ("hnswlib", hnsw_results), ("yellow_phoenix", yp_results)]:
        if res["ok"]:
            out["systems"][name] = {
                "p50_ms": float(np.median(res["latencies"])),
                "p95_ms": float(np.percentile(res["latencies"], 95)),
                "p99_ms": float(np.percentile(res["latencies"], 99)),
                "recall_at_10": float(np.mean(res["recalls"])),
                "latencies_ms": [float(x) for x in res["latencies"]],
                "recalls": [float(x) for x in res["recalls"]]
            }

    out_path = "/Users/mac/yellow_phoenix/benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n📄 Saved raw results to {out_path}")

if __name__ == "__main__":
    main()
