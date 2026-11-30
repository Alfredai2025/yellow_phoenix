#!/usr/bin/env python3
"""
YP vs Rivals Benchmark — Subprocess Isolation
FAISS and hnswlib each run in a fresh Python process to avoid BLAS/library conflicts.
"""
import json
import numpy as np
import os
import subprocess
import sys
import time
import random
from pathlib import Path

sys.path.insert(0, '/Users/mac/yellow_phoenix')
from sentence_transformers import SentenceTransformer

EMB_PATH = "/Users/mac/yellow_phoenix/data/paper_embeddings_unified.npy"
N_QUERIES = 100
TOP_K = 10
SEED = 42

SHORT = ["transformer", "attention", "optimization", "embedding", "clustering",
         "regularization", "backpropagation", "dropout", "batchnorm", "resnet",
         "bert", "gpt", "lstm", "gru", "adam", "sgd", "relu", "softmax", "crossentropy", "overfitting"]
MEDIUM = ["neural network optimization", "deep reinforcement learning",
          "attention mechanism survey", "graph neural networks",
          "computer vision transformer", "natural language understanding",
          "federated learning privacy", "meta learning algorithms",
          "self supervised learning", "knowledge distillation",
          "transformer architecture", "generative modeling",
          "adversarial robustness", "causal inference methods",
          "multimodal learning", "continual learning",
          "neural architecture search", "sparse neural networks",
          "contrastive learning", "explainable ai"]
LONG = ["large language model scaling laws and emergent abilities",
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
        "symbolic reasoning integration with neural networks"]


def build_queries():
    rng = random.Random(SEED)
    qs = (rng.choices(SHORT, k=33) + rng.choices(MEDIUM, k=33) +
          rng.choices(LONG, k=34))
    rng.shuffle(qs)
    return qs[:N_QUERIES]


def brute_force(q, embs, k=10):
    return np.argsort(-(embs @ q))[:k]


def compute_recall(pred, truth, k=10):
    return len(set(pred[:k]) & set(truth[:k])) / k


def run_worker(backend, emb_path, qvecs_path, gt_path, top_k):
    cmd = [
        sys.executable,
        "bench_rival_worker.py",
        "--backend", backend,
        "--emb", emb_path,
        "--qvecs", qvecs_path,
        "--gt", gt_path,
        "--top_k", str(top_k),
    ]
    env = os.environ.copy()
    # Force fresh Python environment for the child to avoid inherited joblib/loky state.
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        cmd,
        cwd="/Users/mac/yellow_phoenix",
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{backend} worker failed:\n{proc.stderr}\n{proc.stdout}")

    # Extract JSON between markers
    lines = proc.stdout.splitlines()
    in_json = False
    json_lines = []
    for line in lines:
        if line.strip() == "JSON_RESULT_START":
            in_json = True
            continue
        if line.strip() == "JSON_RESULT_END":
            break
        if in_json:
            json_lines.append(line)
    return json.loads("".join(json_lines))


def main():
    print("=" * 72)
    print("YELLOW PHOENIX vs RIVALS BENCHMARK (subprocess isolation)")
    print("=" * 72)

    # 1. Load embeddings
    print(f"\n[1] Loading embeddings: {EMB_PATH}")
    embs = np.load(EMB_PATH).astype('float32')
    n, dim = embs.shape
    print(f"    Shape: {n:,} x {dim}")

    # 2. Build and encode queries
    print(f"\n[2] Building {N_QUERIES} mixed queries...")
    queries = build_queries()
    print("    Loading MiniLM encoder...")
    enc = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',
                              device='cpu', local_files_only=True)
    print("    Encoding queries...")
    qvecs = enc.encode(queries, convert_to_numpy=True, show_progress_bar=False, batch_size=32)
    qvecs = qvecs.astype('float32')
    qvecs = qvecs / (np.linalg.norm(qvecs, axis=1, keepdims=True) + 1e-10)
    print(f"    Query vectors: {qvecs.shape}")

    # 3. Ground truth
    print(f"\n[3] Computing exact ground truth (k={TOP_K})...")
    gt = np.array([brute_force(qv, embs, k=TOP_K) for qv in qvecs])
    print("    Done")

    # Save temp files for workers
    tmp = Path("/tmp/yp_bench")
    tmp.mkdir(exist_ok=True)
    qvecs_path = str(tmp / "qvecs.npy")
    gt_path = str(tmp / "gt.npy")
    np.save(qvecs_path, qvecs)
    np.save(gt_path, gt)

    # Free the main-process embeddings copy; workers load their own.
    del embs

    # 4. FAISS via subprocess
    print(f"\n[4] FAISS HNSW (subprocess)...")
    faiss_res = run_worker("faiss", EMB_PATH, qvecs_path, gt_path, TOP_K)
    print(f"    Build: {faiss_res['build_s']:.1f}s")
    print(f"    P50: {np.median(faiss_res['latencies_ms']):.2f} ms")
    print(f"    P99: {np.percentile(faiss_res['latencies_ms'], 99):.2f} ms")
    print(f"    R@10: {np.mean(faiss_res['recalls'])*100:.1f}%")

    # 5. hnswlib via subprocess
    print(f"\n[5] hnswlib (subprocess)...")
    hnsw_res = run_worker("hnswlib", EMB_PATH, qvecs_path, gt_path, TOP_K)
    print(f"    Build: {hnsw_res['build_s']:.1f}s")
    print(f"    P50: {np.median(hnsw_res['latencies_ms']):.2f} ms")
    print(f"    P99: {np.percentile(hnsw_res['latencies_ms'], 99):.2f} ms")
    print(f"    R@10: {np.mean(hnsw_res['recalls'])*100:.1f}%")

    # 6. Yellow Phoenix
    print(f"\n[6] Yellow Phoenix (end-to-end, LRU cleared each query)...")
    from yp_bridge import YPEngine
    e = YPEngine()
    pid_map = getattr(e, '_paper_embed_pid_map', {})
    if not pid_map:
        id_map = getattr(e, 'id_map', {})
        pid_map = {pid: idx for idx, pid in id_map.items()}

    yp_lat, yp_rec = [], []
    for i, (q, g) in enumerate(zip(queries, gt)):
        if hasattr(e, '_query_lru'):
            e._query_lru.clear()
        t0 = time.perf_counter()
        results = e.search(q, top_k=TOP_K)
        yp_lat.append((time.perf_counter() - t0) * 1000)

        pred = []
        for r in results:
            if isinstance(r, tuple) and len(r) > 1:
                pid = r[1][0] if isinstance(r[1], tuple) else r[1]
                idx = pid_map.get(pid)
            else:
                idx = pid_map.get(str(r))
            if idx is not None:
                pred.append(idx)

        yp_rec.append(compute_recall(pred, g, k=TOP_K) if len(pred) >= TOP_K else 0.0)
        if (i + 1) % 20 == 0:
            print(f"    {i+1}/{N_QUERIES}")

    print(f"    P50: {np.median(yp_lat):.2f} ms")
    print(f"    P99: {np.percentile(yp_lat, 99):.2f} ms")
    print(f"    R@10: {np.mean(yp_rec)*100:.1f}%")

    # 7. Summary
    print("\n" + "=" * 72)
    print("RESULTS SUMMARY")
    print("=" * 72)
    print(f"{'System':<20} {'P50 (ms)':<12} {'P99 (ms)':<12} {'R@10':<10}")
    print("-" * 72)
    for name, res in [("FAISS-HNSW", faiss_res), ("hnswlib", hnsw_res),
                      ("Yellow Phoenix", {"latencies_ms": yp_lat, "recalls": yp_rec})]:
        print(f"{name:<20} {np.median(res['latencies_ms']):<12.2f} "
              f"{np.percentile(res['latencies_ms'], 99):<12.2f} "
              f"{np.mean(res['recalls'])*100:<10.1f}")
    print("=" * 72)
    print("Notes:")
    print("  • All systems use identical 384-d MiniLM embeddings")
    print("  • Ground truth = exact cosine nearest neighbors")
    print("  • YP = end-to-end text query (includes encode when needed)")
    print("  • Rivals = index search only (pre-encoded vectors)")
    print("  • YP LRU cleared before every query")

    # Save JSON
    out = {
        "n_queries": N_QUERIES,
        "top_k": TOP_K,
        "corpus_size": int(n),
        "embedding_dim": int(dim),
        "systems": {
            "faiss_hnsw": {
                "p50_ms": float(np.median(faiss_res['latencies_ms'])),
                "p99_ms": float(np.percentile(faiss_res['latencies_ms'], 99)),
                "recall_at_10": float(np.mean(faiss_res['recalls'])),
                "build_s": faiss_res['build_s'],
            },
            "hnswlib": {
                "p50_ms": float(np.median(hnsw_res['latencies_ms'])),
                "p99_ms": float(np.percentile(hnsw_res['latencies_ms'], 99)),
                "recall_at_10": float(np.mean(hnsw_res['recalls'])),
                "build_s": hnsw_res['build_s'],
            },
            "yellow_phoenix": {
                "p50_ms": float(np.median(yp_lat)),
                "p99_ms": float(np.percentile(yp_lat, 99)),
                "recall_at_10": float(np.mean(yp_rec)),
            }
        }
    }
    out_path = "/Users/mac/yellow_phoenix/benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n📄 Saved raw results to {out_path}")


if __name__ == "__main__":
    main()
