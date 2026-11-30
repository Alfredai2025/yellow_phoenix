#!/usr/bin/env python3
"""
YP vs Rivals Benchmark — Isolated Processes
FAISS and hnswlib run in clean child processes to avoid BLAS conflicts.
"""
import json, numpy as np, time, os, sys, random, multiprocessing
from pathlib import Path

sys.path.insert(0, '/Users/mac/yellow_phoenix')
from yp_bridge import YPEngine
from sentence_transformers import SentenceTransformer

EMB_PATH = "/Users/mac/yellow_phoenix/data/paper_embeddings_unified.npy"
N_QUERIES = 100
TOP_K = 10
SEED = 42

SHORT = ["transformer","attention","optimization","embedding","clustering",
         "regularization","backpropagation","dropout","batchnorm","resnet",
         "bert","gpt","lstm","gru","adam","sgd","relu","softmax","crossentropy","overfitting"]
MEDIUM = ["neural network optimization","deep reinforcement learning",
          "attention mechanism survey","graph neural networks",
          "computer vision transformer","natural language understanding",
          "federated learning privacy","meta learning algorithms",
          "self supervised learning","knowledge distillation",
          "transformer architecture","generative modeling",
          "adversarial robustness","causal inference methods",
          "multimodal learning","continual learning",
          "neural architecture search","sparse neural networks",
          "contrastive learning","explainable ai"]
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

# ── WORKER: FAISS ───────────────────────────────────────────────────
def run_faiss(args):
    emb_path, qvecs_path, gt_path, top_k = args
    import faiss
    embs = np.load(emb_path).astype('float32')
    qvecs = np.load(qvecs_path).astype('float32')
    gt = np.load(gt_path)
    n, dim = embs.shape
    
    index = faiss.IndexHNSWFlat(dim, 16)
    index.hnsw.efConstruction = 200
    index.add(embs)
    index.hnsw.efSearch = 128
    
    latencies, recalls = [], []
    for qv, g in zip(qvecs, gt):
        t0 = time.perf_counter()
        _, I = index.search(qv.reshape(1,-1), top_k)
        latencies.append((time.perf_counter()-t0)*1000)
        recalls.append(compute_recall(I[0], g, k=top_k))
    return {"latencies": latencies, "recalls": recalls}

# ── WORKER: hnswlib ─────────────────────────────────────────────────
def run_hnswlib(args):
    emb_path, qvecs_path, gt_path, top_k = args
    import hnswlib
    embs = np.load(emb_path).astype('float32')
    qvecs = np.load(qvecs_path).astype('float32')
    gt = np.load(gt_path)
    n, dim = embs.shape
    
    index = hnswlib.Index(space='cosine', dim=dim)
    index.init_index(max_elements=n+10000, ef_construction=200, M=16)
    index.add_items(embs)
    index.set_ef(128)
    
    latencies, recalls = [], []
    for qv, g in zip(qvecs, gt):
        t0 = time.perf_counter()
        labels, _ = index.knn_query(qv, k=top_k)
        latencies.append((time.perf_counter()-t0)*1000)
        recalls.append(compute_recall(labels[0], g, k=top_k))
    return {"latencies": latencies, "recalls": recalls}

# ── MAIN ────────────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print("YELLOW PHOENIX vs RIVALS BENCHMARK (multiprocessing)")
    print("=" * 70)
    
    # 1. Load embeddings
    print("\n[1] Loading embeddings...")
    embs = np.load(EMB_PATH).astype('float32')
    n, dim = embs.shape
    print(f"    {n:,} x {dim}")
    
    # 2. Encode queries
    print("\n[2] Encoding queries with MiniLM...")
    queries = build_queries()
    enc = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',
                              device='cpu', local_files_only=True)
    qvecs = enc.encode(queries, convert_to_numpy=True, show_progress_bar=False)
    qvecs = qvecs.astype('float32')
    qvecs = qvecs / (np.linalg.norm(qvecs, axis=1, keepdims=True) + 1e-10)
    print(f"    {qvecs.shape}")
    
    # 3. Ground truth
    print(f"\n[3] Computing exact ground truth (k={TOP_K})...")
    gt = np.array([brute_force(qv, embs, k=TOP_K) for qv in qvecs])
    print("    Done")
    
    # Save temp files for workers
    tmp = Path("/tmp/yp_bench")
    tmp.mkdir(exist_ok=True)
    np.save(tmp / "qvecs.npy", qvecs)
    np.save(tmp / "gt.npy", gt)
    # Don't save embs — workers load from EMB_PATH directly
    
    # 4. FAISS in isolated process
    print(f"\n[4] FAISS HNSW (isolated process)...")
    with multiprocessing.Pool(1) as pool:
        faiss_res = pool.map(run_faiss, [(EMB_PATH, str(tmp/"qvecs.npy"),
                                          str(tmp/"gt.npy"), TOP_K)])[0]
    print(f"    P50: {np.median(faiss_res['latencies']):.2f} ms")
    print(f"    P99: {np.percentile(faiss_res['latencies'], 99):.2f} ms")
    print(f"    R@10: {np.mean(faiss_res['recalls'])*100:.1f}%")
    
    # 5. hnswlib in isolated process
    print(f"\n[5] hnswlib (isolated process)...")
    with multiprocessing.Pool(1) as pool:
        hnsw_res = pool.map(run_hnswlib, [(EMB_PATH, str(tmp/"qvecs.npy"),
                                           str(tmp/"gt.npy"), TOP_K)])[0]
    print(f"    P50: {np.median(hnsw_res['latencies']):.2f} ms")
    print(f"    P99: {np.percentile(hnsw_res['latencies'], 99):.2f} ms")
    print(f"    R@10: {np.mean(hnsw_res['recalls'])*100:.1f}%")
    
    # 6. Yellow Phoenix
    print(f"\n[6] Yellow Phoenix (end-to-end)...")
    e = YPEngine()
    pid_map = getattr(e, '_paper_embed_pid_map', {})
    if not pid_map:
        id_map = getattr(e, 'id_map', {})
        pid_map = {pid: idx for idx, pid in id_map.items()}
    
    yp_lat, yp_rec = [], []
    for q, g in zip(queries, gt):
        if hasattr(e, '_query_lru'):
            e._query_lru.clear()
        t0 = time.perf_counter()
        results = e.search(q, top_k=TOP_K)
        yp_lat.append((time.perf_counter()-t0)*1000)
        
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
        if len(yp_lat) % 20 == 0:
            print(f"    {len(yp_lat)}/{N_QUERIES}")
    
    print(f"    P50: {np.median(yp_lat):.2f} ms")
    print(f"    P99: {np.percentile(yp_lat, 99):.2f} ms")
    print(f"    R@10: {np.mean(yp_rec)*100:.1f}%")
    
    # 7. Summary
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"{'System':<20} {'P50 (ms)':<12} {'P99 (ms)':<12} {'R@10':<10}")
    print("-" * 70)
    for name, res in [("FAISS-HNSW", faiss_res), ("hnswlib", hnsw_res),
                      ("Yellow Phoenix", {"latencies": yp_lat, "recalls": yp_rec})]:
        print(f"{name:<20} {np.median(res['latencies']):<12.2f} "
              f"{np.percentile(res['latencies'], 99):<12.2f} "
              f"{np.mean(res['recalls'])*100:<10.1f}")
    print("=" * 70)
    print("Notes:")
    print("  • All systems use identical 384-d MiniLM embeddings")
    print("  • Ground truth = exact cosine nearest neighbors")
    print("  • YP = end-to-end text query (includes encode when needed)")
    print("  • Rivals = index search only (pre-encoded vectors)")
    print("  • YP LRU cleared before every query")
    
    # Save JSON
    out = {
        "n_queries": N_QUERIES, "top_k": TOP_K,
        "corpus_size": int(n), "embedding_dim": int(dim),
        "systems": {
            "faiss_hnsw": {"p50": float(np.median(faiss_res['latencies'])),
                          "p99": float(np.percentile(faiss_res['latencies'], 99)),
                          "recall": float(np.mean(faiss_res['recalls']))},
            "hnswlib": {"p50": float(np.median(hnsw_res['latencies'])),
                       "p99": float(np.percentile(hnsw_res['latencies'], 99)),
                       "recall": float(np.mean(hnsw_res['recalls']))},
            "yellow_phoenix": {"p50": float(np.median(yp_lat)),
                              "p99": float(np.percentile(yp_lat, 99)),
                              "recall": float(np.mean(yp_rec))}
        }
    }
    with open("/Users/mac/yellow_phoenix/benchmark_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n📄 Saved to benchmark_results.json")

if __name__ == "__main__":
    main()
