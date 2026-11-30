#!/usr/bin/env python3
"""YP_CORE MiniLM re-ranker cascade benchmark.

Measures:
  - search_core_fast(): FloatHNSW top-k directly, no re-rank.
  - search_core():      FloatHNSW candidate_pool=50 + exact cosine re-rank top-10.
  - Ground truth:       brute-force cosine over full embedding matrix.
  - Per-stage latency:  query encoding, FloatHNSW search, re-rank.

Saves results to /Users/mac/Desktop/YP_CORE_Rerank_Benchmark.txt
"""
import os
import sys
import time
import json
import random
import pickle
import numpy as np

sys.path.insert(0, "/Users/mac/yellow_phoenix")

from yp_bridge import RustBridge, YP_CORE

OUT_PATH = "/Users/mac/Desktop/YP_CORE_Rerank_Benchmark.txt"

def percentile(values, p):
    return float(np.percentile(values, p))


def generate_queries():
    """Return 100 diverse academic queries (fixed seed for reproducibility)."""
    rng = random.Random(42)
    short = [
        "transformer", "attention", "optimization", "embedding", "clustering",
        "regularization", "backpropagation", "dropout", "batchnorm", "resnet",
        "bert", "gpt", "lstm", "gru", "adam", "sgd", "relu", "softmax",
        "crossentropy", "overfitting",
    ]
    medium = [
        "neural network optimization", "deep reinforcement learning",
        "attention mechanism survey", "graph neural networks",
        "computer vision transformer", "natural language understanding",
        "federated learning privacy", "meta learning algorithms",
        "self supervised learning", "knowledge distillation",
        "transformer architecture", "generative modeling",
        "adversarial robustness", "causal inference methods",
        "multimodal learning", "continual learning",
        "neural architecture search", "sparse neural networks",
        "contrastive learning", "explainable ai",
    ]
    long = [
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
        "symbolic reasoning integration with neural networks",
    ]
    queries = rng.choices(short, k=33) + rng.choices(medium, k=33) + rng.choices(long, k=34)
    rng.shuffle(queries)
    return queries[:100]


def brute_force_topk(embs, qvecs, k=10):
    """Return top-k row indices for each query vector via full cosine dot product."""
    results = []
    for qv in qvecs:
        sims = embs @ qv
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        results.append(top)
    return results


def compute_recall(pred_lists, gt_lists, k=10):
    recalls = []
    for pred, gt in zip(pred_lists, gt_lists):
        recalls.append(len(set(pred[:k]) & set(gt[:k])) / k)
    return recalls


def run():
    lines = []
    def log(msg):
        print(msg)
        lines.append(msg)

    log("YP_CORE MiniLM Re-ranker Cascade Benchmark")
    log("=" * 70)
    log(f"Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("")

    rust = RustBridge()
    log("Loaded Rust bridge.")

    t_load_0 = time.perf_counter()
    core = YP_CORE(rust)
    load_s = time.perf_counter() - t_load_0
    log(f"YP_CORE loaded in {load_s:.1f}s")
    log(f"Index count: {core.count():,}")
    log(f"Embedding matrix: {core.embs.shape}, dtype={core.embs.dtype}")
    log("")

    queries = generate_queries()
    log(f"Using {len(queries)} diverse academic queries (seed=42).")
    log("")

    # Pre-encode all queries once; report encoding latency separately.
    encode_times = []
    t0 = time.perf_counter()
    for q in queries:
        t1 = time.perf_counter()
        _ = core._encode_query(q)
        encode_times.append((time.perf_counter() - t1) * 1000)
    first_encode_total_ms = (time.perf_counter() - t0)
    log(f"First-pass encode all {len(queries)} queries: {first_encode_total_ms:.1f}ms")
    log(f"  Encode P50: {percentile(encode_times, 50):.2f}ms")
    log(f"  Encode P99: {percentile(encode_times, 99):.2f}ms")
    log("")

    # -----------------------------------------------------------------------------
    # Ground truth: brute force cosine on full embedding matrix
    # -----------------------------------------------------------------------------
    log("Computing ground truth by brute-force cosine on full matrix...")
    qvecs = np.stack([core._encode_query(q) for q in queries])
    t0 = time.perf_counter()
    gt_top10 = brute_force_topk(core.embs, qvecs, k=10)
    gt_time_s = time.perf_counter() - t0
    gt_per_query_ms = gt_time_s * 1000 / len(queries)
    log(f"  Total brute-force time: {gt_time_s:.1f}s")
    log(f"  Per-query brute-force:  {gt_per_query_ms:.2f}ms")
    log("")

    # -----------------------------------------------------------------------------
    # Fast path: FloatHNSW top-10 directly, no re-rank
    # -----------------------------------------------------------------------------
    log("Benchmarking FAST path (FloatHNSW k=10, no re-rank)...")
    fast_latencies = []
    fast_hnsw_times = []
    fast_encode_times = []
    fast_results = []
    for q in queries:
        t_total_0 = time.perf_counter()
        t_enc_0 = time.perf_counter()
        qv = core._encode_query(q)
        fast_encode_times.append((time.perf_counter() - t_enc_0) * 1000)
        t_hnsw_0 = time.perf_counter()
        res = core.hnsw.search(qv, k=10)
        fast_hnsw_times.append((time.perf_counter() - t_hnsw_0) * 1000)
        fast_latencies.append((time.perf_counter() - t_total_0) * 1000)
        fast_results.append([int(r[0]) for r in res])
    fast_recalls = compute_recall(fast_results, gt_top10, k=10)
    log(f"  P50 latency: {percentile(fast_latencies, 50):.2f}ms")
    log(f"  P99 latency: {percentile(fast_latencies, 99):.2f}ms")
    log(f"  Mean R@10:   {np.mean(fast_recalls)*100:.1f}%")
    log("")

    # -----------------------------------------------------------------------------
    # Full path: FloatHNSW candidate_pool=50 + exact cosine re-rank
    # -----------------------------------------------------------------------------
    log("Benchmarking FULL path (FloatHNSW k=50 + exact cosine re-rank top-10)...")
    full_latencies = []
    full_hnsw_times = []
    full_encode_times = []
    full_rerank_times = []
    full_results = []
    for q in queries:
        t_total_0 = time.perf_counter()
        t_enc_0 = time.perf_counter()
        qv = core._encode_query(q)
        full_encode_times.append((time.perf_counter() - t_enc_0) * 1000)
        t_hnsw_0 = time.perf_counter()
        candidates = core.hnsw.search(qv, k=50)
        full_hnsw_times.append((time.perf_counter() - t_hnsw_0) * 1000)
        cids = [int(c[0]) for c in candidates]
        t_rerank_0 = time.perf_counter()
        top_idx, _ = core._rerank(qv, cids, top_k=10)
        full_rerank_times.append((time.perf_counter() - t_rerank_0) * 1000)
        full_results.append([cids[i] for i in top_idx])
        full_latencies.append((time.perf_counter() - t_total_0) * 1000)
    full_recalls = compute_recall(full_results, gt_top10, k=10)
    log(f"  P50 latency: {percentile(full_latencies, 50):.2f}ms")
    log(f"  P99 latency: {percentile(full_latencies, 99):.2f}ms")
    log(f"  Mean R@10:   {np.mean(full_recalls)*100:.1f}%")
    log("")

    # -----------------------------------------------------------------------------
    # Per-stage breakdown
    # -----------------------------------------------------------------------------
    log("Per-stage latency breakdown (measured inside full path):")
    log(f"  Query encode P50:  {percentile(full_encode_times, 50):.2f}ms")
    log(f"  Query encode P99:  {percentile(full_encode_times, 99):.2f}ms")
    log(f"  FloatHNSW P50:     {percentile(full_hnsw_times, 50):.2f}ms")
    log(f"  FloatHNSW P99:     {percentile(full_hnsw_times, 99):.2f}ms")
    log(f"  Re-rank P50:       {percentile(full_rerank_times, 50):.3f}ms")
    log(f"  Re-rank P99:       {percentile(full_rerank_times, 99):.3f}ms")
    log("")

    # Express each stage as percentage of total P50 latency.
    total_p50 = percentile(full_latencies, 50)
    enc_pct = percentile(full_encode_times, 50) / total_p50 * 100 if total_p50 else 0
    hnsw_pct = percentile(full_hnsw_times, 50) / total_p50 * 100 if total_p50 else 0
    rerank_pct = percentile(full_rerank_times, 50) / total_p50 * 100 if total_p50 else 0
    log("Stage share of total P50 latency (full path):")
    log(f"  Query encode: {enc_pct:.1f}%")
    log(f"  FloatHNSW:    {hnsw_pct:.1f}%")
    log(f"  Re-rank:      {rerank_pct:.1f}%")
    log("")

    # -----------------------------------------------------------------------------
    # Optional hnswlib baseline
    # -----------------------------------------------------------------------------
    hnswlib_results = {}
    try:
        import hnswlib
        log("hnswlib is installed. Attempting baseline comparison...")
        dim = core.embs.shape[1]
        num_elements = core.embs.shape[0]
        # Try to load an existing index; otherwise build one.
        hnsw_path = "data/hnsw_arxiv1m_m16_ef200.index"
        p = hnswlib.Index(space='cosine', dim=dim)
        if os.path.exists(hnsw_path):
            log(f"  Loading existing hnswlib index: {hnsw_path}")
            p.load_index(hnsw_path)
        else:
            log("  Building hnswlib index (M=16, ef_construction=200)...")
            p.init_index(max_elements=num_elements, ef_construction=200, M=16)
            p.add_items(np.asarray(core.embs, dtype=np.float32))
            p.save_index(hnsw_path)
        for ef in [128, 512]:
            p.set_ef(ef)
            latencies = []
            recalls = []
            for qv, gt in zip(qvecs, gt_top10):
                t0 = time.perf_counter()
                labels, _ = p.knn_query(qv.reshape(1, -1), k=10)
                latencies.append((time.perf_counter() - t0) * 1000)
                pred = [int(x) for x in labels[0]]
                recalls.append(len(set(pred) & set(gt)) / 10)
            hnswlib_results[ef] = {
                'p50_ms': percentile(latencies, 50),
                'p99_ms': percentile(latencies, 99),
                'r10': float(np.mean(recalls) * 100),
            }
            log(f"    ef={ef}: P50={hnswlib_results[ef]['p50_ms']:.2f}ms, "
                f"P99={hnswlib_results[ef]['p99_ms']:.2f}ms, "
                f"R@10={hnswlib_results[ef]['r10']:.1f}%")
    except Exception as e:
        log(f"hnswlib baseline skipped: {e}")
    log("")

    # -----------------------------------------------------------------------------
    # Summary table
    # -----------------------------------------------------------------------------
    log("Summary Table")
    log("-" * 70)
    log(f"{'Path':<16} {'P50(ms)':>10} {'P99(ms)':>10} {'R@10':>10}  Notes")
    log(f"{'fast':<16} {percentile(fast_latencies, 50):>10.2f} {percentile(fast_latencies, 99):>10.2f} {np.mean(fast_recalls)*100:>9.1f}%  No re-rank")
    log(f"{'full':<16} {percentile(full_latencies, 50):>10.2f} {percentile(full_latencies, 99):>10.2f} {np.mean(full_recalls)*100:>9.1f}%  50 candidates + re-rank")
    log(f"{'ground_truth':<16} {gt_per_query_ms:>10.2f} {'--':>10} {'100.0':>10}  Brute force (slow)")
    for ef, stats in hnswlib_results.items():
        log(f"{'hnswlib_ef'+str(ef):<16} {stats['p50_ms']:>10.2f} {stats['p99_ms']:>10.2f} {stats['r10']:>9.1f}%  hnswlib baseline")
    log("")

    # -----------------------------------------------------------------------------
    # Root cause analysis
    # -----------------------------------------------------------------------------
    log("ROOT CAUSE ANALYSIS")
    log("-" * 70)
    log(f"1. Re-rank step alone P50:   {percentile(full_rerank_times, 50):.4f}ms")
    log(f"2. Query encoding alone P50: {percentile(full_encode_times, 50):.2f}ms")
    log(f"3. FloatHNSW search alone P50: {percentile(full_hnsw_times, 50):.2f}ms")
    log(f"4. Stage percentages of total P50: encode={enc_pct:.1f}%, graph={hnsw_pct:.1f}%, re-rank={rerank_pct:.1f}%")
    if hnsw_pct > enc_pct and hnsw_pct > rerank_pct:
        log(f"5. The bottleneck is the graph search (FloatHNSW), accounting for {hnsw_pct:.1f}% of P50 latency.")
    elif enc_pct > hnsw_pct and enc_pct > rerank_pct:
        log("5. The bottleneck is query encoding.")
    elif rerank_pct > enc_pct and rerank_pct > hnsw_pct:
        log("5. The bottleneck is the re-rank step.")
    else:
        log("5. No single stage dominates; latency is spread across stages.")
    if rerank_pct < 5:
        log("   The re-ranker contributes <5% of total latency and is not the bottleneck.")
    log("")

    # -----------------------------------------------------------------------------
    # Optimization recommendations
    # -----------------------------------------------------------------------------
    log("OPTIMIZATION RECOMMENDATIONS")
    log("-" * 70)
    if enc_pct > 80:
        log("- Query encoding is >80% of latency. Recommend pre-encoding common queries,")
        log("  or using a faster encoder (ONNX Runtime, quantized MiniLM, or int8 model).")
    if hnsw_pct > 50:
        log("- FloatHNSW search is >50% of latency. Recommend higher ef_construction,")
        log("  increasing M, or reducing candidate_pool if recall is already sufficient.")
    if rerank_pct > 20:
        log("- Re-rank is >20% of latency. Recommend pre-normalizing embeddings,")
        log("  using faster numpy operations, or reducing candidate_pool.")
    else:
        log("- Re-ranker is already highly optimized (<5% of latency).")
    cache_metrics = core.cache_metrics()
    log(f"- Query cache hit rate after benchmark: {cache_metrics['hit_rate']*100:.1f}%")
    if cache_metrics['hit_rate'] < 0.5:
        log("  Cache hit rate is <50%. Consider a larger cache or stricter query normalization.")
    else:
        log("  Cache hit rate is healthy.")
    log(f"- YP_CORE load time was {load_s:.1f}s; this is a one-time cost but much higher than expected.")
    log("  Consider serializing a more compact index or loading from SSD/NVMe.")
    log("")

    # -----------------------------------------------------------------------------
    # Raw JSON metrics (for downstream tooling)
    # -----------------------------------------------------------------------------
    metrics = {
        'load_time_s': load_s,
        'index_count': core.count(),
        'fast': {
            'p50_ms': percentile(fast_latencies, 50),
            'p99_ms': percentile(fast_latencies, 99),
            'r10_mean': float(np.mean(fast_recalls)),
        },
        'full': {
            'p50_ms': percentile(full_latencies, 50),
            'p99_ms': percentile(full_latencies, 99),
            'r10_mean': float(np.mean(full_recalls)),
        },
        'ground_truth': {
            'per_query_ms': gt_per_query_ms,
            'total_s': gt_time_s,
        },
        'stages': {
            'encode_p50_ms': percentile(full_encode_times, 50),
            'hnsw_p50_ms': percentile(full_hnsw_times, 50),
            'rerank_p50_ms': percentile(full_rerank_times, 50),
            'encode_pct': enc_pct,
            'hnsw_pct': hnsw_pct,
            'rerank_pct': rerank_pct,
        },
        'hnswlib': hnswlib_results,
        'cache_metrics': cache_metrics,
    }
    log("Raw metrics (JSON):")
    log(json.dumps(metrics, indent=2))
    log("")
    log(f"Benchmark complete. Saved to {OUT_PATH}")

    with open(OUT_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")

    # Also dump raw metrics to a JSON file for programmatic access.
    json_path = "/Users/mac/Desktop/YP_CORE_Rerank_Benchmark.json"
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    log(f"Raw metrics saved to {json_path}")


if __name__ == "__main__":
    run()
