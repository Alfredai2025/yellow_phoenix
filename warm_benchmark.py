#!/usr/bin/env python3
"""
Warm-cache benchmark: single process, multiple queries.
This reproduces the OLD buggy behavior for comparison.
"""
import sys
import time
import json
import os

YP_ROOT = os.path.expanduser("~/yellow_phoenix")
sys.path.insert(0, YP_ROOT)

from yp_bridge import YPEngine

engine = YPEngine()

queries = [
    "attention mechanism in neural networks",
    "graph neural networks for molecular property prediction",
    "transformer architecture explained",
    "reinforcement learning from human feedback",
    "diffusion models for image generation",
    "large language model alignment",
    "bayesian optimization for hyperparameter tuning",
    "self-supervised learning in computer vision",
    "quantum computing for drug discovery",
    "federated learning privacy guarantees",
]


def warm_run():
    times = []
    for q in queries:
        t0 = time.perf_counter()
        result = engine.search(q, top_k=10, use_hnsw=True)
        t1 = time.perf_counter()
        times.append({
            "query": q,
            "ms": (t1 - t0) * 1000,
            "results": len(result) if result else 0,
        })
    return times


if __name__ == "__main__":
    results = warm_run()
    total = sum(r["ms"] for r in results)
    print(f"WARM CACHE BENCHMARK")
    print(f"  Queries: {len(results)}")
    print(f"  Total: {total:.2f} ms")
    print(f"  Mean: {total/len(results):.2f} ms")
    print(f"  P50: {sorted(r['ms'] for r in results)[len(results)//2]:.2f} ms")
    print(f"  Min: {min(r['ms'] for r in results):.2f} ms")
    print(f"  Max: {max(r['ms'] for r in results):.2f} ms")
    print()
    for r in results:
        print(f"  {r['ms']:>8.2f} ms | {r['results']:>2} results | {r['query'][:50]}")
