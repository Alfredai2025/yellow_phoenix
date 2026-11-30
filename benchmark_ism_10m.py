#!/usr/bin/env python3
"""
ISM Flat 10M Scale Benchmark

Builds ISM flat from DB (if needed), loads it, runs benchmark queries.
Reports: P50/P95/P99 latency, throughput (QPS), result counts.

Usage:
    python3 benchmark_ism_10m.py --build --db data/phoenix_arxiv_1m.db --output data/ism_10m.bin
    python3 benchmark_ism_10m.py --benchmark --input data/ism_10m.bin --queries 100
    python3 benchmark_ism_10m.py --build --benchmark --db data/phoenix_arxiv_1m.db --queries 100
"""
import argparse
import time
import random
import struct
import sqlite3
import numpy as np
from pathlib import Path

from build_ism_flat import build_from_sqlite, verify
from ism_flat_bindings import load_ism_flat


QUERIES = [
    "machine learning",
    "neural networks",
    "deep learning",
    "natural language processing",
    "computer vision",
    "reinforcement learning",
    "transformer architecture",
    "graph neural networks",
    "quantum computing",
    "bayesian inference",
    "optimization algorithms",
    "generative models",
    "self-supervised learning",
    "federated learning",
    "causal inference",
    "time series forecasting",
    "anomaly detection",
    "recommendation systems",
    "knowledge graphs",
    "multi-modal learning",
]


def benchmark(engine, queries: list, prefix_candidates: int = 1000, top_k: int = 10):
    """Run benchmark and return latency stats."""
    latencies = []
    result_counts = []

    # Warm-up
    for _ in range(3):
        q = random.choice(queries)
        dummy_hash = bytes(np.random.randint(0, 256, 64).astype(np.uint8))
        engine.search_prefix(dummy_hash, prefix_candidates, top_k)

    # Benchmark
    t_start = time.perf_counter()
    for q in queries:
        # In real usage, you'd encode the query text to a 64-byte hash
        # Here we use random hashes for pure ISM performance testing
        dummy_hash = bytes(np.random.randint(0, 256, 64).astype(np.uint8))

        t0 = time.perf_counter()
        results = engine.search_prefix(dummy_hash, prefix_candidates, top_k)
        t1 = time.perf_counter()

        latencies.append((t1 - t0) * 1000.0)  # ms
        result_counts.append(len(results))

    t_total = time.perf_counter() - t_start
    latencies.sort()
    n = len(latencies)

    stats = {
        "queries": n,
        "total_time_s": round(t_total, 2),
        "qps": round(n / t_total, 1),
        "p50_ms": round(latencies[int(n * 0.50)], 2),
        "p95_ms": round(latencies[int(n * 0.95)], 2),
        "p99_ms": round(latencies[int(n * 0.99)], 2),
        "min_ms": round(latencies[0], 2),
        "max_ms": round(latencies[-1], 2),
        "avg_results": round(sum(result_counts) / n, 1),
    }
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="Build ISM flat from DB")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark")
    parser.add_argument("--db", default="data/phoenix_arxiv_1m.db")
    parser.add_argument("--input", default="data/ism_10m.bin")
    parser.add_argument("--hash-col", default="yp_hash512")
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--prefix-candidates", type=int, default=1000)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    if args.build:
        print(f"[+] Building ISM flat from {args.db}...")
        t0 = time.perf_counter()
        build_from_sqlite(args.db, args.hash_col, args.input)
        t1 = time.perf_counter()
        print(f"[+] Build complete in {t1-t0:.1f}s")
        verify(args.input)

    if args.benchmark:
        print(f"[+] Loading ISM flat: {args.input}")
        t0 = time.perf_counter()
        engine = load_ism_flat(args.input)
        t1 = time.perf_counter()
        count = engine.count()
        print(f"[+] Loaded {count:,} records in {(t1-t0)*1000:.1f}ms")

        print(f"[+] Running {args.queries} benchmark queries...")
        query_list = [random.choice(QUERIES) for _ in range(args.queries)]
        stats = benchmark(engine, query_list, args.prefix_candidates, args.top_k)

        print("\n" + "=" * 50)
        print("ISM FLAT 10M BENCHMARK RESULTS")
        print("=" * 50)
        for k, v in stats.items():
            print(f"  {k:20s}: {v}")
        print("=" * 50)

        # Rough scaling estimate
        if stats["p95_ms"] < 100:
            print("[✓] P95 < 100ms — suitable for interactive search")
        elif stats["p95_ms"] < 500:
            print("[⚠] P95 < 500ms — acceptable for batch/search")
        else:
            print("[!] P95 > 500ms — consider reducing prefix_candidates or sharding")


if __name__ == "__main__":
    main()
