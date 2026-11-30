#!/usr/bin/env python3
"""
Benchmark ISM flat at 10M scale.
Run after: python3 build_ism_10m_synthetic.py
"""
import time
import numpy as np
from ism_flat_bindings import load_ism_flat


def benchmark(engine, queries=50):
    times = []
    for i in range(queries):
        q = bytes(np.random.randint(0, 256, 64).astype(np.uint8))
        t0 = time.perf_counter()
        r = engine.search_prefix(q, prefix_candidates=1000, top_k=10)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    times.sort()
    n = len(times)
    return {
        "queries": n,
        "p50_ms": times[int(n * 0.50)],
        "p95_ms": times[int(n * 0.95)],
        "p99_ms": times[int(n * 0.99)],
        "min_ms": times[0],
        "max_ms": times[-1],
        "total_s": sum(times) / 1000,
        "qps": n / (sum(times) / 1000),
    }


if __name__ == "__main__":
    print("[+] Loading 10M ISM flat...")
    t0 = time.perf_counter()
    e = load_ism_flat("data/ism_10m_synthetic.bin")
    t1 = time.perf_counter()
    print(f"    Loaded {e.count():,} records in {(t1-t0)*1000:.0f}ms")

    print("[+] Benchmarking...")
    stats = benchmark(e, queries=50)

    print("\n" + "=" * 50)
    print("ISM FLAT 10M SYNTHETIC BENCHMARK")
    print("=" * 50)
    for k, v in stats.items():
        if isinstance(v, float):
            print(f"  {k:12s}: {v:6.2f}")
        else:
            print(f"  {k:12s}: {v}")
    print("=" * 50)

    if stats["p95_ms"] < 100:
        print("[✓] Sub-100ms P95 at 10M — world-class for exact Hamming")
    elif stats["p95_ms"] < 500:
        print("[⚠] Sub-500ms P95 — acceptable, not exceptional")
    else:
        print("[!] >500ms — shard-on-demand recommended")
