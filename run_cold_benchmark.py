#!/usr/bin/env python3
"""Run multiple cold-start queries, each in a fresh subprocess, with progress."""
import subprocess
import sys
import json
import time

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


def run_one(query):
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "cold_benchmark.py", query],
        capture_output=True,
        text=True,
        timeout=600,
    )
    elapsed = (time.perf_counter() - t0) * 1000
    if proc.returncode != 0:
        print(f"ERROR for {query!r}: {proc.stderr[:200]}", file=sys.stderr)
        return None
    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        data["wall_ms"] = elapsed
        return data
    except Exception as e:
        print(f"PARSE ERROR for {query!r}: {e}", file=sys.stderr)
        print(proc.stdout, file=sys.stderr)
        return None


if __name__ == "__main__":
    results = []
    print("=== COLD START BENCHMARK (fresh process per query) ===")
    print()
    for q in queries:
        r = run_one(q)
        if r:
            results.append(r)
            print(f"  {r['total_ms']:>8.2f} ms total | {r['query_ms']:>8.2f} ms query | {r['result_count']:>2} results | {r['query'][:50]}")
            sys.stdout.flush()

    if results:
        total = [t['total_ms'] for t in results]
        query = [t['query_ms'] for t in results]
        print()
        print(f"COLD START SUMMARY ({len(results)} queries, fresh process each)")
        print(f"  Total latency  mean: {sum(total)/len(total):.2f} ms | P50: {sorted(total)[len(total)//2]:.2f} ms | min: {min(total):.2f} ms | max: {max(total):.2f} ms")
        print(f"  Query-only     mean: {sum(query)/len(query):.2f} ms | P50: {sorted(query)[len(query)//2]:.2f} ms | min: {min(query):.2f} ms | max: {max(query):.2f} ms")

        with open("/Users/mac/Desktop/YP_COLD_START_RESULTS.json", "w") as f:
            json.dump(results, f, indent=2)
        print()
        print("Saved raw results to /Users/mac/Desktop/YP_COLD_START_RESULTS.json")
