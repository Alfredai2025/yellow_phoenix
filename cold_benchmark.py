#!/usr/bin/env python3
"""
Cold-start benchmark for Yellow Phoenix.
Each query runs in a fresh process — no warm caches, no LRU, no embeddings cached.
"""
import sys
import time
import json
import os

# Force cold start: clear any module-level caches by re-importing fresh
YP_ROOT = os.path.expanduser("~/yellow_phoenix")
sys.path.insert(0, YP_ROOT)


def cold_query(query_text, top_k=10):
    """Load engine fresh, run ONE query, return latency and result count."""
    t_start = time.perf_counter()

    # Fresh import = no module-level caches from previous runs
    from yp_bridge import YPEngine

    t_import = time.perf_counter()

    engine = YPEngine()

    t_init = time.perf_counter()

    result = engine.search(query_text, top_k=top_k, use_hnsw=True)

    t_query = time.perf_counter()

    return {
        "query": query_text,
        "total_ms": (t_query - t_start) * 1000,
        "import_ms": (t_import - t_start) * 1000,
        "init_ms": (t_init - t_import) * 1000,
        "query_ms": (t_query - t_init) * 1000,
        "result_count": len(result) if result else 0,
        "top_score": result[0][0] if result else 0.0,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 cold_benchmark.py '<query>' [top_k]", file=sys.stderr)
        sys.exit(1)

    query = sys.argv[1]
    top_k = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    result = cold_query(query, top_k)
    print(json.dumps(result))
