#!/usr/bin/env python3
"""Phase 3 scale test: synthetic 10K/50K inserts into Rust unified mesh + query latency."""
import time, random, os, sys, json, ctypes
from pathlib import Path
import numpy as np

YP_ROOT = Path.home() / "yellow_phoenix"
os.chdir(YP_ROOT)
sys.path.insert(0, str(YP_ROOT))

print("=" * 70)
print("PHASE 3 SCALE TEST — Rust Unified Mesh (10K / 50K synthetic papers)")
print("=" * 70)

print("\n[1/3] Loading YPEngine...")
from yp_bridge import YPEngine
engine = YPEngine()
bridge = engine.rust
HANDLE = bridge.mesh  # unified HybridMesh handle (capacity 100k)
print(f"      ✓ Loaded (unified mesh handle={HANDLE})")

# ── Helpers ───────────────────────────────────────────────────────────
def rand_hash512():
    return ''.join(random.choice('0123456789abcdef') for _ in range(128))

def make_papers(n):
    return [(f"synth title {i}", rand_hash512()) for i in range(n)]

def query_unified_512(handle, hash_hex, top_k=10):
    """Direct FFI call to yp_unified_mesh_query_512."""
    func = bridge.available["yp_unified_mesh_query_512"]
    h = hash_hex.encode('utf-8')
    ptr = func(handle, h, len(h), top_k)
    if not ptr:
        return []
    s = ctypes.c_char_p(ptr).value
    if "yp_free_string" in bridge.available:
        bridge.lib.yp_free_string(ptr)
    if not s:
        return []
    raw = s.decode('utf-8', errors='ignore') if isinstance(s, bytes) else s
    try:
        data = json.loads(raw)
        return [(r['id'], r.get('score', 0.0)) for r in data.get('results', [])]
    except Exception:
        return []

# ── Warm-up ───────────────────────────────────────────────────────────
print("\n[2/3] Warming up unified mesh with a small batch...")
warm = make_papers(100)
bridge.yp_unified_mesh_insert_batch(HANDLE, warm)
bridge.yp_unified_mesh_build_edges(HANDLE, max_edges=8)
probe = query_unified_512(HANDLE, warm[0][1], top_k=5)
print(f"      warm-up query returned {len(probe)} result(s) for first inserted hash")

# ── Scale runs ────────────────────────────────────────────────────────
results = []
for target in [10_000, 50_000]:
    print(f"\n--- Target: {target:,} synthetic papers ---")
    papers = make_papers(target)

    # Batch insert
    t0 = time.perf_counter()
    rc = bridge.yp_unified_mesh_insert_batch(HANDLE, papers)
    t1 = time.perf_counter()
    insert_time = t1 - t0
    print(f"  yp_unified_mesh_insert_batch rc={rc}")
    print(f"  Insert time: {insert_time:.3f}s  ({target/insert_time:,.0f} papers/s)  ({insert_time/target*1e6:.1f} µs/paper)")

    # Build / refresh edges
    t0 = time.perf_counter()
    bridge.yp_unified_mesh_build_edges(HANDLE, max_edges=8)
    t1 = time.perf_counter()
    print(f"  Build edges time: {(t1-t0)*1e3:.1f} ms")

    # Verify a sample hash returns results
    sample = query_unified_512(HANDLE, papers[0][1], top_k=5)
    print(f"  Sample query result count: {len(sample)}")

    # Unified mesh query latency — exact-ish hashes we inserted
    n_query = 1000
    query_times = []
    for _ in range(n_query):
        h = random.choice(papers)[1]
        t0 = time.perf_counter()
        query_unified_512(HANDLE, h, top_k=10)
        t1 = time.perf_counter()
        query_times.append((t1 - t0) * 1e6)
    qt = np.array(query_times)
    print(f"  Unified mesh query P50: {np.percentile(qt, 50):.1f} µs")
    print(f"  Unified mesh query P95: {np.percentile(qt, 95):.1f} µs")
    print(f"  Unified mesh query P99: {np.percentile(qt, 99):.1f} µs")
    print(f"  Unified mesh query mean: {qt.mean():.1f} µs")

    # Full-engine short-query latency (keyword mesh path, scale should not affect it)
    short_queries = ["transformer", "neural network", "deep learning",
                     "reinforcement learning", "gradient descent"]
    full_times = []
    for q in short_queries:
        t0 = time.perf_counter()
        engine.search(q, top_k=10)
        t1 = time.perf_counter()
        full_times.append((t1 - t0) * 1e6)
    ft = np.array(full_times)
    print(f"  engine.search short-query P50: {np.percentile(ft, 50):.1f} µs")
    print(f"  engine.search short-query P95: {np.percentile(ft, 95):.1f} µs")
    print(f"  engine.search short-query mean: {ft.mean():.1f} µs")

    results.append({
        "target": target,
        "insert_time_s": insert_time,
        "papers_per_s": target/insert_time,
        "query_p50_us": float(np.percentile(qt, 50)),
        "query_p95_us": float(np.percentile(qt, 95)),
        "query_p99_us": float(np.percentile(qt, 99)),
        "query_mean_us": float(qt.mean()),
        "full_p50_us": float(np.percentile(ft, 50)),
        "full_p95_us": float(np.percentile(ft, 95)),
        "full_mean_us": float(ft.mean()),
    })

# ── Summary ───────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
for r in results:
    print(f"{r['target']:,} papers:  "
          f"insert={r['insert_time_s']:.3f}s ({r['papers_per_s']:,.0f}/s) | "
          f"unified_query P50={r['query_p50_us']:.1f}µs P95={r['query_p95_us']:.1f}µs | "
          f"engine.search P50={r['full_p50_us']:.1f}µs P95={r['full_p95_us']:.1f}µs")

out = Path("/tmp/phase3_unified_mesh_results.json")
out.write_text(json.dumps(results, indent=2))
print(f"\nSaved raw results to {out}")
print("Done.")
