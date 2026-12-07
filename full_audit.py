#!/usr/bin/env python3
"""
YP COMPLETE AUDIT — Aug 17 2026
Verifies: mmap, scaling, cache isolation, path correctness, result validity
"""
import os, sys, time, tracemalloc, psutil, numpy as np, ctypes

os.environ.setdefault('YP_GENESIS_PHRASE', 'YP_COMMUNITY_BUILD')

print("=" * 70)
print("YELLOW PHOENIX COMPLETE AUDIT")
print("=" * 70)

# ── 1. IMPORT & MEMORY BASELINE ──
print("\n[1] IMPORT ENGINE + MEMORY BASELINE")
tracemalloc.start()
import yp_bridge
proc = psutil.Process()
baseline_rss = proc.memory_info().rss / (1024**3)
print(f"    Python RSS before engine: {baseline_rss:.2f} GB")

e = yp_bridge.YPEngine()
post_rss = proc.memory_info().rss / (1024**3)
print(f"    Python RSS after engine:  {post_rss:.2f} GB")
print(f"    Engine delta:             {post_rss - baseline_rss:.2f} GB")

# ── 2. VERIFY MMAP USAGE ──
print("\n[2] MMAP VERIFICATION")
mmap_found = False
for f in os.listdir('/proc/self/fd') if os.path.exists('/proc/self/fd') else []:
    try:
        link = os.readlink(f'/proc/self/fd/{f}')
        if 'paper_embeddings' in link or 'binary_hnsw' in link:
            print(f"    ✅ MMAP fd {f}: {link}")
            mmap_found = True
    except:
        pass

# macOS fallback: check memory-mapped regions via vmmap
if not mmap_found and sys.platform == 'darwin':
    import subprocess
    try:
        out = subprocess.check_output(['vmmap', str(os.getpid())], text=True, stderr=subprocess.DEVNULL)
        for line in out.split('\n'):
            if 'paper_embeddings' in line or 'binary_hnsw' in line:
                print(f"    ✅ MMAP (macOS): {line.strip()}")
                mmap_found = True
    except:
        pass

# Check numpy array for mmap
if hasattr(e, '_paper_embeddings_norm'):
    arr = e._paper_embeddings_norm
    print(f"    Embeddings array: shape={arr.shape}, dtype={arr.dtype}")
    print(f"    Array flags: {arr.flags}")
    if hasattr(arr, 'filename'):
        print(f"    ✅ np.memmap filename: {arr.filename}")
        mmap_found = True
    else:
        print(f"    ⚠️  Not a np.memmap — loaded into RAM")

if not mmap_found:
    print("    ❌ NO MMAP EVIDENCE FOUND")

# ── 3. DATA CONSISTENCY AUDIT ──
print("\n[3] DATA CONSISTENCY AUDIT")
checks = {
    'cache': len(e.cache),
    'paper_hashes': len(getattr(e, 'paper_hashes', {})),
    'embeddings_shape': e._paper_embeddings_norm.shape if hasattr(e, '_paper_embeddings_norm') else None,
    'pid_map': len(e._paper_embed_pid_map),
    'title_hash_map': len(getattr(e, '_title_hash_map', {})),
    'title_inv_index': len(getattr(e, '_title_inverted_index', {})),
    'hnsw_nodes': e._hnsw.count() if hasattr(e, '_hnsw') and e._hnsw else 0,
}

for k, v in checks.items():
    print(f"    {k:20s}: {v}")

# Verify all PIDs in cache are in hash map
cache_pids = set(e.cache.keys())
hash_pids = set(getattr(e, 'paper_hashes', {}).keys())
missing_hashes = cache_pids - hash_pids
print(f"    PIDs in cache but not hashes: {len(missing_hashes):,}")
if missing_hashes:
    print(f"    ⚠️  Sample missing: {list(missing_hashes)[:3]}")

# Verify embedding map matches
map_pids = set(e._paper_embed_pid_map.keys())
missing_map = cache_pids - map_pids
print(f"    PIDs in cache but not embed_map: {len(missing_map):,}")

# ── 4. PATH ISOLATION AUDIT ──
print("\n[4] PATH ISOLATION — Does 1-word actually bypass MiniLM?")

# Patch MiniLM.encode to detect calls
orig_encode = e.minilm.encode
encode_calls = []
def tracking_encode(*args, **kwargs):
    encode_calls.append(args[0] if args else 'unknown')
    return orig_encode(*args, **kwargs)
e.minilm.encode = tracking_encode

# Clear caches
if hasattr(e, '_query_lru'):
    e._query_lru.clear()

# 1-word query
encode_calls.clear()
_ = e.search("transformer", top_k=10)
print(f"    1-word 'transformer': MiniLM.encode called {len(encode_calls)} times")
if len(encode_calls) == 0:
    print("    ✅ 1-word bypasses MiniLM COMPLETELY")
else:
    print(f"    ❌ 1-word STILL calls MiniLM! Calls: {encode_calls}")

# 2-word query
encode_calls.clear()
_ = e.search("neural network", top_k=10)
print(f"    2-word 'neural network': MiniLM.encode called {len(encode_calls)} times")
if len(encode_calls) == 0:
    print("    ✅ 2-word bypasses MiniLM COMPLETELY")
else:
    print(f"    ❌ 2-word STILL calls MiniLM!")

# Full sentence
encode_calls.clear()
_ = e.search("machine learning", top_k=10)
print(f"    full 'machine learning': MiniLM.encode called {len(encode_calls)} times")
if len(encode_calls) > 0:
    print("    ✅ Full sentence uses MiniLM (expected)")
else:
    print("    ⚠️  Full sentence bypasses MiniLM — unexpected")

# Restore
e.minilm.encode = orig_encode

# ── 5. CACHE CONTAMINATION AUDIT ──
print("\n[5] CACHE CONTAMINATION CHECK")

def cold_latency(query, n=3):
    times = []
    for _ in range(n):
        if hasattr(e, '_query_lru'):
            e._query_lru.clear()
        t0 = time.perf_counter()
        _ = e.search(query, top_k=10)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    return times

# 1-word cold/warm
cold_1w = cold_latency("transformer", n=3)
print(f"    1-word cold runs: {cold_1w}")
if max(cold_1w) < 10:
    print("    ✅ Consistent (no cache inflation)")
else:
    print("    ⚠️  Variable — cache or warm-up effect")

# Full sentence cold/warm
cold_full = cold_latency("A survey on deep learning", n=3)
print(f"    Full cold runs: {cold_full}")
ratio = max(cold_full) / min(cold_full) if min(cold_full) > 0 else 0
print(f"    Cold/warm ratio: {ratio:.1f}x")
if ratio > 10:
    print("    ❌ MASSIVE cache contamination — first run is not real")
elif ratio > 2:
    print("    ⚠️  Some cache/warmup effect")
else:
    print("    ✅ Consistent latencies")

# ── 6. HNSW DIRECT QUERY AUDIT ──
print("\n[6] HNSW DIRECT QUERY VALIDITY")
if hasattr(e, '_hnsw') and e._hnsw:
    # Get a known hash
    test_pid = list(e.paper_hashes.keys())[0]
    test_hash = e.paper_hashes[test_pid]
    if isinstance(test_hash, str):
        test_hash = bytes.fromhex(test_hash)
    
    # Query HNSW
    raw = e._hnsw.search(test_hash, k=5)
    print(f"    HNSW returned {len(raw)} results")
    
    # Check node IDs are valid
    valid_nodes = 0
    for r in raw:
        node_id = int(r[0]) if isinstance(r, tuple) else int(r)
        if node_id < e._hnsw.count():
            valid_nodes += 1
    print(f"    Valid node IDs: {valid_nodes}/{len(raw)}")
    if valid_nodes == len(raw):
        print("    ✅ HNSW returns valid node IDs")
    else:
        print("    ❌ HNSW returns garbage node IDs")
else:
    print("    ❌ HNSW not available")

# ── 7. SCALING STRESS TEST ──
print("\n[7] SCALING STRESS TEST")
stress_queries = [
    "transformer", "attention", "embedding", "clustering",
    "neural network", "language model", "deep learning",
    "reinforcement learning", "computer vision", "data mining"
]

# Measure throughput
start = time.perf_counter()
for q in stress_queries:
    if hasattr(e, '_query_lru'):
        e._query_lru.clear()
    _ = e.search(q, top_k=10)
elapsed = time.perf_counter() - start
throughput = len(stress_queries) / elapsed
print(f"    10 cold queries in {elapsed:.2f}s = {throughput:.1f} QPS")

# Memory after stress
stress_rss = proc.memory_info().rss / (1024**3)
print(f"    RSS after stress: {stress_rss:.2f} GB")
if stress_rss > post_rss + 1.0:
    print("    ⚠️  Memory grew >1GB during stress — possible leak")
else:
    print("    ✅ Memory stable")

# ── 8. RESULT VALIDITY AUDIT ──
print("\n[8] RESULT VALIDITY")
for q in ["transformer", "neural network"]:
    res = e.search(q, top_k=10)
    print(f"    Query '{q}':")
    for i, r in enumerate(res[:3]):
        if isinstance(r, tuple) and len(r) > 1:
            pid = r[1][0] if isinstance(r[1], tuple) else r[1]
            title = e.cache.get(pid, "NOT IN CACHE")
            print(f"      {i+1}. {str(pid)[:40]} | {title[:50]}")
            if pid not in e.cache:
                print(f"         ❌ PID NOT IN CACHE")
        else:
            print(f"      {i+1}. Malformed result: {r}")

# ── 9. SUMMARY ──
print("\n" + "=" * 70)
print("AUDIT SUMMARY")
print("=" * 70)
print("Check each section above for ❌/⚠️/✅")
print("\nKey claims to verify:")
print("  1. MMAP: Look for ✅ in section [2]")
print("  2. 1-word bypasses MiniLM: Look for ✅ in section [4]")
print("  3. No cache contamination: Look for ✅ in section [5]")
print("  4. HNSW valid: Look for ✅ in section [6]")
print("  5. Memory stable: Look for ✅ in section [7]")
print("  6. Results valid: Look for ✅ in section [8]")
print("=" * 70)
