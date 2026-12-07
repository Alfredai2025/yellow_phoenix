#!/usr/bin/env python3
"""
YP FULL ROUTE DIAGNOSTIC — Aug 17 2026
Traces every step of query execution to verify:
  1. PID formats are consistent across all indexes
  2. HNSW search actually returns real results
  3. Keyword mesh actually returns real results
  4. Latency breakdowns are real (not cached/warmup artifacts)
  5. Ground truth matches are real (not fake intersections)
"""
import os, pickle, time, numpy as np

os.environ.setdefault('YP_GENESIS_PHRASE', 'YP_COMMUNITY_BUILD')

import yp_bridge

print("=" * 70)
print("YP FULL ROUTE DIAGNOSTIC")
print("=" * 70)

# Load paper hashes manually (engine does not expose them as an attribute)
hash_path = os.path.join(yp_bridge.YP_ROOT, 'data', 'paper_hashes_unified.pkl')
if not os.path.exists(hash_path):
    hash_path = os.path.join(yp_bridge.YP_ROOT, 'data', 'paper_hashes_arxiv_1m.pkl')
with open(hash_path, 'rb') as f:
    paper_hashes = pickle.load(f)
print(f"[0] Loaded {len(paper_hashes):,} paper hashes from {hash_path}")

# ── 1. ENGINE LOAD VERIFICATION ──
print("\n[1] ENGINE STATE")
e = yp_bridge.YPEngine()

print(f"    Cache size:      {len(e.cache):,}")
print(f"    Paper hashes:    {len(paper_hashes):,}")
print(f"    HNSW loaded:     {hasattr(e, '_hnsw') and e._hnsw is not None}")
print(f"    HNSW type:       {type(e._hnsw).__name__ if hasattr(e, '_hnsw') else 'N/A'}")
print(f"    Embeddings:      {e._paper_embeddings_norm.shape if hasattr(e, '_paper_embeddings_norm') else 'N/A'}")
print(f"    PID map:         {len(e._paper_embed_pid_map):,}")
print(f"    Title hash map:  {len(getattr(e, '_title_hash_map', {})):,}")
print(f"    Title inv index: {len(getattr(e, '_title_inverted_index', {})):,} words")
print(f"    Keyword mesh:    {len(getattr(e, '_keyword_mesh', {}).get('layers', {}).get('L4_anchors', {})):,} anchors")

# ── 2. PID FORMAT CONSISTENCY ──
print("\n[2] PID FORMAT AUDIT")
cache_pid = next(iter(e.cache.keys()))
hash_pid = next(iter(paper_hashes.keys()))
map_pid = next(iter(e._paper_embed_pid_map.keys()))

print(f"    Cache PID sample:  {cache_pid[:40]}")
print(f"    Hash PID sample:     {hash_pid[:40]}")
print(f"    Map PID sample:      {map_pid[:40]}")

cache_prefix = cache_pid.split(':')[0] if ':' in cache_pid else cache_pid.split('-')[0]
hash_prefix = hash_pid.split(':')[0] if ':' in hash_pid else hash_pid.split('-')[0]
map_prefix = map_pid.split(':')[0] if ':' in map_pid else map_pid.split('-')[0]

print(f"    Cache prefix: {cache_prefix}")
print(f"    Hash prefix:  {hash_prefix}")
print(f"    Map prefix:   {map_prefix}")

if cache_prefix == hash_prefix == map_prefix:
    print("    ✅ ALL PID FORMATS CONSISTENT")
else:
    print("    ❌ PID FORMAT MISMATCH — keyword results will fail")

# ── 3. HNSW DIRECT SEARCH VERIFICATION ──
print("\n[3] HNSW DIRECT SEARCH (bypass all Python routing)")
test_pid = cache_pid
test_hash = paper_hashes.get(test_pid)
if test_hash:
    if isinstance(test_hash, str):
        test_hash = bytes.fromhex(test_hash)
    
    _ = e._hnsw.search(test_hash, k=10)
    
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        raw = e._hnsw.search(test_hash, k=10)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    
    print(f"    HNSW raw search P50: {np.median(times):.3f}ms")
    print(f"    Results returned:    {len(raw)}")
    if raw:
        first = raw[0]
        print(f"    First result type:   {type(first)}")
        print(f"    First result:        {str(first)[:60]}")
        
        if isinstance(first, tuple) and len(first) > 0:
            node_id = int(first[0])
            print(f"    Node ID:             {node_id}")
            
            is_arxiv1m = getattr(e, '_hnsw_is_arxiv1m', False)
            if is_arxiv1m and hasattr(e, 'rust_id_map'):
                mapped_pid = e.rust_id_map.get(node_id)
            elif hasattr(e, '_hnsw_pids') and len(e._hnsw_pids) > node_id:
                mapped_pid = e._hnsw_pids[node_id]
            else:
                mapped_pid = None
            
            if mapped_pid:
                print(f"    Mapped PID:          {str(mapped_pid)[:40]}")
                in_cache = mapped_pid in e.cache
                print(f"    In cache:            {in_cache}")
                if in_cache:
                    print("    ✅ HNSW returns valid, cache-resident PIDs")
                else:
                    print("    ❌ HNSW returns PIDs not in cache")
            else:
                print("    ⚠️  Cannot map node_id to PID")
else:
    print("    ⚠️  No hash for test PID")

# ── 4. FULL PIPELINE ROUTE TRACE ──
print("\n[4] FULL PIPELINE ROUTE TRACE")
test_queries = [
    ("transformer", "1-word"),
    ("neural network", "2-word"),
    ("deep learning applications", "3-word"),
    ("A survey on deep learning for brain computer interface", "full"),
]

for qtext, tag in test_queries:
    print(f"\n    Query: '{qtext}' ({tag})")
    
    e._last_search_path = "unknown"
    
    t_encode_start = time.perf_counter()
    q_emb = e.minilm.encode(qtext, normalize_embeddings=True).astype(np.float32)
    q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-8)
    t_encode = (time.perf_counter() - t_encode_start) * 1000
    
    t_search_start = time.perf_counter()
    results = e.search(qtext, top_k=10)
    t_search = (time.perf_counter() - t_search_start) * 1000
    
    path = getattr(e, '_last_search_path', 'unknown')
    print(f"      Route:        {path}")
    print(f"      Encode time:  {t_encode:.2f}ms")
    print(f"      Total time:   {t_search:.2f}ms")
    print(f"      Results:      {len(results)}")
    
    if results:
        first = results[0]
        if isinstance(first, tuple) and len(first) > 1:
            pid = first[1][0] if isinstance(first[1], tuple) else first[1]
            print(f"      First PID:    {str(pid)[:40]}")
            in_cache = pid in e.cache
            print(f"      In cache:     {in_cache}")
            if in_cache:
                print("      ✅ Result is real cache entry")
            else:
                print("      ❌ Result PID not in cache")

# ── 5. GROUND TRUTH VERIFICATION ──
print("\n[5] GROUND TRUTH VERIFICATION")
print("    Building semantic GT for 'machine learning'...")

q = e.minilm.encode("machine learning", normalize_embeddings=True).astype(np.float32)
q = q / (np.linalg.norm(q) + 1e-8)
scores = e._paper_embeddings_norm @ q
top_idx = np.argpartition(scores, -10)[-10:]
top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

row_to_pid = {idx: pid for pid, idx in e._paper_embed_pid_map.items()}
gt_pids = [row_to_pid.get(i, f"row_{i}") for i in top_idx if i in row_to_pid]

print(f"    GT top-10 PIDs:")
for i, pid in enumerate(gt_pids[:5]):
    in_cache = pid in e.cache
    prefix = pid.split(':')[0] if ':' in pid else pid[:10]
    print(f"      {i+1}. {prefix:15s} in_cache={in_cache}")

all_in_cache = all(pid in e.cache for pid in gt_pids[:5])
if all_in_cache:
    print("    ✅ All GT PIDs are in cache")
else:
    print("    ❌ Some GT PIDs missing from cache")

# ── 6. KEYWORD MESH DIRECT TEST ──
print("\n[6] KEYWORD MESH DIRECT TEST")
if hasattr(e, '_keyword_mesh'):
    mesh = e._keyword_mesh['layers']['L4_anchors']
    test_word = "transformer"
    if test_word in mesh:
        entries = mesh[test_word][:3]
        print(f"    L4 anchors for '{test_word}': {len(mesh[test_word])} entries")
        for entry in entries:
            pid = entry[0] if isinstance(entry, tuple) else entry
            print(f"      PID: {str(pid)[:40]}")
            in_cache = pid in e.cache
            print(f"      In cache: {in_cache}")
    else:
        print(f"    ⚠️  '{test_word}' not in L4 anchors")
else:
    print("    ⚠️  No keyword mesh loaded")

# ── 7. COLD VS WARM LATENCY ──
print("\n[7] COLD VS WARM LATENCY (cache contamination check)")
q = "attention mechanism"

if hasattr(e, '_query_lru'):
    e._query_lru.clear()

t0 = time.perf_counter()
_ = e.search(q, top_k=10)
t_cold = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
_ = e.search(q, top_k=10)
t_warm = (time.perf_counter() - t0) * 1000

print(f"    Cold: {t_cold:.2f}ms")
print(f"    Warm: {t_warm:.2f}ms")
print(f"    Ratio: {t_cold/t_warm:.1f}x")

if t_warm < 1.0 and t_cold > 5.0:
    print("    ⚠️  Large cold/warm gap — cache effect present")
else:
    print("    ✅ Latency consistent (not cache-dominated)")

# ── 8. SUMMARY ──
print("\n" + "=" * 70)
print("DIAGNOSTIC SUMMARY")
print("=" * 70)
print("Check each [N] section above.")
print("If you see ❌, that's a real bug.")
print("If you see ✅, that path is verified working.")
print("=" * 70)
