#!/usr/bin/env python3
import os, time, pickle
os.environ.setdefault('YP_GENESIS_PHRASE', 'YP_COMMUNITY_BUILD')

import numpy as np
import patch_aug17_v2
import yp_bridge

print(f"search signature: {yp_bridge.YPEngine.search.__code__.co_varnames[:4]}")
print(f"search_with_fallback signature: {yp_bridge.YPEngine.search_with_fallback.__code__.co_varnames[:4]}")

print("\nCreating engine...")
e = yp_bridge.YPEngine()

# Attach paper_hashes for HNSW-only benchmark
print("Loading paper_hashes_unified.pkl...")
with open('data/paper_hashes_unified.pkl', 'rb') as f:
    e.paper_hashes = pickle.load(f)

# Build test_queries: sample (pid, title) from engine cache/title map
print("Building test_queries...")
cache = getattr(e, 'cache', {})
test_queries = [(pid, title) for pid, title in list(cache.items())[:200] if title.strip()]
print(f"Using {len(test_queries)} test queries")

# Build ground-truth helpers
embs_norm = e._paper_embeddings_norm
pid_to_idx = e._paper_embed_pid_map
row_to_pid = {idx: pid for pid, idx in pid_to_idx.items()}

TOP_K = 10
COLD_RUNS = 5
BENCH_RUNS = min(100, len(test_queries))

def gt_pids(title):
    q = e.minilm.encode(title, normalize_embeddings=True).astype(np.float32)
    q = q / (np.linalg.norm(q) + 1e-8)
    scores = embs_norm @ q
    top = np.argpartition(scores, -TOP_K)[-TOP_K:]
    top = top[np.argsort(scores[top])[::-1]]
    return {row_to_pid.get(i, f"row_{i}") for i in top if i in row_to_pid}

def extract_pids(results):
    pids = []
    for r in results:
        if isinstance(r, tuple) and len(r) > 1:
            p = r[1]
            pids.append(p[0] if isinstance(p, tuple) else str(p))
        elif isinstance(r, dict):
            pids.append(r.get('pid', r.get('id', '')))
        else:
            pids.append(str(r))
    return pids

# Smoke tests
print("\nSmoke tests:")
_test = e.search("machine learning", top_k=10)
print(f"  use_hnsw=True  top_k=10 -> {len(_test)} results: {_test[:3]}")
_test_off = e.search("machine learning", top_k=10, use_hnsw=False)
print(f"  use_hnsw=False top_k=10 -> {len(_test_off)} results: {_test_off[:3]}")

# Cold runs
for pid, title in test_queries[:COLD_RUNS]:
    try:
        e.search(title, top_k=TOP_K)
    except Exception:
        pass
    try:
        e.search(title, top_k=TOP_K, use_hnsw=False)
    except Exception:
        pass

# Full pipeline benchmark
from collections import defaultdict
lat, rec = [], defaultdict(list)
for i, (pid, title) in enumerate(test_queries[:BENCH_RUNS]):
    gt = gt_pids(title)
    t0 = time.perf_counter()
    res = e.search(title, top_k=TOP_K)
    t1 = time.perf_counter()
    lat.append((t1 - t0) * 1000)
    pids = extract_pids(res)
    if len(pids) < TOP_K:
        pids += [""] * (TOP_K - len(pids))
    for k in [1, 5, 10]:
        rec[k].append(len(set(pids[:k]) & gt) / k)
    if (i + 1) % 20 == 0:
        print(f"  {i+1}/{BENCH_RUNS}  P50={np.median(lat):.2f}ms  R@1={np.mean(rec[1]):.3f}")

print(f"\n{'='*50}")
print(f"FULL PIPELINE: P50={np.median(lat):.2f}ms  R@1={np.mean(rec[1]):.3f}  R@5={np.mean(rec[5]):.3f}  R@10={np.mean(rec[10]):.3f}")

# HNSW-only benchmark
if hasattr(e, '_hnsw') and e._hnsw is not None:
    hlat, hrec = [], defaultdict(list)
    for i, (pid, title) in enumerate(test_queries[:BENCH_RUNS]):
        gt = gt_pids(title)
        h = e.paper_hashes.get(pid)
        if not h:
            continue
        q = h if isinstance(h, bytes) else bytes.fromhex(h)
        t0 = time.perf_counter()
        try:
            raw = e._hnsw.search(q, k=TOP_K)
        except AttributeError as ex:
            print(f"  HNSW AttributeError at {i}: {ex}")
            break
        t1 = time.perf_counter()
        hlat.append((t1 - t0) * 1000)
        hpids = []
        is_arxiv1m = getattr(e, '_hnsw_is_arxiv1m', False)
        for r in raw:
            if isinstance(r, tuple) and len(r) >= 1:
                node_id = int(r[0])
            elif isinstance(r, dict):
                node_id = int(r.get('id', r.get('node_id', 0)))
            else:
                node_id = int(r)
            if is_arxiv1m:
                pid = getattr(e, 'rust_id_map', {}).get(node_id)
            else:
                pids = getattr(e, '_hnsw_pids', [])
                pid = pids[node_id] if 0 <= node_id < len(pids) else None
            if pid:
                hpids.append(str(pid))
        for k in [1, 5, 10]:
            hrec[k].append(len(set(hpids[:k]) & gt) / k if len(hpids) >= k else 0.0)
        if (i + 1) % 25 == 0:
            print(f"  HNSW {i+1}/{BENCH_RUNS}  P50={np.median(hlat):.2f}ms  R@1={np.mean(hrec[1]):.3f}")

    if hlat:
        print(f"HNSW-ONLY:     P50={np.median(hlat):.2f}ms  R@1={np.mean(hrec[1]):.3f}  R@5={np.mean(hrec[5]):.3f}  R@10={np.mean(hrec[10]):.3f}")
else:
    print("HNSW-ONLY: SKIPPED (no _hnsw handle)")

print(f"{'='*50}")
