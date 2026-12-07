#!/usr/bin/env python3
import os, time, numpy as np
from collections import defaultdict
os.environ.setdefault('YP_GENESIS_PHRASE', 'YP_COMMUNITY_BUILD')

import yp_bridge

print('Creating engine...')
e = yp_bridge.YPEngine()

TOP_K = 10
embs_norm = e._paper_embeddings_norm
pid_to_idx = e._paper_embed_pid_map
row_to_pid = {idx: pid for pid, idx in pid_to_idx.items()}

def gt_pids(query_text):
    q = e.minilm.encode(query_text, normalize_embeddings=True).astype(np.float32)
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

queries = [
    ("transformer", "1-word"),
    ("neural network", "2-word"),
    ("language model", "2-word"),
    ("deep learning applications", "3-word"),
    ("A survey on deep learning for brain computer interface", "full sentence"),
]

print(f"\n{'='*60}")
for qtext, tag in queries:
    gt = gt_pids(qtext)
    t0 = time.perf_counter()
    res = e.search(qtext, top_k=TOP_K)
    t1 = time.perf_counter()
    pids = extract_pids(res)
    r1 = len(set(pids[:1]) & gt) / 1
    r5 = len(set(pids[:5]) & gt) / 5
    r10 = len(set(pids[:10]) & gt) / 10
    print(f"[{tag:14s}] {qtext[:45]:45s}  P50={(t1-t0)*1000:6.2f}ms  R@1={r1:.2f}  R@5={r5:.2f}  R@10={r10:.2f}")

# Benchmark over sampled titles by word count
print(f"\n{'='*60}")
print("Sampled title-query benchmark by word count")
cache_items = list(e.cache.items())
np.random.seed(42)
np.random.shuffle(cache_items)
by_len = defaultdict(list)
for pid, title in cache_items:
    if not title or not title.strip():
        continue
    n = len(title.strip().split())
    if n <= 1:
        bucket = '1-word'
    elif n == 2:
        bucket = '2-word'
    elif n <= 5:
        bucket = '3-5-word'
    else:
        bucket = '6+ word'
    if len(by_len[bucket]) < 50:
        by_len[bucket].append((pid, title))
    if all(len(v) >= 50 for v in by_len.values()):
        break

for bucket, items in sorted(by_len.items()):
    lat, r1s, r5s, r10s = [], [], [], []
    for pid, title in items:
        gt = gt_pids(title)
        t0 = time.perf_counter()
        res = e.search(title, top_k=TOP_K)
        t1 = time.perf_counter()
        pids = extract_pids(res)
        lat.append((t1 - t0) * 1000)
        r1s.append(len(set(pids[:1]) & gt) / 1)
        r5s.append(len(set(pids[:5]) & gt) / 5)
        r10s.append(len(set(pids[:10]) & gt) / 10)
    print(f"[{bucket:14s}] n={len(lat):3d}  P50={np.median(lat):6.2f}ms  R@1={np.mean(r1s):.3f}  R@5={np.mean(r5s):.3f}  R@10={np.mean(r10s):.3f}")

print(f"{'='*60}")
