import os, time, numpy as np
from collections import defaultdict

os.environ.setdefault('YP_GENESIS_PHRASE', 'YP_COMMUNITY_BUILD')

import yp_bridge
print("[0] Loading engine...")
e = yp_bridge.YPEngine()

TOP_K = 10
embs_norm = e._paper_embeddings_norm
pid_to_idx = e._paper_embed_pid_map
row_to_pid = {idx: pid for pid, idx in pid_to_idx.items()}

def gt_semantic(query_text):
    """Ground truth for semantic queries: embedding cosine top-k."""
    q = e.minilm.encode(query_text, normalize_embeddings=True).astype(np.float32)
    q = q / (np.linalg.norm(q) + 1e-8)
    scores = embs_norm @ q
    top = np.argpartition(scores, -TOP_K)[-TOP_K:]
    top = top[np.argsort(scores[top])[::-1]]
    return {row_to_pid.get(i, f"row_{i}") for i in top if i in row_to_pid}

def gt_keyword(query_text):
    """Ground truth for keyword queries: papers with all words in title."""
    words = query_text.lower().strip().split()
    if not words:
        return set()
    hits = None
    for w in words:
        s = set()
        for pid, title in e.cache.items():
            if w in title.lower():
                s.add(pid)
        hits = s if hits is None else (hits & s)
        if not hits:
            break
    return hits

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
    ("transformer", "1-word", "keyword"),
    ("neural network", "2-word", "keyword"),
    ("language model", "2-word", "keyword"),
    ("deep learning applications", "3-word", "hybrid"),
    ("A survey on deep learning for brain computer interface", "full sentence", "semantic"),
]

print(f"\n{'='*70}")
print("HYBRID ROUTER BENCHMARK")
print(f"{'='*70}")
for qtext, tag, route in queries:
    if route == "keyword":
        gt = gt_keyword(qtext)
    elif route == "semantic":
        gt = gt_semantic(qtext)
    else:
        gt = gt_semantic(qtext)  # hybrid uses semantic GT
    
    t0 = time.perf_counter()
    res = e.search(qtext, top_k=TOP_K)
    t1 = time.perf_counter()
    pids = extract_pids(res)
    
    # Recall: intersection / min(k, |gt|)
    denom = min(TOP_K, len(gt)) if gt else 1
    r1 = len(set(pids[:1]) & gt) / max(1, min(1, len(gt))) if gt else 0
    r5 = len(set(pids[:5]) & gt) / max(1, min(5, len(gt))) if gt else 0
    r10 = len(set(pids[:10]) & gt) / max(1, min(10, len(gt))) if gt else 0
    
    print(f"[{tag:14s} | {route:8s}] {qtext[:50]:50s}  P50={(t1-t0)*1000:6.2f}ms  R@1={r1:.2f}  R@5={r5:.2f}  R@10={r10:.2f}  |GT|={len(gt)}")

# Sampled benchmark by title word count
print(f"\n{'='*70}")
print("SAMPLED TITLE-QUERY BENCHMARK (by word count)")
print(f"{'='*70}")

cache_items = [(pid, t) for pid, t in e.cache.items() if t and t.strip()]
np.random.seed(42)
np.random.shuffle(cache_items)

by_len = defaultdict(list)
for pid, title in cache_items:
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
        # For title queries, ground truth = the paper itself + semantic neighbors
        gt = {pid}
        # Also add semantic neighbors for richer evaluation
        gt_sem = gt_semantic(title)
        gt = gt | gt_sem
        
        t0 = time.perf_counter()
        res = e.search(title, top_k=TOP_K)
        t1 = time.perf_counter()
        pids = extract_pids(res)
        lat.append((t1 - t0) * 1000)
        r1s.append(1.0 if pid in pids[:1] else (1.0 if len(set(pids[:1]) & gt_sem) > 0 else 0.0))
        r5s.append(len(set(pids[:5]) & gt) / min(5, len(gt)))
        r10s.append(len(set(pids[:10]) & gt) / min(10, len(gt)))
    
    print(f"[{bucket:14s}] n={len(lat):3d}  P50={np.median(lat):6.2f}ms  R@1={np.mean(r1s):.3f}  R@5={np.mean(r5s):.3f}  R@10={np.mean(r10s):.3f}")

print(f"{'='*70}")
