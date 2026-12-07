#!/usr/bin/env python3
"""
Rebuild keyword indexes from current ArXiv 1M cache.
Fixes PID format mismatch by deriving everything from e.cache.
"""
import os, re, json, pickle, sys
from collections import defaultdict

os.environ.setdefault('YP_GENESIS_PHRASE', 'YP_COMMUNITY_BUILD')

import yp_bridge
import numpy as np

print("[0] Loading engine...")
e = yp_bridge.YPEngine()

print(f"[1] Rebuilding indexes from {len(e.cache):,} papers...")

# Load paper hashes (ITQ 512-bit) for title_hash_map
hash_path = os.path.join(yp_bridge.YP_ROOT, 'data', 'paper_hashes_unified.pkl')
if not os.path.exists(hash_path):
    hash_path = os.path.join(yp_bridge.YP_ROOT, 'data', 'paper_hashes_arxiv_1m.pkl')
if not os.path.exists(hash_path):
    print("[FATAL] paper hashes pkl not found")
    sys.exit(1)

with open(hash_path, 'rb') as f:
    paper_hashes = pickle.load(f)
print(f"    Loaded {len(paper_hashes):,} paper hashes")

STOPWORDS = {
    'the','a','an','and','or','but','in','on','at','to','for','of','with','by','from','is','are','was','were','be','been','being','have','has','had','do','does','did','will','would','could','should','may','might','must','shall','can','need','dare','ought','used','pdf','hal','arxiv','et','al','using','based','via','we','this','that','these','those','i','you','he','she','it','they','them','their','our','its','as','all','any','both','each','few','more','most','other','some','such','no','nor','not','only','own','same','so','than','too','very','about','up','out','if','into','through','during','before','after','above','below','between','among'
}

def tokenize(title):
    return [w for w in re.findall(r"[a-zA-Z]{3,}", title.lower()) if w not in STOPWORDS]

# ── 1. Title inverted index (sets for fast intersection) ──
inv = defaultdict(set)
for pid, title in e.cache.items():
    if not title:
        continue
    for w in set(tokenize(title)):
        inv[w].add(pid)
print(f"    Title inverted index: {len(inv):,} words")

# ── 2. Title hash map: exact lowercase title -> 512-bit hash hex ──
title_hash = {}
missing_hash = 0
for pid, title in e.cache.items():
    if not title:
        continue
    h = paper_hashes.get(pid)
    if h is None:
        missing_hash += 1
        continue
    if isinstance(h, bytes):
        h = h.hex()
    title_hash[title.lower().strip()] = h
print(f"    Title hash map: {len(title_hash):,} entries (missing hashes: {missing_hash:,})")

# ── 3. Keyword mesh (L1 exact keyword sets, L4 single-word anchors) ──
mesh = {'layers': {'L1_keywords': defaultdict(list), 'L2_pairs': defaultdict(list), 'L3_triples': defaultdict(list), 'L4_anchors': defaultdict(list)}}

L4_CAP = 20  # keep fallback layer small; inverted index handles exhaustive search

for pid, title in e.cache.items():
    words = sorted(set(tokenize(title)))
    if not words:
        continue
    # L1: exact keyword set (1-10 words)
    if 1 <= len(words) <= 10:
        key = ' '.join(words)
        mesh['layers']['L1_keywords'][key].append((pid, None))
    # L4: single-word anchors (capped)
    for w in words:
        if len(mesh['layers']['L4_anchors'][w]) < L4_CAP:
            mesh['layers']['L4_anchors'][w].append((pid, None))

# Convert defaultdicts to plain dicts
for layer in mesh['layers']:
    mesh['layers'][layer] = dict(mesh['layers'][layer])

print(f"    Keyword mesh: L1={len(mesh['layers']['L1_keywords']):,}, L4={len(mesh['layers']['L4_anchors']):,}")

# ── 4. Title lower -> PID ──
title_lower_to_pid = {title.lower().strip(): pid for pid, title in e.cache.items() if title}
print(f"    Title lower-to-pid: {len(title_lower_to_pid):,}")

# ── 5. Save ──
out_dir = os.path.join(yp_bridge.YP_ROOT, 'data')
os.makedirs(out_dir, exist_ok=True)

with open(os.path.join(out_dir, 'arxiv1m_title_inverted_index.pkl'), 'wb') as f:
    pickle.dump(dict(inv), f, protocol=pickle.HIGHEST_PROTOCOL)

with open(os.path.join(out_dir, 'arxiv1m_title_hash_map.json'), 'w') as f:
    json.dump(title_hash, f)

with open(os.path.join(out_dir, 'arxiv1m_keyword_mesh.pkl'), 'wb') as f:
    pickle.dump(mesh, f, protocol=pickle.HIGHEST_PROTOCOL)

with open(os.path.join(out_dir, 'arxiv1m_title_lower_to_pid.json'), 'w') as f:
    json.dump(title_lower_to_pid, f)

print("[2] Done. Files saved:")
print("    data/arxiv1m_title_inverted_index.pkl")
print("    data/arxiv1m_title_hash_map.json")
print("    data/arxiv1m_keyword_mesh.pkl")
print("    data/arxiv1m_title_lower_to_pid.json")
print(f"    PID format sample: {next(iter(e.cache.keys()))}")
