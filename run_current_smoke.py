#!/usr/bin/env python3
import os
os.environ.setdefault('YP_GENESIS_PHRASE', 'YP_COMMUNITY_BUILD')

import yp_bridge

print("Creating engine...")
e = yp_bridge.YPEngine()

print("\nSmoke tests (current code, no patch):")
for use_hnsw in [True, False]:
    for k in [1, 5, 10]:
        try:
            res = e.search("machine learning", top_k=k, use_hnsw=use_hnsw)
            print(f"  use_hnsw={use_hnsw} top_k={k} -> {len(res)} results")
        except Exception as ex:
            print(f"  use_hnsw={use_hnsw} top_k={k} -> ERROR: {ex}")

print("\nSearch signatures:")
print(f"  search: {yp_bridge.YPEngine.search.__code__.co_varnames[:5]}")
print(f"  has _search_with_fallback: {hasattr(yp_bridge.YPEngine, '_search_with_fallback')}")
print(f"  has search_with_fallback: {hasattr(yp_bridge.YPEngine, 'search_with_fallback')}")
