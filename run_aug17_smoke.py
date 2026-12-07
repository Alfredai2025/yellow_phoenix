#!/usr/bin/env python3
import os
os.environ.setdefault('YP_GENESIS_PHRASE', 'YP_COMMUNITY_BUILD')

import yp_bridge
import patch_aug17

print(f"search signature: {yp_bridge.YPEngine.search.__code__.co_varnames[:4]}")
print(f"_search_with_fallback signature: {yp_bridge.YPEngine._search_with_fallback.__code__.co_varnames[:4]}")

print("\nCreating engine...")
e = yp_bridge.YPEngine()

print("\nSmoke tests:")
_test = e.search("machine learning", top_k=10)
print(f"  use_hnsw=True  top_k=10 -> {len(_test)} results: {_test[:3]}")
_test_off = e.search("machine learning", top_k=10, use_hnsw=False)
print(f"  use_hnsw=False top_k=10 -> {len(_test_off)} results: {_test_off[:3]}")

# Inspect result structure
if _test:
    print(f"  first result type: {type(_test[0])}")
