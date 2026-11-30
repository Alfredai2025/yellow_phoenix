# Copyright (C) 2026 Marc John Sawyer
# SPDX-License-Identifier: AGPL-3.0-or-later

#!/usr/bin/env python3
"""patch_cascade_router.py — Fix YP cascade to truly short-circuit fast paths."""
import re
import sys
from pathlib import Path

YP_BRIDGE = Path("yp_bridge.py")

if not YP_BRIDGE.exists():
    print("Run this from ~/yellow_phoenix")
    sys.exit(1)

content = YP_BRIDGE.read_text()
original = content
changes = []

# === PATCH 1: Add ResultCache class ===
if 'class ResultCache' not in content:
    db_line = content.find('\nDB = ')
    if db_line == -1:
        db_line = content.find('\nDB=')
    if db_line != -1:
        prev_newline = content.rfind('\n', 0, db_line)
        insert_pos = prev_newline + 1 if prev_newline != -1 else 0
        
        result_cache_class = '''class ResultCache:
    """LRU cache for query_hash -> results with TTL."""
    def __init__(self, max_size=5000, ttl_seconds=300):
        self._cache = {}
        self._order = []
        self.max_size = max_size
        self.ttl = ttl_seconds
        self.hits = 0
        self.misses = 0
    
    def get(self, query_hash):
        import time
        now = time.time()
        entry = self._cache.get(query_hash)
        if entry is None:
            self.misses += 1
            return None
        results, ts = entry
        if now - ts > self.ttl:
            del self._cache[query_hash]
            self._order.remove(query_hash)
            self.misses += 1
            return None
        self._order.remove(query_hash)
        self._order.append(query_hash)
        self.hits += 1
        return results
    
    def put(self, query_hash, results):
        import time
        if query_hash in self._cache:
            self._order.remove(query_hash)
        elif len(self._cache) >= self.max_size:
            oldest = self._order.pop(0)
            del self._cache[oldest]
        self._cache[query_hash] = (results, time.time())
        self._order.append(query_hash)
    
    def metrics(self):
        total = self.hits + self.misses
        return {
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': self.hits / total if total else 0.0,
            'size': len(self._cache)
        }


'''
        content = content[:insert_pos] + result_cache_class + content[insert_pos:]
        changes.append("Added ResultCache class")
    else:
        changes.append("SKIPPED ResultCache (could not find insertion point)")

# === PATCH 2: Add route() to Predictor ===
if 'def route(self, query_text' not in content:
    predictor_match = re.search(r'class (\w*Predictor\w*)\b', content)
    if predictor_match:
        class_name = predictor_match.group(1)
        class_start = predictor_match.start()
        rest = content[class_start:]
        next_def = re.search(r'\n(?=class \w|def \w)', rest[1:])
        if next_def:
            insert_pos = class_start + 1 + next_def.start()
        else:
            insert_pos = len(content)
        
        route_method = '''    def route(self, query_text: str) -> str:
        """Return fastest viable path: 'keyword' | 'beacon' | 'deep'."""
        q = query_text.lower().strip()
        words = q.split()
        if len(q) <= 25 and len(words) <= 3:
            return 'keyword'
        if len(words) == 1 and len(q) >= 4:
            return 'beacon'
        fast = {'machine learning', 'neural network', 'deep learning',
                'computer vision', 'nlp', 'transformer', 'bert', 'gpt',
                'reinforcement learning', 'attention', 'embedding',
                'semantic search', 'vector database', 'diffusion model'}
        if q in fast or any(t in q for t in fast):
            return 'keyword'
        if len(words) <= 4:
            return 'beacon'
        return 'deep'
    
    def record_hit(self, query_text, path):
        self.hits = getattr(self, 'hits', 0) + 1
    
    def record_miss(self, query_text, path):
        self.misses = getattr(self, 'misses', 0) + 1

'''
        content = content[:insert_pos] + route_method + content[insert_pos:]
        changes.append(f"Added route() to {class_name}")
    else:
        changes.append("SKIPPED Predictor.route (could not find Predictor class)")

# === PATCH 3: Replace search_with_sah ===
if 'def search_with_sah' in content and 'cheat_sheet_cache' not in content:
    pattern = r'(    def search_with_sah\(self, query_text, k=10, use_cascade=True, use_ghosts=True\):)(.*?)(?=\n    def \w|\nclass \w|\Z)'
    match = re.search(pattern, content, re.DOTALL)
    if match:
        start, end = match.start(), match.end()
        new_method = '''    def search_with_sah(self, query_text, k=10, use_cascade=True, use_ghosts=True):
        """Cascade router with true short-circuit fast paths."""
        if not use_cascade:
            results = self.search(query_text, top_k=k)
            if use_ghosts and hasattr(self, '_apply_ghost_scores'):
                results = self._apply_ghost_scores(results, query_text)
            return {'results': results, 'source': 'deep_no_cascade'}
        
        if not hasattr(self, 'result_cache'):
            self.result_cache = ResultCache(max_size=10000, ttl_seconds=600)
        
        q_hash = self._hash_query(query_text)
        cached = self.result_cache.get(q_hash)
        if cached is not None:
            return {'results': cached, 'source': 'cheat_sheet_cache'}
        
        route = 'deep'
        if hasattr(self, 'predictor') and hasattr(self.predictor, 'route'):
            route = self.predictor.route(query_text)
        
        if route == 'keyword':
            results = self._search_keyword_fast(query_text, k)
            if results and len(results) >= min(k, len(results)):
                self.result_cache.put(q_hash, results)
                if hasattr(self.predictor, 'record_hit'):
                    self.predictor.record_hit(query_text, 'keyword')
                return {'results': results, 'source': 'keyword_fast'}
        
        if route == 'beacon':
            results = self._search_beacon_fast(query_text, k)
            if results and len(results) >= min(k, len(results)):
                self.result_cache.put(q_hash, results)
                if hasattr(self.predictor, 'record_hit'):
                    self.predictor.record_hit(query_text, 'beacon')
                return {'results': results, 'source': 'beacon_fast'}
        
        results = self.search(query_text, top_k=k)
        if use_ghosts and hasattr(self, '_apply_ghost_scores'):
            results = self._apply_ghost_scores(results, query_text)
        
        self.result_cache.put(q_hash, results)
        if hasattr(self.predictor, 'record_miss'):
            self.predictor.record_miss(query_text, 'deep')
        
        return {'results': results, 'source': 'deep_full'}
'''
        content = content[:start] + new_method + content[end:]
        changes.append("Replaced search_with_sah")
    else:
        changes.append("SKIPPED search_with_sah (regex did not match)")
else:
    changes.append("SKIPPED search_with_sah (already patched or not found)")

# === PATCH 4: Add helper methods ===
if '_search_keyword_fast' not in content:
    build_hnsw = content.find('    def _build_hnsw(self):')
    if build_hnsw == -1:
        build_hnsw = content.find('    def build_hnsw(self):')
    
    if build_hnsw != -1:
        helpers = '''    def _search_keyword_fast(self, query_text, k):
        """Pure keyword mesh — no encoder, no HNSW, no re-rank."""
        q = query_text.lower().strip()
        pid = self._title_lower_to_pid.get(q)
        if pid:
            return [(1.0, (pid, self.cache.get(pid, query_text)))]
        words = q.split()
        candidates = {}
        for w in words:
            if len(w) < 3:
                continue
            prefix = w[:3]
            for pfx, pids in getattr(self, '_title_prefix_map', {}).items():
                if pfx.startswith(prefix):
                    for p in pids:
                        candidates[p] = candidates.get(p, 0) + 1
        if candidates:
            top_pids = sorted(candidates, key=candidates.get, reverse=True)[:k]
            return [(0.9 - i*0.01, (p, self.cache.get(p, ""))) for i, p in enumerate(top_pids)]
        return []
    
    def _search_beacon_fast(self, query_text, k):
        """Beacon-only search without deep pipeline."""
        try:
            h = self._hash_query(query_text)
            if hasattr(self, 'sah') and self.sah:
                res = self.sah.query(h, k=k)
                if res and len(res) >= min(k, 3):
                    return res
        except Exception:
            pass
        try:
            if hasattr(self, 'beacon_index') and self.beacon_index:
                h_bytes = h.tobytes() if hasattr(h, 'tobytes') else bytes(h)
                hits = self.beacon_index.search(h_bytes, k=k)
                if hits:
                    return [(s, (p, t)) for s, (p, t) in hits]
        except Exception:
            pass
        return []

'''
        content = content[:build_hnsw] + helpers + content[build_hnsw:]
        changes.append("Added _search_keyword_fast and _search_beacon_fast")
    else:
        changes.append("SKIPPED helpers (could not find build_hnsw)")
else:
    changes.append("SKIPPED helpers (already present)")

if content != original:
    YP_BRIDGE.write_text(content)
    print("PATCH APPLIED")
    for c in changes:
        print(f"  {c}")
    print("\nVerify: python3 -c \"from yp_bridge import YPEngine; print('OK')\"")
else:
    print("NO CHANGES MADE")
    for c in changes:
        print(f"  {c}")
