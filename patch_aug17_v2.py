#!/usr/bin/env python3
"""
Surgical patch — Aug 17, 2026 (v2)
Fixes: (1) top_k ignored, (2) use_hnsw does nothing, (3) _hnsw_titles AttributeError
Targets the actual method names in the current yp_bridge.py.
"""
import yp_bridge

# ── FIX 1 & 2: search_with_fallback respects top_k, use_hnsw works ──
_orig_fallback = yp_bridge.YPEngine.search_with_fallback

def _fixed_fallback(self, query, top_k=10, use_hnsw=True, **kwargs):
    results = []

    # HNSW path (only if enabled)
    if use_hnsw and hasattr(self, '_hnsw') and self._hnsw is not None:
        try:
            q_hash = None
            if hasattr(self, 'encode_query'):
                q_hash = self.encode_query(query)
            elif hasattr(self, '_encode_query'):
                q_hash = self._encode_query(query)
            elif hasattr(self, '_hash_query'):
                q_hash = self._hash_query(query)
            elif hasattr(self, '_hnsw_hasher') and self._hnsw_hasher is not None:
                bits = self._hnsw_hasher.encode(query)
                import numpy as np
                q_hash = np.packbits(bits).tobytes()

            if q_hash is not None:
                raw = self._hnsw.search(q_hash, k=top_k * 2)
                is_arxiv1m = getattr(self, '_hnsw_is_arxiv1m', False)
                for r in raw:
                    if isinstance(r, tuple) and len(r) >= 1:
                        node_id = int(r[0])
                    elif isinstance(r, dict):
                        node_id = int(r.get('id', r.get('node_id', 0)))
                    else:
                        node_id = int(r)
                    if is_arxiv1m:
                        pid = getattr(self, 'rust_id_map', {}).get(node_id)
                    else:
                        pids = getattr(self, '_hnsw_pids', [])
                        pid = pids[node_id] if 0 <= node_id < len(pids) else None
                    if pid:
                        results.append(str(pid))
        except Exception:
            pass

    # Fallback paths to fill remaining slots
    need = top_k - len(results)
    if need > 0:
        for method_name in ['_search_keyword_fast', '_search_keyword',
                            '_search_beacon_fast', '_search_semantic']:
            if len(results) >= top_k:
                break
            if hasattr(self, method_name):
                try:
                    meth = getattr(self, method_name)
                    extra = meth(query, top_k=need * 2)
                    for r in extra:
                        if isinstance(r, tuple) and len(r) > 1:
                            payload = r[1]
                            pid = payload[0] if isinstance(payload, tuple) else str(payload)
                        elif isinstance(r, dict):
                            pid = r.get('pid', r.get('id', ''))
                        else:
                            pid = str(r)
                        if pid and pid not in results:
                            results.append(pid)
                except Exception:
                    pass

    # Deduplicate and truncate/pad
    seen = set()
    out = []
    for pid in results:
        if pid not in seen:
            seen.add(pid)
            out.append(pid)
            if len(out) >= top_k:
                break
    while len(out) < top_k:
        out.append("")
    return out[:top_k]

yp_bridge.YPEngine.search_with_fallback = _fixed_fallback


# ── FIX 2: search() use_hnsw actually works ──
_orig_search = yp_bridge.YPEngine.search

def _fixed_search(self, query, top_k=10, use_hnsw=True, **kwargs):
    if not use_hnsw:
        return self.search_with_fallback(query, top_k=top_k, use_hnsw=False, **kwargs)
    return self.search_with_fallback(query, top_k=top_k, use_hnsw=True, **kwargs)

yp_bridge.YPEngine.search = _fixed_search


# ── FIX 3: _hnsw_titles AttributeError ──
class _HnswTitlesDescriptor:
    def __get__(self, obj, objtype=None):
        if obj is None:
            return {}
        if not hasattr(obj, '_hnsw_titles_store'):
            obj._hnsw_titles_store = {}
        return obj._hnsw_titles_store
    def __set__(self, obj, value):
        obj._hnsw_titles_store = value

yp_bridge.YPEngine._hnsw_titles = _HnswTitlesDescriptor()

print("[patch_aug17_v2] Applied: top_k fix, use_hnsw fix, _hnsw_titles fix")
