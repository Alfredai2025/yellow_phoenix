#!/usr/bin/env python3
"""
Monkey-patch sphere shadow into live soak.
Add ONE line after bridge/engine creation in soak_24h.py:
    import yp.crystal.soak_sphere_integration
"""

import sys
import pickle
import random
import numpy as np
from pathlib import Path

from yp.crystal.sphere_query_router import SphereQueryRouter
from yp.crystal.sphere_shadow import SphereShadow

EMBED_DIM = 512
TRAIN_EVERY_N = 50
_engine = None

# ---------------------------------------------------------------------------
# 1M Exam set (pre-loaded once)
# ---------------------------------------------------------------------------
_EXAM_SET = None          # list of {'pid': str, 'hash512': bytes, 'title': str}
_IDX_TO_PID = None        # dict[int, str]  HNSW index -> PID
_HNSW_HANDLE = None       # ctypes handle for global binary HNSW


def _load_exam_set(limit: int = 20000):
    """Load paper hashes and build reverse index mapping."""
    global _EXAM_SET, _IDX_TO_PID, _HNSW_HANDLE

    if _EXAM_SET is not None:
        return _EXAM_SET

    proj = Path("/Users/mac/yellow_phoenix")

    # --- Load PID -> embedding index mapping ---
    pid_to_idx_path = proj / "data" / "arxiv1m_pid_to_emb_idx.pkl"
    if pid_to_idx_path.exists():
        with open(pid_to_idx_path, "rb") as f:
            pid_to_idx = pickle.load(f)
        _IDX_TO_PID = {int(v): str(k) for k, v in pid_to_idx.items()}
        print(f"[SphereShadow] Loaded {len(_IDX_TO_PID)} index→PID mappings")
    else:
        print("[SphereShadow] WARNING: arxiv1m_pid_to_emb_idx.pkl not found")
        _IDX_TO_PID = {}

    # --- Load paper hashes (PID -> 64-byte hash) ---
    hash_path = proj / "data" / "paper_hashes_arxiv_1m.pkl"
    if hash_path.exists():
        with open(hash_path, "rb") as f:
            paper_hashes = pickle.load(f)
        print(f"[SphereShadow] Loaded {len(paper_hashes)} paper hashes")
    else:
        print("[SphereShadow] WARNING: paper_hashes_arxiv_1m.pkl not found")
        paper_hashes = {}

    # --- Build exam set: PIDs that exist in both hashes and index ---
    _EXAM_SET = []
    for pid, h in paper_hashes.items():
        if isinstance(h, str):
            h = bytes.fromhex(h)
        if isinstance(h, bytes) and len(h) == 64:
            _EXAM_SET.append({'pid': str(pid), 'hash512': h, 'title': str(pid)})
        if len(_EXAM_SET) >= limit:
            break

    print(f"[SphereShadow] Exam set ready: {len(_EXAM_SET)} papers")

    # --- Load global binary HNSW ---
    try:
        import yp_bridge
        _HNSW_HANDLE = yp_bridge._load_global_hnsw()
        print("[SphereShadow] Global HNSW loaded")
    except Exception as e:
        print(f"[SphereShadow] WARNING: Could not load global HNSW: {e}")

    return _EXAM_SET


def _hash_to_bipolar(hash_bytes: bytes) -> np.ndarray:
    """Convert 64-byte packed hash to 512-dim float32 bipolar vector (+1/-1)."""
    arr = np.frombuffer(hash_bytes, dtype=np.uint8)
    bits = np.unpackbits(arr)[:512].astype(np.float32)
    return np.where(bits > 0, 1.0, -1.0)


def _bipolar_to_hash_bytes(vec: np.ndarray) -> np.ndarray:
    """Convert 512-dim bipolar vector to 64-byte packed hash (numpy uint8)."""
    bits = (vec >= 0).astype(np.uint8)
    return np.packbits(bits)


def _search_global_hnsw_pid(bipolar_vec: np.ndarray, k: int = 10):
    """Query global binary HNSW and return (pid, score) list."""
    if _HNSW_HANDLE is None or not _IDX_TO_PID:
        return []

    q_hash = _bipolar_to_hash_bytes(bipolar_vec)
    try:
        import yp_bridge
        indices = yp_bridge._search_global_hnsw(q_hash, k)
        if indices is None or len(indices) == 0:
            return []
        return [
            (_IDX_TO_PID.get(int(idx), f"idx_{int(idx)}"), float(len(indices) - i))
            for i, idx in enumerate(indices)
        ]
    except Exception:
        return []


def _find_engine():
    global _engine
    if _engine is not None:
        return _engine
    main = sys.modules.get('__main__')
    if main is None:
        return None
    for name in ['engine', 'yp_engine', 'YPEngine', 'e', 'bridge', 'rust_bridge']:
        obj = getattr(main, name, None)
        if obj is not None:
            if callable(getattr(obj, 'find', None)) or callable(getattr(obj, 'search', None)):
                _engine = obj
                return obj
    return None


def _wrap_search():
    engine = _find_engine()
    if engine is None:
        print("[SphereShadow] No engine/bridge found — shadow inactive")
        return

    # Pre-load exam set + HNSW now (not at import time)
    _load_exam_set()

    router = SphereQueryRouter(
        embed_dim=EMBED_DIM,
        search_fns={
            'binary_hnsw': lambda q, k=10: _search_global_hnsw_pid(q, k),
            'ism': lambda q, k=10: _search_global_hnsw_pid(q, k),
            'beacon': lambda q, k=10: _search_global_hnsw_pid(q, k),
            'keyword': lambda q, k=10: _search_global_hnsw_pid(q, k),
        },
    )

    shadow = SphereShadow(router, train_every_n_queries=TRAIN_EVERY_N)

    main = sys.modules.get('__main__')
    if main:
        main._sphere_shadow = shadow
        main._sphere_router = router

    original_find = engine.find

    def shadow_find(hash_bytes, top_k=10, title=""):
        result = original_find(hash_bytes, top_k=top_k, title=title)

        main = sys.modules.get('__main__')
        gt_pid = getattr(main, '_last_ground_truth_pid', None)

        if gt_pid is not None:
            try:
                # Use stored hash directly as bipolar query
                if isinstance(hash_bytes, str):
                    hash_bytes = bytes.fromhex(hash_bytes)
                if isinstance(hash_bytes, bytes) and len(hash_bytes) == 64:
                    qvec = _hash_to_bipolar(hash_bytes)
                    shadow.search(
                        original_search_fn=lambda q, k: _search_global_hnsw_pid(q, k),
                        query_embedding=qvec.astype(np.float32),
                        ground_truth_pid=gt_pid,
                        k=top_k,
                    )
            except Exception:
                pass
            finally:
                main._last_ground_truth_pid = None

        return result

    engine.find = shadow_find
    print(f"[SphereShadow] Wrapped {type(engine).__name__}.find() — shadow active")


def _add_query_noise(hash512: bytes, noise_pct: float = 0.25) -> bytes:
    """Flip a fraction of bits to simulate a harder retrieval query."""
    bits = np.unpackbits(np.frombuffer(hash512, dtype=np.uint8)).astype(np.uint8)
    n = len(bits)
    n_flip = int(n * noise_pct)
    if n_flip > 0:
        flip_idx = np.random.choice(n, n_flip, replace=False)
        bits[flip_idx] = 1 - bits[flip_idx]
    return bytes(np.packbits(bits))


def sphere_synthetic_query(bridge):
    """
    Feed the sphere shadow a synthetic labeled query from the 1M exam set.
    Uses pre-computed hashes with controlled bit-flip noise so the policy
    sees a mix of positive/negative R@1 rewards and can learn.
    """
    try:
        main = sys.modules.get('__main__')
        shadow = getattr(main, '_sphere_shadow', None)
        if shadow is None:
            return

        exam = _load_exam_set()
        if not exam:
            return

        paper = random.choice(exam)
        pid = paper['pid']
        # Add noise to make retrieval non-trivial; exact hashes are too easy
        # for the robust HNSW and give REINFORCE no learning signal.
        hash512 = _add_query_noise(paper['hash512'], noise_pct=0.25)

        main._last_ground_truth_pid = pid
        bridge.find(hash512, top_k=10, title=paper['title'])
        main._last_ground_truth_pid = None
    except Exception as e:
        print(f"[SphereShadow] synthetic query failed: {e}")


# Auto-wrap on import. If engine not yet in __main__, call _wrap_search() again.
_wrap_search()
