#!/usr/bin/env python3
"""
ISM Flat ctypes bindings — direct interface to ism_flat.rs
No fake handles, no stubs. Uses real exported symbols from libpams.dylib.

Exported dylib symbols used:
  yp_ism_load(path: *const c_char) -> c_int
  yp_ism_count() -> usize
  yp_ism_search(hash, hash_len, top_k, out_ids, out_scores, out_cap) -> usize
  yp_ism_search_prefix(hash, hash_len, prefix_candidates, top_k, out_ids, out_scores, out_cap) -> usize
"""
import ctypes
from ctypes import c_char_p, c_uint8, c_uint64, c_float, c_size_t, c_int, POINTER
from pathlib import Path
import os


class IsmFlatEngine:
    """
    Direct wrapper for ism_flat.rs global singleton.

    No handle management — Rust holds a global RwLock<Option<IsmFlatIndex>>.
    load() replaces the global index. Thread-safe via RwLock.
    """

    def __init__(self, dylib_path: str = None):
        if dylib_path is None:
            proj = Path(__file__).resolve().parent
            candidates = [
                proj / "target" / "release" / "libpams.dylib",
                proj / "libpams.dylib",
                Path("/Users/mac/yellow_phoenix/target/release/libpams.dylib"),
            ]
            for c in candidates:
                if c.exists():
                    dylib_path = str(c)
                    break
            else:
                raise FileNotFoundError(f"libpams.dylib not found. Tried: {candidates}")

        self.lib = ctypes.CDLL(dylib_path)
        self._setup_signatures()
        self._loaded_path = None

    def _setup_signatures(self):
        """Configure ctypes argtypes/restype for each FFI function."""
        self.lib.yp_ism_load.argtypes = [c_char_p]
        self.lib.yp_ism_load.restype = c_int

        self.lib.yp_ism_count.argtypes = []
        self.lib.yp_ism_count.restype = c_size_t

        self.lib.yp_ism_search.argtypes = [
            POINTER(c_uint8), c_size_t, c_size_t,
            POINTER(c_uint64), POINTER(c_float), c_size_t
        ]
        self.lib.yp_ism_search.restype = c_size_t

        self.lib.yp_ism_search_prefix.argtypes = [
            POINTER(c_uint8), c_size_t, c_size_t, c_size_t,
            POINTER(c_uint64), POINTER(c_float), c_size_t
        ]
        self.lib.yp_ism_search_prefix.restype = c_size_t

    def load(self, bin_path: str) -> bool:
        """Load ISM flat index from disk. Returns True on success."""
        if not os.path.exists(bin_path):
            raise FileNotFoundError(f"ISM flat file not found: {bin_path}")

        result = self.lib.yp_ism_load(bin_path.encode('utf-8'))
        if result == 0:
            self._loaded_path = bin_path
            return True
        raise RuntimeError(f"yp_ism_load failed with code {result} for {bin_path}")

    def count(self) -> int:
        """Return number of indexed records, or 0 if not loaded."""
        return int(self.lib.yp_ism_count())

    def is_loaded(self) -> bool:
        return self.count() > 0

    def search(self, query_hash: bytes, top_k: int = 10) -> list:
        """Brute-force Hamming search. O(N) — use for small indexes or verification."""
        if len(query_hash) != 64:
            raise ValueError(f"query_hash must be 64 bytes, got {len(query_hash)}")

        out_ids = (c_uint64 * top_k)()
        out_scores = (c_float * top_k)()
        hash_arr = (c_uint8 * 64).from_buffer_copy(query_hash)

        n = self.lib.yp_ism_search(hash_arr, 64, top_k, out_ids, out_scores, top_k)
        return [(int(out_ids[i]), float(out_scores[i])) for i in range(n)]

    def search_prefix(self, query_hash: bytes, prefix_candidates: int = 1000, top_k: int = 10) -> list:
        """Fast prefix-filtered Hamming search."""
        if len(query_hash) != 64:
            raise ValueError(f"query_hash must be 64 bytes, got {len(query_hash)}")

        out_ids = (c_uint64 * top_k)()
        out_scores = (c_float * top_k)()
        hash_arr = (c_uint8 * 64).from_buffer_copy(query_hash)

        n = self.lib.yp_ism_search_prefix(
            hash_arr, 64, prefix_candidates, top_k, out_ids, out_scores, top_k
        )
        return [(int(out_ids[i]), float(out_scores[i])) for i in range(n)]

    def __repr__(self):
        c = self.count()
        return f"IsmFlatEngine(loaded={c > 0}, records={c:,})"


_ism_engine = None


def get_ism_engine(dylib_path: str = None) -> IsmFlatEngine:
    """Get or create the global ISM flat engine instance."""
    global _ism_engine
    if _ism_engine is None:
        _ism_engine = IsmFlatEngine(dylib_path)
    return _ism_engine


def load_ism_flat(bin_path: str, dylib_path: str = None) -> IsmFlatEngine:
    """One-shot: create engine, load file, return ready instance."""
    engine = get_ism_engine(dylib_path)
    engine.load(bin_path)
    return engine
