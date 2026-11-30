"""
ann-benchmarks adapter for Yellow Phoenix.

Copy this file into the ann-benchmarks repository at:
    ann_benchmarks/algorithms/yellow_phoenix.py

It loads the `libpams.dylib` (or `.so`/`.dll`) built by the Yellow Phoenix Rust
crate and calls the public `yp_insert_to_mesh_bytes` / `yp_query_mesh_bytes`
FFI functions.  Vectors are hashed on-the-fly with a data-dependent random
projection so the adapter works for any ann-benchmarks dataset shape, not only
the 384-d MiniLM embeddings used by the pre-trained ITQ model.
"""
import ctypes
import json
import os
from pathlib import Path

import numpy as np

import ann_benchmarks.algorithms.base


class YellowPhoenix(ann_benchmarks.algorithms.base.BaseANN):
    """Yellow Phoenix via its C FFI."""

    N_BITS = 512
    COARSE_BYTES = 16       # first 128 bits of the 512-bit hash
    FINE_BYTES = 64         # full 512-bit hash
    OUT_BUF_LEN = 16_384    # JSON output buffer for query results

    def __init__(self, metric: str, params: dict):
        """params may include 'n_bits' (default 512) and 'top_k_probe' (default 100)."""
        self.name = "yellow_phoenix"
        self.metric = metric
        self.n_bits = int(params.get("n_bits", self.N_BITS))
        self.top_k_probe = int(params.get("top_k_probe", 100))
        self._lib = self._load_library()
        self._set_argtypes()

        self._projection = None  # (dim, n_bits) random projection matrix
        self._thresholds = None  # per-bit median thresholds

    # ------------------------------------------------------------------ library loading
    @classmethod
    def _load_library(cls):
        # Walk upward from this file looking for the Yellow Phoenix project root,
        # then pick the built dynamic library.
        here = Path(__file__).resolve()
        lib_name = "libpams.dylib"
        candidates = []
        for parent in here.parents:
            candidate = parent / "target" / "release" / lib_name
            if candidate.exists():
                candidates.append(candidate)
        if not candidates:
            # Fallback to a path relative to the YP checkout.
            yp_root = Path(os.environ.get("YELLOW_PHOENIX_ROOT", str(Path.home() / "yellow_phoenix")))
            candidates.append(yp_root / "target" / "release" / lib_name)
        lib_path = candidates[0]
        return ctypes.CDLL(str(lib_path))

    def _set_argtypes(self):
        self._lib.yp_insert_to_mesh_bytes.argtypes = [
            ctypes.c_uint64,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self._lib.yp_insert_to_mesh_bytes.restype = ctypes.c_int

        self._lib.yp_query_mesh_bytes.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self._lib.yp_query_mesh_bytes.restype = ctypes.c_int

        self._lib.yp_mesh_count.argtypes = []
        self._lib.yp_mesh_count.restype = ctypes.c_int

    # ------------------------------------------------------------------ hash helpers
    def _hash_vectors(self, X: np.ndarray) -> np.ndarray:
        """Return packed uint8 hashes of shape (n, FINE_BYTES)."""
        bits = (X @ self._projection) >= self._thresholds  # (n, n_bits)
        return np.packbits(bits, axis=1).astype(np.uint8)

    # ------------------------------------------------------------------ ann-benchmarks API
    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float32)
        dim = X.shape[1]

        rng = np.random.default_rng(42)
        self._projection = rng.standard_normal((dim, self.n_bits), dtype=np.float32)
        # Use the per-bit median as threshold so roughly half the bits are 1.
        self._thresholds = np.median(X @ self._projection, axis=0).astype(np.float32)

        packed = self._hash_vectors(X)
        for i in range(len(X)):
            coarse = packed[i, : self.COARSE_BYTES].tobytes()
            fine = packed[i, : self.FINE_BYTES].tobytes()
            rc = self._lib.yp_insert_to_mesh_bytes(i, coarse, len(coarse), fine, len(fine))
            if rc < 0:
                raise RuntimeError(f"yp_insert_to_mesh_bytes returned {rc} at index {i}")

    def query(self, v: np.ndarray, n: int) -> list[int]:
        v = np.asarray(v, dtype=np.float32).reshape(1, -1)
        packed = self._hash_vectors(v)[0]
        coarse = packed[: self.COARSE_BYTES].tobytes()
        fine = packed[: self.FINE_BYTES].tobytes()

        out = ctypes.create_string_buffer(self.OUT_BUF_LEN)
        written = self._lib.yp_query_mesh_bytes(
            coarse,
            len(coarse),
            fine,
            len(fine),
            n,
            self.top_k_probe,
            out,
            self.OUT_BUF_LEN,
        )
        if written <= 0:
            return []

        try:
            payload = json.loads(out.value.decode("utf-8"))
        except Exception:
            return []

        ids = [int(item["id"]) for item in payload.get("results", [])]
        return ids[:n]

    def batch_query(self, X: np.ndarray, n: int):
        return [self.query(x, n) for x in X]


# Convenience alias matching ann-benchmarks naming convention.
YellowPhoenixANN = YellowPhoenix
