"""DynamicHolographicMemory — DOCUMENTED MINIMAL STUB (Phase 1 scope).

The full vein version (runtime/dynamic_holographic_memory.py, 328 LOC)
drags transitive deps (runtime.meta_router -> runtime.numba_scanner,
runtime.binary_packing) used ONLY by machinery the crystallizer and its
test never touch. This stub implements exactly the used surface:

    dim, field, codebook, basins, birth(name) -> np.ndarray

with birth() semantics preserved from the vein: deterministic per-symbol
bipolar vector seeded by sha256(symbol) — so first runs are reproducible.

Stub status: STUB (labeled, per the job's "stub minimally" option). The
full source is preserved in the 46GB vein dump on Desktop
(crystal_mesh_code_dump_20261027.txt) if Phase 2 ever needs the rest.
"""

import hashlib
from typing import Dict

import numpy as np


class DynamicHolographicMemory:
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.field: np.ndarray = np.zeros(dim, dtype=np.float32)
        self.codebook: Dict[str, np.ndarray] = {}
        self.basins: list = []

    def birth(self, symbol: str) -> np.ndarray:
        """Reserve a symbol with a deterministic bipolar vector (vein semantics)."""
        if symbol in self.codebook:
            return self.codebook[symbol]
        seed = int.from_bytes(hashlib.sha256(symbol.encode()).digest()[:4], "little")
        rng = np.random.RandomState(seed)
        vec = rng.choice([-1.0, 1.0], size=self.dim).astype(np.float32)
        self.codebook[symbol] = vec
        return vec
