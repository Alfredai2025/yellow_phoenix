"""
Phase 5B Module 11 — Crystallizer.
"""

from typing import Any, Dict, List

import numpy as np

from reading_room.geom_config import GeometricTrainingConfig
from reading_room.holo_memory import DynamicHolographicMemory


class Crystallizer:
    """Discovers, strengthens, and crystallises memory basins."""

    def __init__(
        self,
        memory: DynamicHolographicMemory,
        config: GeometricTrainingConfig,
    ) -> None:
        self.memory = memory
        self.config = config
        self._composite_counter = 0
        self._concept_counts: Dict[str, int] = {}
        self._cooccurrence: Dict[str, Dict[str, int]] = {}

    def observe_paper(self, concepts: List[str]) -> None:
        """Record concept co-occurrence from one paper for basin detection."""
        unique = list(set(concepts))
        for c in unique:
            self._concept_counts[c] = self._concept_counts.get(c, 0) + 1
        for i, a in enumerate(unique):
            for b in unique[i + 1 :]:
                if a == b:
                    continue
                self._cooccurrence.setdefault(a, {}).setdefault(b, 0)
                self._cooccurrence.setdefault(b, {}).setdefault(a, 0)
                self._cooccurrence[a][b] += 1
                self._cooccurrence[b][a] += 1

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def crystallize(self, cycles: int = 50) -> None:
        """Run a full crystallisation pass for *cycles* iterations."""
        for _ in range(cycles):
            basins = self._identify_basins()
            for basin in basins:
                self._strengthen_basin(basin)
            self._reduce_cross_basin_noise()
            self._birth_composites(basins)
        # Publish the final co-occurrence basins to memory so downstream gates
        # (e.g. template capture) can inspect them without recomputing from
        # random vector correlations.
        final_basins = self._identify_basins()
        self.memory.basins = [set(b["members"]) for b in final_basins]

    # ------------------------------------------------------------------
    # Basin analysis
    # ------------------------------------------------------------------
    def _identify_basins(self) -> List[Dict[str, Any]]:
        """Return a list of basins (clusters of correlated or co-occurring codebook symbols)."""
        symbols = list(self.memory.codebook.keys())
        if not symbols:
            return []

        n = len(symbols)
        if not self._cooccurrence:
            return self._identify_basins_from_correlation(symbols)

        base_threshold = getattr(self.config, "basin_jaccard_threshold", 0.05)
        threshold = base_threshold
        basins: List[Dict[str, Any]] = []
        while threshold <= 0.35:
            basins = self._build_basins_from_cooccurrence(symbols, threshold)
            if len(basins) >= 3 or n < 1000:
                break
            threshold += 0.05
        return basins

    def _build_basins_from_cooccurrence(
        self, symbols: List[str], jaccard_threshold: float
    ) -> List[Dict[str, Any]]:
        """Cluster symbols by co-occurrence Jaccard similarity."""
        n = len(symbols)
        vectors = [self.memory.codebook[sym] for sym in symbols]
        symbol_to_idx = {sym: i for i, sym in enumerate(symbols)}
        adj: Dict[int, List[int]] = {i: [] for i in range(n)}

        for a, neighbors in self._cooccurrence.items():
            i = symbol_to_idx.get(a)
            if i is None:
                continue
            count_a = self._concept_counts.get(a, 0)
            for b, cooccur in neighbors.items():
                j = symbol_to_idx.get(b)
                if j is None or j in adj[i]:
                    continue
                count_b = self._concept_counts.get(b, 0)
                union = count_a + count_b - cooccur
                if union > 0 and cooccur / union > jaccard_threshold:
                    adj[i].append(j)
                    adj[j].append(i)

        return self._cluster_adjacency(symbols, vectors, adj)

    def _identify_basins_from_correlation(self, symbols: List[str]) -> List[Dict[str, Any]]:
        """Fallback clustering by vector correlation."""
        n = len(symbols)
        vectors = [self.memory.codebook[sym] for sym in symbols]
        adj: Dict[int, List[int]] = {i: [] for i in range(n)}
        dim = self.memory.dim
        threshold = self.config.basin_correlation_threshold
        for i in range(n):
            vi = vectors[i]
            for j in range(i + 1, n):
                cos = float(np.dot(vi, vectors[j])) / dim
                if cos > threshold:
                    adj[i].append(j)
                    adj[j].append(i)
        return self._cluster_adjacency(symbols, vectors, adj)

    def _cluster_adjacency(
        self,
        symbols: List[str],
        vectors: List[np.ndarray],
        adj: Dict[int, List[int]],
    ) -> List[Dict[str, Any]]:
        """Convert an adjacency list into basins with signed centroids."""
        n = len(symbols)
        visited: set[int] = set()
        basins: List[Dict[str, Any]] = []

        for seed in range(n):
            if seed in visited:
                continue
            comp: set[int] = {seed}
            stack = [seed]
            visited.add(seed)
            while stack:
                cur = stack.pop()
                for nb in adj[cur]:
                    if nb not in visited:
                        visited.add(nb)
                        comp.add(nb)
                        stack.append(nb)

            member_indices = sorted(comp)
            if not member_indices:
                continue

            basin_symbols = [symbols[i] for i in member_indices]
            member_vecs = np.stack([vectors[i] for i in member_indices], axis=0)
            raw_centroid = np.sum(member_vecs, axis=0, dtype=np.float64)
            centroid = np.sign(raw_centroid).astype(np.float32)
            centroid[centroid == 0] = 1.0

            basins.append(
                {
                    "members": basin_symbols,
                    "centroid": centroid,
                    "size": len(basin_symbols),
                }
            )

        min_size = getattr(self.config, "min_basin_size", 3)
        return [b for b in basins if b["size"] >= min_size]

    # ------------------------------------------------------------------
    # Strengthening & noise reduction
    # ------------------------------------------------------------------
    def _strengthen_basin(self, basin: Dict[str, Any]) -> None:
        """Pull each member vector slightly toward the basin centroid."""
        centroid = basin["centroid"]
        members = basin["members"]

        pull = 0.05
        for sym in members:
            vec = self.memory.codebook[sym]
            raw = vec.astype(np.float64) + pull * (
                centroid.astype(np.float64) - vec.astype(np.float64)
            )
            updated = np.sign(raw).astype(np.float32)
            updated[updated == 0] = 1.0
            self.memory.codebook[sym] = updated

    def _reduce_cross_basin_noise(self) -> None:
        """Decay the global field by 2 %."""
        self.memory.field = (self.memory.field.astype(np.float64) * 0.98).astype(
            np.float32
        )

    # ------------------------------------------------------------------
    # Composite birth
    # ------------------------------------------------------------------
    def _birth_composites(self, basins: List[Dict[str, Any]]) -> None:
        """Generate composite symbols for any basin of size ≥ 5."""
        threshold = 5
        for basin in basins:
            if basin["size"] < threshold:
                continue
            member_vecs = [
                self.memory.codebook[sym] for sym in basin["members"]
            ]
            total = np.sum(member_vecs, axis=0, dtype=np.float64)
            cf = np.sign(total).astype(np.float32)
            cf[cf == 0] = 1.0

            name = f"composite_basin_{self._composite_counter}"
            self._composite_counter += 1

            # reserve the symbol (deterministic seed) then override with bundled vector
            self.memory.birth(name)
            self.memory.codebook[name] = cf
