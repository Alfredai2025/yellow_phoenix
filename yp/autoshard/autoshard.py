"""Auto-sharding HNSW index.

Builds a single hnswlib index for small datasets and a random-sharded ensemble
for large datasets. Shards are built in parallel subprocesses to avoid GIL
contention and macOS spawn issues with inline scripts.
"""

import concurrent.futures
import numpy as np
import hnswlib
import os
import tempfile
import time
from typing import List, Tuple, Optional

try:
    from .scale_detector import ScaleDetector, ScaleThresholds
except ImportError:
    from scale_detector import ScaleDetector, ScaleThresholds


def _build_shard(args: Tuple) -> str:
    """Worker that builds one shard and saves it to disk.

    Must be a top-level function so it can be pickled for ProcessPoolExecutor.
    Each worker uses a single thread because the parent already parallelizes
    across shards via subprocesses.
    """
    vectors, ids, dim, space, M, ef_construction, ef_search, output_path = args
    index = hnswlib.Index(space=space, dim=dim)
    index.init_index(max_elements=len(vectors), ef_construction=ef_construction, M=M)
    index.add_items(vectors.astype(np.float32), ids.astype(np.int64), num_threads=1)
    index.set_ef(ef_search)
    index.save_index(output_path)
    return output_path


class AutoShardIndex:
    def __init__(
        self,
        dim: int,
        thresholds: Optional[ScaleThresholds] = None,
        n_shards: Optional[int] = None,
        fixed_n_shards: Optional[int] = None,
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        space: str = "l2",
        seed: int = 42,
    ):
        self.dim = dim
        self.thresholds = thresholds or ScaleThresholds()
        self.detector = ScaleDetector(self.thresholds)
        self.fixed_n_shards = fixed_n_shards if fixed_n_shards is not None else n_shards
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.space = space
        self.seed = seed
        self.rng = np.random.RandomState(seed)

        self.mode: Optional[str] = None
        self.single_index: Optional[hnswlib.Index] = None
        self.shards: List[Tuple[hnswlib.Index, np.ndarray]] = []
        self._tmpdir: Optional[str] = None

    def build(self, vectors: np.ndarray, ids: Optional[np.ndarray] = None) -> dict:
        """Build single or sharded index depending on dataset size."""
        n = len(vectors)
        if ids is None:
            ids = np.arange(n, dtype=np.int64)

        self.mode = self.detector.detect(n)
        # Allow explicit override via fixed_n_shards
        if self.fixed_n_shards is not None:
            self.mode = "sharded"

        t0 = time.time()
        if self.mode == "single":
            index = hnswlib.Index(space=self.space, dim=self.dim)
            index.init_index(max_elements=n, ef_construction=self.ef_construction, M=self.M)
            index.add_items(vectors.astype(np.float32), ids.astype(np.int64), num_threads=-1)
            index.set_ef(self.ef_search)
            self.single_index = index
            self.shards = []
        else:
            n_shards = self.fixed_n_shards or self.detector.n_shards(n)
            perm = self.rng.permutation(n)
            shard_size = (n + n_shards - 1) // n_shards

            self._tmpdir = tempfile.mkdtemp(prefix="autoshard_")
            tasks = []
            offsets = []
            for i in range(n_shards):
                start = i * shard_size
                end = min((i + 1) * shard_size, n)
                if start >= end:
                    break
                offsets.append((start, end))
                sel = perm[start:end]
                path = os.path.join(self._tmpdir, f"shard_{i}.bin")
                tasks.append((
                    vectors[sel],
                    ids[sel],
                    self.dim,
                    self.space,
                    self.M,
                    self.ef_construction,
                    self.ef_search,
                    path,
                ))

            # Parallel subprocess build
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_shards) as ex:
                paths = list(ex.map(_build_shard, tasks))

            # Load shards back into parent
            self.shards = []
            for (start, end), path in zip(offsets, paths):
                sel = perm[start:end]
                index = hnswlib.Index(space=self.space, dim=self.dim)
                index.load_index(path, max_elements=len(sel))
                index.set_ef(self.ef_search)
                self.shards.append((index, ids[sel]))
            self.single_index = None

        build_s = time.time() - t0
        return {
            "mode": self.mode,
            "n_shards": len(self.shards) if self.mode == "sharded" else 1,
            "build_s": build_s,
        }

    def search(
        self,
        query: np.ndarray,
        k: int = 10,
        k_per_shard: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return top-k global ids and distances."""
        query = query.astype(np.float32)
        if self.mode == "single":
            labels, distances = self.single_index.knn_query(query, k=k)
            return labels[0].astype(np.int64), distances[0]

        kps = k_per_shard or max(k, 200)
        all_ids = []
        all_dists = []
        for idx, _ in self.shards:
            labels, distances = idx.knn_query(query, k=kps)
            # hnswlib labels are the global ids passed at build time
            all_ids.extend(labels[0])
            all_dists.extend(distances[0])

        # Aggregate: sort by distance, deduplicate, take top-k
        combined = list(zip(all_dists, all_ids))
        combined.sort(key=lambda x: x[0])

        seen = set()
        final_ids = []
        final_dists = []
        for dist, idx in combined:
            if idx not in seen:
                seen.add(idx)
                final_ids.append(idx)
                final_dists.append(dist)
                if len(final_ids) >= k:
                    break

        return np.array(final_ids, dtype=np.int64), np.array(final_dists, dtype=np.float32)
