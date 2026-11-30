"""Scale detection for choosing single vs sharded index."""
from dataclasses import dataclass


@dataclass
class ScaleThresholds:
    """Thresholds for single vs sharded index selection."""
    single_max: int = 2_000_000       # up to this many vectors, use single index
    shard_min: int = 100_000        # minimum vectors per shard
    max_shards: int = 8             # cap on number of shards


@dataclass
class ScaleDetector:
    thresholds: ScaleThresholds = None

    def __post_init__(self):
        if self.thresholds is None:
            self.thresholds = ScaleThresholds()

    def detect(self, n_vectors: int) -> str:
        """Return 'single' or 'sharded' based on dataset size."""
        if n_vectors <= self.thresholds.single_max:
            return "single"
        return "sharded"

    def n_shards(self, n_vectors: int) -> int:
        """Suggest number of shards for a sharded build."""
        n = max(2, n_vectors // self.thresholds.shard_min)
        return min(n, self.thresholds.max_shards)
