"""Auto-sharding vector index for Federation v4.0."""
from .autoshard import AutoShardIndex
from .scale_detector import ScaleDetector, ScaleThresholds

__all__ = ["AutoShardIndex", "ScaleDetector", "ScaleThresholds"]
