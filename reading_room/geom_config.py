"""GeometricTrainingConfig — VERBATIM port from the 46GB Reference vein
(config/training_config.py, 23 LOC, dated config). Only the module path
changed; every field/default preserved."""

from dataclasses import dataclass


@dataclass
class GeometricTrainingConfig:
    input_dim: int = 768
    output_dim: int = 10000
    rff_seed: int = 42
    batch_size: int = 100
    max_papers: int = 22450
    dedup_threshold: float = 0.92
    perturbation_weight: float = 1.0
    saturation_limit: float = 0.5
    cleanup_interval: int = 1000
    basin_correlation_threshold: float = 0.3
    basin_jaccard_threshold: float = 0.05
    min_basin_size: int = 3
    max_basin_count: int = 200
    warmup_batches: int = 10
    crystallization_cycles: int = 50
    template_capture_interval: int = 500
    retrieval_test_count: int = 50
    min_retrieval_accuracy: float = 0.7
