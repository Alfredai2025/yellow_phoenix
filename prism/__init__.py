"""Prism v0.1 — 8x64-band, 512-bit candidate replacement for the ITQ hash stage.

GATE RULING (2026-09-26): built against exam `data/frozen_exam_droplet_20260926/`;
baseline of record R@1 = 56.3% (itq_model_1m_512.npz).

TRAINING QUARANTINE (hard rule): every learned component (expansion E, per-block
rotations R_j) may be fit ONLY on production embeddings or synthetic data —
NEVER on droplet exam rows. The exam stays out-of-distribution for all learning.
"""
from .prism_expand import PrismExpansion
from .prism_rotate import PrismBlockRotations
from .prism_encode import PrismEncoder
from .prism_probe import PrismProbe

__all__ = ["PrismExpansion", "PrismBlockRotations", "PrismEncoder", "PrismProbe"]
__version__ = "0.1.0"
