"""Tests for Phase 5B Module 11 — Crystallizer."""

import numpy as np

from reading_room.geom_config import GeometricTrainingConfig
from reading_room.holo_memory import DynamicHolographicMemory
from reading_room.crystallizer import Crystallizer


def _pairwise_mean_cos(memory: DynamicHolographicMemory, symbols: list[str]) -> float:
    total = 0.0
    count = 0
    for i in range(len(symbols)):
        vi = memory.codebook[symbols[i]]
        for j in range(i + 1, len(symbols)):
            vj = memory.codebook[symbols[j]]
            cos = float(np.dot(vi, vj)) / (float(np.linalg.norm(vi)) * float(np.linalg.norm(vj)) + 1e-12)
            total += cos
            count += 1
    return total / count if count else 0.0


# ----------------------------------------------------------------------


def test_identifies_basins() -> None:
    """Seed memory with three tightly correlated symbols and two outliers."""
    dim = 128
    mem = DynamicHolographicMemory(dim=dim)
    rng = np.random.RandomState(42)

    # centre vector for the three correlated symbols
    centre = rng.choice([-1.0, 1.0], size=dim).astype(np.float32)

    # slightly perturbed variants (each differs by one flipped element)
    va = centre.copy()
    vb = centre.copy()
    vb[rng.randint(dim)] = -vb[rng.randint(dim)]
    vc = centre.copy()
    vc[(rng.randint(dim) + 1) % dim] = -vc[(rng.randint(dim) + 1) % dim]

    mem.codebook["a"] = va
    mem.codebook["b"] = vb
    mem.codebook["c"] = vc

    # two outliers that are anti‑correlated with the centre
    mem.codebook["out1"] = -centre
    mem.codebook["out2"] = rng.choice([-1.0, 1.0], size=dim).astype(np.float32)

    cfg = GeometricTrainingConfig(basin_correlation_threshold=0.3)
    cfg.min_basin_size = 2  # type: ignore[attr-defined]

    crys = Crystallizer(mem, cfg)
    basins = crys._identify_basins()

    # At least one basin must contain all three correlated symbols
    found = any(
        set(["a", "b", "c"]).issubset(set(b["members"])) for b in basins
    )
    assert found, "Should identify a basin containing a, b, c"


def test_strengthens_basin_coherence() -> None:
    """Average pairwise cosine should increase after _strengthen_basin."""
    dim = 64
    mem = DynamicHolographicMemory(dim=dim)
    rng = np.random.RandomState(7)

    # centre bipolar vector
    centre = rng.choice([-1.0, 1.0], size=dim).astype(np.float32)

    # create three noisy real‑valued variants
    noise_scale = 0.3
    va = centre + rng.normal(scale=noise_scale, size=dim).astype(np.float32)
    vb = centre + rng.normal(scale=noise_scale, size=dim).astype(np.float32)
    vc = centre + rng.normal(scale=noise_scale, size=dim).astype(np.float32)

    mem.codebook["x"] = va
    mem.codebook["y"] = vb
    mem.codebook["z"] = vc

    members = ["x", "y", "z"]
    # centroid = sign of sum (strengthen_basin expects a bipolar centroid)
    member_vecs = np.stack([mem.codebook[s] for s in members], axis=0)
    raw_sum = np.sum(member_vecs, axis=0, dtype=np.float64)
    centroid = np.sign(raw_sum).astype(np.float32)
    centroid[centroid == 0] = 1.0

    basin = {"members": members, "centroid": centroid, "size": 3}

    cfg = GeometricTrainingConfig()
    crys = Crystallizer(mem, cfg)

    before = _pairwise_mean_cos(mem, members)
    crys._strengthen_basin(basin)
    after = _pairwise_mean_cos(mem, members)

    assert after > before + 1e-9, "Strengthening should increase intra‑basin coherence"


def test_births_composites() -> None:
    """A basin of size 5 should produce a composite symbol in the codebook."""
    dim = 32
    mem = DynamicHolographicMemory(dim=dim)
    rng = np.random.RandomState(99)
    centre = rng.choice([-1.0, 1.0], size=dim).astype(np.float32)

    members = []
    for i in range(5):
        label = f"sym{i}"
        members.append(label)
        mem.codebook[label] = centre.copy()

    # centroid of the basin
    member_vecs = np.stack([mem.codebook[s] for s in members], axis=0)
    raw_centroid = np.sum(member_vecs, axis=0, dtype=np.float64)
    centroid = np.sign(raw_centroid).astype(np.float32)
    centroid[centroid == 0] = 1.0

    basin = {"members": members, "centroid": centroid, "size": len(members)}

    cfg = GeometricTrainingConfig()
    crys = Crystallizer(mem, cfg)

    crys._birth_composites([basin])

    composite_keys = [k for k in mem.codebook if k.startswith("composite_")]
    assert len(composite_keys) >= 1, "Should have birthed at least one composite symbol"

    # verify the composite vector has the expected dimensionality
    for key in composite_keys:
        vec = mem.codebook[key]
        assert vec.shape == (dim,)
        # It must be bipolar (±1) except the zero handling already ensures values ∈ {-1,1}
        assert np.all(np.isin(vec, [-1.0, 1.0]))


def test_reduces_noise() -> None:
    """_reduce_cross_basin_noise should reduce field magnitude by ~2 %."""
    dim = 64
    mem = DynamicHolographicMemory(dim=dim)

    # set a known non‑zero field
    field_orig = np.ones(dim, dtype=np.float32) * 3.0
    mem.field = field_orig.copy()

    cfg = GeometricTrainingConfig()
    crys = Crystallizer(mem, cfg)

    orig_norm = float(np.linalg.norm(mem.field))
    crys._reduce_cross_basin_noise()
    reduced_norm = float(np.linalg.norm(mem.field))

    # After a single 2 % decay the norm should be exactly orig_norm * 0.98
    expected = orig_norm * 0.98
    tol = 1e-5 * orig_norm + 1e-12
    assert abs(reduced_norm - expected) < tol, (
        f"Expected norm {expected:.6f}, got {reduced_norm:.6f}"
    )
