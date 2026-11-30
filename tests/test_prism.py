"""Per-file tests for the prism module (run before anything else, per build order).
Covers: shapes (8x64=512), orthogonality (E and every R_j), determinism,
per-band bit balance in [0.48, 0.52], 1K-vector roundtrip. Synthetic data only
(training quarantine: never droplet rows)."""
import numpy as np

from prism import PrismExpansion, PrismBlockRotations, PrismEncoder, PrismProbe
from prism.prism_encode import BALANCE_LO, BALANCE_HI

SEED = 20260926
N = 1000
D = 384


def _synth(n=N, d=D, seed=123):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    return X


def _fit(init="random-orthogonal", iters=5, X=None):
    X = _synth() if X is None else X
    exp = PrismExpansion(init=init, seed=SEED).fit(X)
    rot = PrismBlockRotations(iters=iters, init="givens45", seed=SEED).fit(exp.transform(X))
    return exp, rot


# ---------- expansion ----------
def test_expansion_shape():
    exp, _ = _fit()
    assert exp.transform(_synth(7)).shape == (7, 512)


def test_expansion_orthogonality():
    exp, _ = _fit()
    assert exp.is_orthogonal(atol=1e-3)


def test_expansion_pca_init_also_orthogonal():
    exp, _ = _fit(init="pca-informed")
    assert exp.is_orthogonal(atol=1e-3)


def test_expansion_norm_preserving():
    exp, _ = _fit()
    X = _synth(50)
    assert np.allclose(np.linalg.norm(exp.transform(X), axis=1),
                       np.linalg.norm(X - exp.mu_, axis=1), atol=1e-2)


# ---------- rotations ----------
def test_rotations_orthogonality():
    _, rot = _fit()
    assert rot.is_orthogonal(atol=1e-3)


def test_rotations_givens_init_orthogonal():
    rot = PrismBlockRotations(iters=0, init="givens45")
    R = rot._init_rotation(np.random.default_rng(0))
    assert np.allclose(R @ R.T, np.eye(64), atol=1e-5)


def test_rotations_transform_shape():
    exp, rot = _fit()
    V = exp.transform(_synth(33))
    assert rot.transform(V).shape == (33, 512)


# ---------- encoder ----------
def test_encode_shapes_and_roundtrip():
    exp, rot = _fit()
    enc = PrismEncoder(exp, rot)
    H = enc.encode_from_emb(_synth())
    assert H.shape == (N, 64)
    assert H.dtype == np.uint8
    assert enc.n_bits == 512 == 8 * 64


def test_encode_bit_balance():
    exp, rot = _fit()
    enc = PrismEncoder(exp, rot)
    bits = np.unpackbits(enc.encode_from_emb(_synth()), axis=1)
    bal = bits.reshape(N, 8, 64).mean(axis=(0, 2))
    assert np.all((bal >= BALANCE_LO) & (bal <= BALANCE_HI)), bal


def test_encode_deterministic():
    exp, rot = _fit()
    enc = PrismEncoder(exp, rot)
    X = _synth(200)
    assert np.array_equal(enc.encode_from_emb(X), enc.encode_from_emb(X))


def test_encode_queries_skips_balance_assert():
    exp, rot = _fit()
    enc = PrismEncoder(exp, rot)
    assert enc.encode_queries_from_emb(_synth(1)).shape == (1, 64)


# ---------- probe ----------
def test_probe_borderline_order():
    qrv = np.array([[3.0, -0.1, 1.5, 0.05]], dtype=np.float32)
    order = PrismProbe.borderline_bit_order(qrv)
    assert list(order[:2]) == [3, 1]          # smallest |value| first


def test_probe_candidates_nonempty():
    exp, rot = _fit()
    enc = PrismEncoder(exp, rot)
    X = _synth(2000)
    doc_hashes = enc.encode_from_emb(X)
    q = _synth(1)
    qcode = enc.encode_queries_from_emb(q)[0]
    qrv = enc.rotated_values(q)[0]
    probe = PrismProbe(base_radius=10, n_probe_bits=4)
    ids = probe.candidate_ids(qcode, qrv, doc_hashes)
    assert len(ids) > 0
    assert ids.dtype == np.int64
