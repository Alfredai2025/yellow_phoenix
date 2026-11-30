"""Per-file tests for yp_integrity. The RS property tests (t=0..16 roundtrips,
t=17 detected) are the correctness gate for the codec — trust tests, not port.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from yp_integrity import gf256, seal, verify, guard, rs_codec


# ---------- gf256 ----------
def test_gf256_mul_inverse():
    for a in (1, 2, 3, 100, 200, 255):
        assert gf256.mul(a, gf256.inverse(a)) == 1


def test_gf256_mul_commutes_with_log():
    assert gf256.mul(3, 7) == gf256.mul(7, 3)
    assert gf256.mul(0, 9) == 0


def test_generator_poly_degree():
    g = gf256.generator_poly(32)
    assert len(g) == 33 and g[0] == 1


# ---------- seal / verify ----------
def _records(n, size):
    rng = np.random.default_rng(1)
    return rng.integers(0, 256, n * size, dtype=np.uint8).tobytes()


def test_seal_deterministic():
    rec = _records(50, 64)
    assert seal.seal(rec, 64) == seal.seal(rec, 64)


def test_verify_ok():
    rec = _records(50, 64)
    root, tree = seal.build_tree(seal.chunk_records(rec, 64))
    ok, bad = verify.verify(rec, 64, root, tree[0])
    assert ok and bad is None


def test_verify_detects_and_localizes():
    rec = bytearray(_records(50, 64))
    root, tree = seal.build_tree(seal.chunk_records(bytes(rec), 64))
    rec[7 * 64 + 13] ^= 0xFF              # corrupt inside chunk 7
    ok, bad = verify.verify(bytes(rec), 64, root, tree[0])
    assert not ok and bad == 7


def test_verify_record_swap():
    rec = bytearray(_records(50, 64))
    root, tree = seal.build_tree(seal.chunk_records(bytes(rec), 64))
    # swap two whole records
    a, b = 3 * 64, 40 * 64
    rec[a:a + 64], rec[b:b + 64] = rec[b:b + 64], rec[a:a + 64]
    ok, bad = verify.verify(bytes(rec), 64, root, tree[0])
    assert not ok and bad in (3, 40)


# ---------- guard (CRC + recompute repair) ----------
def test_guard_roundtrip():
    rec = _records(20, 64)
    g = guard.wrap_all(rec, 64)
    ok, out, nrep, bad = guard.unwrap_all(g, 64)
    assert ok and out == rec and nrep == 0 and bad is None


def test_guard_detects_corruption():
    rec = _records(20, 64)
    g = bytearray(guard.wrap_all(rec, 64))
    g[5 * 68 + 10] ^= 0x01               # flip a bit inside record 5's hash
    ok, out, nrep, bad = guard.unwrap_all(bytes(g), 64)
    assert not ok and bad == 5


def test_guard_repair_via_recompute():
    rec = _records(20, 64)
    g = bytearray(guard.wrap_all(rec, 64))
    g[8 * 68 + 3] ^= 0xFF                # corrupt record 8's stored hash bytes
    ok, out, nrep, bad = guard.unwrap_all(bytes(g), 64, recompute_fn=lambda: rec[8 * 64:9 * 64])
    assert ok and nrep == 1 and bad is None and out[8 * 64:9 * 64] == rec[8 * 64:9 * 64]


# ---------- rs_codec ----------
def test_rs_clean_roundtrip():
    rng = np.random.default_rng(7)
    for _ in range(20):
        msg = rng.integers(0, 256, 223, dtype=np.uint8).tobytes()
        cw = rs_codec.encode(msg)
        data, n = rs_codec.decode(cw)
        assert data == msg and n == 0


def test_rs_corrects_up_to_16():
    rng = np.random.default_rng(11)
    for t in range(1, 17):
        msg = rng.integers(0, 256, 223, dtype=np.uint8).tobytes()
        cw = bytearray(rs_codec.encode(msg))
        pos = rng.choice(255, size=t, replace=False)
        for p in pos:
            cw[p] ^= rng.integers(1, 256)   # nonzero corruption
        data, n = rs_codec.decode(bytes(cw))
        assert data == msg and n == t, f"t={t} failed"


def test_rs_17_errors_detected_not_corrected():
    rng = np.random.default_rng(13)
    msg = rng.integers(0, 256, 223, dtype=np.uint8).tobytes()
    cw = bytearray(rs_codec.encode(msg))
    pos = rng.choice(255, size=17, replace=False)
    for p in pos:
        cw[p] ^= rng.integers(1, 256)
    try:
        rs_codec.decode(bytes(cw))
        raised = False
    except rs_codec.ReedSolomonError:
        raised = True
    assert raised, "17 errors must be flagged, not silently 'corrected'"
