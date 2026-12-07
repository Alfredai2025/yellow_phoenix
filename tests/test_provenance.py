"""Stage B tests — release_sign (Ed25519 provenance) + shamir (key custody)."""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from yp_integrity import release_sign, shamir


# ---------- release_sign ----------
def test_sign_verify_roundtrip():
    priv, pub = release_sign.generate_keypair()
    m, sig = release_sign.sign_manifest(priv, "1.0.0", "ab" * 16, "deadbee")
    assert release_sign.verify_manifest(pub, m, sig)


def test_tamper_each_field_fails():
    priv, pub = release_sign.generate_keypair()
    m, sig = release_sign.sign_manifest(priv, "1.0.0", "ab" * 16, "deadbee", timestamp=12345.0)
    for field in ("version", "timestamp", "merkle_root", "git_commit"):
        tampered = dict(m)
        tampered[field] = "XXX"
        assert not release_sign.verify_manifest(pub, tampered, sig), field


def test_wrong_key_fails():
    priv, pub = release_sign.generate_keypair()
    _, pub2 = release_sign.generate_keypair()
    m, sig = release_sign.sign_manifest(priv, "1.0.0", "ab" * 16, "deadbee")
    assert not release_sign.verify_manifest(pub2, m, sig)


def test_private_key_roundtrip_bytes():
    priv, pub = release_sign.generate_keypair()
    priv2 = release_sign.private_from_bytes(release_sign.private_key_bytes(priv))
    m, sig = release_sign.sign_manifest(priv2, "2.0.0", "cd" * 16, "cafe")
    assert release_sign.verify_manifest(pub, m, sig)


# ---------- shamir ----------
SECRET = b"YP_COMMUNITY_BUILD-genesis-seed"


def test_split_reconstruct_all_combos():
    shares = shamir.split(SECRET, k=3, n=5, seed=7)
    for combo in itertools.combinations(shares, 3):
        assert shamir.reconstruct(list(combo), k=3) == SECRET


def test_all_five_reconstruct():
    shares = shamir.split(SECRET, k=3, n=5, seed=7)
    assert shamir.reconstruct(shares, k=3) == SECRET


def test_four_reconstruct():
    shares = shamir.split(SECRET, k=3, n=5, seed=7)
    assert shamir.reconstruct(shares[:4], k=3) == SECRET


def test_two_shares_reveal_nothing():
    """Below threshold, reconstruction must not yield the secret (information-
    theoretic privacy). 2 shares cannot determine a degree-2 polynomial's value
    at 0: every candidate secret is equally consistent."""
    shares = shamir.split(SECRET, k=3, n=5, seed=7)
    try:
        out = shamir.reconstruct(shares[:2], k=3)
        raised = False
    except shamir.ShamirError:
        raised = True
    assert raised or out != SECRET


def test_known_answer_deterministic():
    """Fixed seed -> fixed shares (KAT reproducibility)."""
    a = shamir.split(SECRET, k=3, n=5, seed=99)
    b = shamir.split(SECRET, k=3, n=5, seed=99)
    assert a == b
    assert shamir.reconstruct(a[:3], k=3) == SECRET


def test_binary_secret_roundtrip():
    secret = bytes(range(256))
    shares = shamir.split(secret, k=3, n=5, seed=1)
    assert shamir.reconstruct([shares[0], shares[2], shares[4]], k=3) == secret
