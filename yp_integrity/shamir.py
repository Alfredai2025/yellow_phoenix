"""shamir.py — Shamir secret sharing over GF(256), (K=3, N=5) default.

Key custody for the release-signing key (and the constitution's genesis seed):
the private key is split into N shares, any K reconstruct, fewer reveal nothing
(information-theoretic). This is the "invisible data, key points" instinct built
properly — the points carry no information about the secret below threshold.

Shares are NEVER committed to git. Only the public verify key may be.

Uses the shared yp_integrity.gf256 arithmetic.
"""
import json
import os

from .gf256 import mul, pow_, inverse


class ShamirError(Exception):
    pass


def split(secret, k=3, n=5, seed=None):
    """Split secret bytes into n shares; any k reconstruct.

    Returns list of share dicts: {"x": int 1..n, "y": hex of per-byte evaluations}.
    Deterministic given seed (np.random.default_rng(seed)).
    """
    if k < 2 or n < k or n > 255:
        raise ShamirError("need 2 <= k <= n <= 255")
    import numpy as np
    rng = np.random.default_rng(seed)
    shares = [{"x": i, "y": bytearray()} for i in range(1, n + 1)]
    for byte in secret:
        coeffs = [byte] + [int(rng.integers(0, 256)) for _ in range(k - 1)]
        for sh in shares:
            y = 0
            for c in reversed(coeffs):          # Horner
                y = mul(y, sh["x"]) ^ c
            sh["y"].append(y)
    for sh in shares:
        sh["y"] = bytes(sh["y"]).hex()
    return shares


def reconstruct(shares, k=3):
    """Reconstruct the secret from >= k shares via Lagrange interpolation at x=0."""
    if len(shares) < k:
        raise ShamirError(f"need at least {k} shares, got {len(shares)}")
    xs = [sh["x"] for sh in shares]
    if len(set(xs)) != len(xs):
        raise ShamirError("duplicate share x-coordinates")
    ys = [bytes.fromhex(sh["y"]) for sh in shares]
    length = len(ys[0])
    if any(len(y) != length for y in ys):
        raise ShamirError("share length mismatch")
    secret = bytearray()
    for idx in range(length):
        # Lagrange: s = sum_i y_i * prod_{j!=i} x_j / (x_j - x_i)   [eval at 0]
        acc = 0
        for i in range(len(shares)):
            num, den = 1, 1
            for j in range(len(shares)):
                if j != i:
                    num = mul(num, xs[j])
                    den = mul(den, xs[i] ^ xs[j])   # subtraction == addition in char 2
            acc ^= mul(ys[i][idx], mul(num, inverse(den)))
        secret.append(acc)
    return bytes(secret)


def save_shares(shares, directory, label):
    """Write shares to individual files (NOT in the repo). Returns list of paths."""
    os.makedirs(directory, exist_ok=True)
    paths = []
    for sh in shares:
        p = os.path.join(directory, f"{label}_share_{sh['x']}_of_{len(shares)}.json")
        with open(p, "w") as f:
            json.dump({"label": label, "k": 3, "n": len(shares), "x": sh["x"], "y": sh["y"]}, f, indent=2)
        paths.append(p)
    return paths
