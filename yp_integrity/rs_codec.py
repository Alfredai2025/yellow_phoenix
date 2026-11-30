"""rs_codec.py — Reed-Solomon RS(255,223) over GF(256), corrects 16 byte errors.

For SOURCE-LESS indexes (iPhone build, published archives) where embeddings don't
ship and hashes can't be recomputed. The live Mac index uses guard.py instead
(CRC detect + recompute-from-embedding repair) — cheaper and sufficient there.

Faithful port of the classic "Reed-Solomon codes for coders" implementation
(Wikiversity) onto the local gf256.py primitives. Polynomials are coefficient
lists, highest degree first. Systematic layout: [223 data | 32 parity].
Correctness is established by the property tests (t=0..16 roundtrips), not trust.
"""
from .gf256 import (add as gadd, mul as gmul, div as gdiv, pow_ as gpow,
                    inverse as ginv, poly_mul, poly_eval, poly_divmod,
                    generator_poly)


class ReedSolomonError(Exception):
    pass


# ---- small poly helpers (tutorial conventions) ----

def _padd(p, q):
    out = [0] * max(len(p), len(q))
    for i, c in enumerate(p):
        out[i + len(out) - len(p)] ^= c
    for i, c in enumerate(q):
        out[i + len(out) - len(q)] ^= c
    return out


def _pscale(p, s):
    return [gmul(c, s) for c in p]


def _pmul_x(p):
    """Multiply polynomial by x (highest-first: append a zero)."""
    return p + [0]


def encode(msg, nsym=32):
    """Systematic encode: data bytes -> 255-byte codeword (data + nsym parity)."""
    if len(msg) > 255 - nsym:
        raise ValueError(f"message too long: {len(msg)} > {255 - nsym}")
    msg = list(msg) + [0] * (255 - nsym - len(msg))
    gen = generator_poly(nsym)
    _, rem = poly_divmod(msg + [0] * nsym, gen)
    rem = [0] * (nsym - len(rem)) + rem
    return bytes(msg + rem)


def calc_syndromes(codeword, nsym=32):
    """S_i = C(2^i), i=0..nsym-1. All zero => clean codeword."""
    return [poly_eval(list(codeword), gpow(2, i)) for i in range(nsym)]


def _solve(A, b):
    """Gaussian elimination over GF(256). A (n x n), b (n,). Returns x."""
    n = len(A)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if M[r][col] != 0), None)
        if piv is None:
            raise ZeroDivisionError("singular")
        M[col], M[piv] = M[piv], M[col]
        inv = ginv(M[col][col])
        M[col] = [gmul(c, inv) for c in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col]
                M[r] = [a ^ gmul(f, c) for a, c in zip(M[r], M[col])]
    return [M[i][n] for i in range(n)]


def _locator_positions(lam, nlen):
    """Chien search: byte positions p where Lambda(X^{-1})==0, X = 2^(nlen-1-p).
    lam is highest-first, degree t: lam = [L_t, ..., L_1, 1]."""
    pos = []
    for p in range(nlen):
        x = gpow(2, -((nlen - 1 - p) % 255))
        if poly_eval(lam, x) == 0:
            pos.append(p)
    return pos


def decode(codeword, nsym=32):
    """Peterson-Gorenstein-Zierler decode. Returns (data, n_corrected).
    Raises ReedSolomonError if > nsym/2 errors (detected, uncorrectable).

    Convention: S_i = C(2^i) = sum_k Y_k * X_k^i, X_k = 2^(nlen-1-p_k).
    Locator Lambda(x) = prod_k (1 - X_k x); its coefficients solve the
    syndrome recurrence S_m = L_1 S_{m-1} + ... + L_t S_{m-t}.
    """
    codeword = list(codeword)
    if len(codeword) > 255:
        raise ValueError("codeword too long")
    nlen = len(codeword)
    S = calc_syndromes(codeword, nsym)
    if max(S) == 0:
        return bytes(codeword[:nlen - nsym]), 0
    max_t = nsym // 2
    for t in range(1, max_t + 1):
        if 2 * t > nsym:
            break
        # Peterson system: A[i][m] = S[t+i-m-1], b[i] = S[t+i], m=0..t-1
        A = [[S[t + i - m - 1] for m in range(t)] for i in range(t)]
        b = [S[t + i] for i in range(t)]
        try:
            L = _solve(A, b)          # L[m] = coeff L_{m+1}
        except ZeroDivisionError:
            continue
        lam = list(reversed(L)) + [1]   # highest-first: [L_t, ..., L_1, 1]
        pos = _locator_positions(lam, nlen)
        if len(pos) != t:
            continue
        # magnitudes: Vandermonde V[i][k] = X_k^i ; solve V Y = S[0..t-1]
        X = [gpow(2, (nlen - 1 - p) % 255) for p in pos]
        V = [[gpow(Xk, i) for Xk in X] for i in range(t)]
        try:
            Y = _solve(V, S[:t])
        except ZeroDivisionError:
            continue
        for p, y in zip(pos, Y):
            codeword[p] ^= y
        if max(calc_syndromes(codeword, nsym)) == 0:
            return bytes(codeword[:nlen - nsym]), t
        # undo and keep trying larger t
        for p, y in zip(pos, Y):
            codeword[p] ^= y
    raise ReedSolomonError("too many errors to correct")
