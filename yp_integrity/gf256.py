"""gf256.py — GF(256) arithmetic, polynomial 0x11d (x^8+x^4+x^3+x^2+1), generator 2.

Shared by rs_codec.py (Reed-Solomon) and shamir.py (secret sharing).
Pure stdlib. Tables built once at import (exp/log, 255-cycle).
"""
_POLY = 0x11D

# exp/log tables: alpha=2 is a generator of GF(256)* under 0x11d
_EXP = [0] * 512
_LOG = [0] * 256
_x = 1
for _i in range(255):
    _EXP[_i] = _x
    _LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= _POLY
for _i in range(255, 512):
    _EXP[_i] = _EXP[_i - 255]


def add(a, b):
    return a ^ b


def sub(a, b):
    return a ^ b


def mul(a, b):
    if a == 0 or b == 0:
        return 0
    return _EXP[_LOG[a] + _LOG[b]]


def div(a, b):
    if b == 0:
        raise ZeroDivisionError("GF(256) divide by zero")
    if a == 0:
        return 0
    return _EXP[(_LOG[a] - _LOG[b]) % 255]


def pow_(a, n):
    if n == 0:
        return 1
    if a == 0:
        return 0
    return _EXP[(_LOG[a] * n) % 255]


def inverse(a):
    if a == 0:
        raise ZeroDivisionError("GF(256) inverse of zero")
    return _EXP[255 - _LOG[a]]


# ---- polynomial helpers (lists of coefficients, highest degree first) ----

def poly_mul(p, q):
    """Multiply polynomials (coeff lists, highest degree first) in GF(256)."""
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] ^= mul(a, b)
    return out


def poly_eval(p, x):
    """Horner evaluation of polynomial p at point x."""
    acc = 0
    for c in p:
        acc = mul(acc, x) ^ c
    return acc


def _normalize(p):
    while len(p) > 1 and p[0] == 0:
        p.pop(0)
    return p


def poly_divmod(dividend, divisor):
    """Polynomial long division (coeffs highest-degree first). Returns (quot, rem)."""
    rem = list(dividend)
    deg_diff = len(rem) - len(divisor)
    quot = [0] * (deg_diff + 1)
    inv_lc = inverse(divisor[0])
    while len(rem) >= len(divisor) and not (len(rem) == 1 and rem[0] == 0):
        d = len(rem) - len(divisor)
        coef = mul(rem[0], inv_lc)
        quot[deg_diff - d] = coef
        for i in range(len(divisor)):
            rem[i] ^= mul(coef, divisor[i])
        _normalize(rem)
    return quot, rem


def generator_poly(nsym):
    """RS generator polynomial prod_{i=0}^{nsym-1} (x - alpha^i), highest-first."""
    g = [1]
    for i in range(nsym):
        g = poly_mul(g, [1, _EXP[i]])  # (x - 2^i); subtraction == addition in char 2
    return g
