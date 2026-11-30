#!/usr/bin/env python3
"""
Cl(5) Geometric Algebra — grades 0, 1, 2 only.
16 dimensions: 1 scalar + 5 vectors + 10 bivectors.
"""
import numpy as np

# Basis indexing
SCALAR = 0
E1, E2, E3, E4, E5 = 1, 2, 3, 4, 5
BIVECTORS = [(1, 2), (1, 3), (1, 4), (1, 5), (2, 3), (2, 4), (2, 5), (3, 4), (3, 5), (4, 5)]
BIVECTOR_IDX = {b: 6 + i for i, b in enumerate(BIVECTORS)}  # indices 6-15


def vector_to_mv(v):
    """Convert 5-d vector to grade-1 multivector."""
    mv = np.zeros(16)
    mv[1:6] = v
    return mv


def geometric_product(a, b):
    """Geometric product of two grade-1 multivectors.
    Returns grade-0 + grade-2 multivector (16-dim)."""
    av = a[1:6]
    bv = b[1:6]

    scalar = np.dot(av, bv)

    mv = np.zeros(16)
    mv[SCALAR] = scalar

    for i, (bi, bj) in enumerate(BIVECTORS):
        idx = 6 + i
        mv[idx] = av[bi - 1] * bv[bj - 1] - av[bj - 1] * bv[bi - 1]

    return mv


def mv_norm(mv, grade_weights=None):
    """Grade-weighted norm."""
    if grade_weights is None:
        grade_weights = {0: 1.0, 1: 0.8, 2: 0.6}

    w0 = grade_weights[0] * mv[SCALAR] ** 2
    w1 = grade_weights[1] * np.sum(mv[1:6] ** 2)
    w2 = grade_weights[2] * np.sum(mv[6:16] ** 2)
    return np.sqrt(w0 + w1 + w2)


def mv_distance(mv1, mv2, grade_weights=None):
    return mv_norm(mv1 - mv2, grade_weights)


def mv_grade(mv, threshold=0.1):
    """Dominant grade of multivector."""
    g0 = abs(mv[SCALAR])
    g1 = np.linalg.norm(mv[1:6])
    g2 = np.linalg.norm(mv[6:16])

    grades = [(0, g0), (1, g1), (2, g2)]
    grades.sort(key=lambda x: x[1], reverse=True)

    if grades[0][1] < threshold:
        return -1  # undefined
    return grades[0][0]


def mv_to_string(mv, precision=3):
    parts = [f"s:{mv[0]:.{precision}f}"]
    for i in range(1, 6):
        if abs(mv[i]) > 0.01:
            parts.append(f"e{i}:{mv[i]:.{precision}f}")
    for i, (bi, bj) in enumerate(BIVECTORS):
        if abs(mv[6 + i]) > 0.01:
            parts.append(f"e{bi}{bj}:{mv[6 + i]:.{precision}f}")
    return " + ".join(parts)


if __name__ == '__main__':
    v1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    v2 = np.array([0.7, 0.7, 0.0, 0.0, 0.0])
    mv1 = vector_to_mv(v1)
    mv2 = vector_to_mv(v2)
    prod = geometric_product(mv1, mv2)
    print(f"v1 * v2 = {mv_to_string(prod)}")
    print(f"Grade: {mv_grade(prod)}")
    print(f"Norm: {mv_norm(prod):.4f}")
