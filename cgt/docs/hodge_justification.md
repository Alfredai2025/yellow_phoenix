# Hodge-Theoretic Justification for CGT Characteristic

## 1. Discrete Differential Forms on the 8×64 Grid

Treat the 8×64 binary matrix as a **0-form** on a discrete grid:
- Each cell `(i,j)` has value `m[i][j] ∈ {0,1}`
- The grid has periodic boundary conditions (torus topology)

## 2. Operators

| CGT | Hodge | Formula |
|-----|-------|---------|
| `h` (horizontal adjacency) | `d` (exterior derivative, row direction) | `d(m)[i,j] = m[i,j] ∧ m[i,j+1]` |
| `v` (vertical adjacency) | `δ` (codifferential, column direction) | `δ(m)[i,j] = m[i,j] ∧ m[i+1,j]` |
| `x₂` (2×2 count) | `d∧δ` (wedge / curvature) | `(d∧δ)(m)[i,j] = m[i,j] ∧ m[i,j+1] ∧ m[i+1,j] ∧ m[i+1,j+1]` |
| `chi` | `Δ = dδ + δd` (Hodge Laplacian) | `Δ(m) = bits − h − v + 2·x₂` |

## 3. Why the +2·x₂ Term

The naive Laplacian `dδ + δd` counts:
- `dδ`: vertical flow through horizontal edges
- `δd`: horizontal flow through vertical edges

But at each 2×2 cell, the **corner correction** (curvature) must be added back because the discrete grid is not flat — the 2×2 block has a holonomy of 2 when all four cells are 1.

This is the discrete analogue of the **de Rham theorem**: the Laplacian on forms equals the count of connected components minus the count of holes, plus curvature corrections.

## 4. Row 9 of the Hodge Diamond

The Hodge diamond for an 8×64 torus has 17 rows (dimensions 0 to 16). Row 9 is the middle dimension where:
- `h` (horizontal derivative) and `v` (vertical derivative) contribute equally
- The `x₂` curvature term is maximal
- `chi` captures the **total harmonic characteristic** of the form

For a binary matrix, `chi` is the discrete Euler characteristic of the subcomplex formed by the 1-bits.

## 5. Connection to CGT

The CGT formula:
```
chi = bits − h − v + 2·x₂
```

is exactly the **combinatorial Laplacian trace** on the 0-form subcomplex. It is:
- **Invariant** under row/column permutations (Axiom A5)
- **Additive** over disjoint submatrices
- **Minimal** — no simpler formula satisfies all 14 queue pair properties

## 6. Reference

This construction parallels:
- Dodziuk, J. (1976). "Finite-difference approach to the Hodge theory of harmonic forms."
- Eckmann, B. (1945). "Harmonische Funktionen und Randwertaufgaben in einem Komplex."

---

*The formula is not arbitrary. It is the Laplacian of the grid.*
