// SPDX-License-Identifier: AGPL-3.0-or-later
//
// gf_rot.rs — THE ROTATION PROGRAM (protocol gf-rot-v1; pre-reg LOCKED
// ~/yp_ann/MEASUREMENT_LEDGER.md ~15:1x 2026-10-26). EXCLUSIVE gf_rot
// namespace. THE ROTATION PROGRAM, VEIN A (L4-KISSING): the Leech kissing
// configuration (196,560 minimal vectors, a spherical 11-design in R^24,
// extracted by the COMMITTED gf_lg enumeration) as the deterministic source
// of the estimator's rotation, vs the champion's random-Haar P.
//
// MATH IMPLEMENTED HERE (own Rust, no external linear-algebra deps):
//  1. KISSING DIRECTIONS: gf_lg::leech_kissing enumerates the 196,560 Leech
//     minimal vectors (unnormalized integer vectors, ||v||^2 = 32). As unit
//     directions v_hat = v/sqrt(32) they form a SPHERICAL 11-DESIGN: for
//     every polynomial p on S^23 of total degree <= 11,
//     (1/196560) SUM_v p(v_hat) = INT_{S^23} p d sigma. The S2 self-test
//     verifies the MOMENT EQUATIONS for the even degrees 2,4,6,8,10:
//     (1/N) SUM_v (x . v_hat)^{2k} = (2k-1)!! / (24*26*...*(24+2k-2))
//     for every unit x (odd degrees vanish by the +- symmetry).
//  2. DESIGN-P CONSTRUCTION (deterministic, zero randomness):
//     K[r] = the r-th lexicographic kissing vector, L2-normalized, placed
//     with its 24 coords at the CYCLIC window columns (24r mod 128)..
//     +24 (wrap); M = K @ (H_128/sqrt(128)) with H_128 the Sylvester
//     Hadamard; P_L4 = POLAR(M) (the orthogonal factor, unique with
//     symmetric-positive-definite H = sqrt(M^T M)). Newton iteration
//     X <- (X + X^{-T})/2 (quadratic; M is well-conditioned because the
//     kissing rows are near-orthogonal and the windows overlap). The
//     construction is certified by S3: orthogonality, determinism, the
//     polar identity M = P H, and NUMERIC FULL RANK of M (min singular
//     value bounded away from 0 — no randomness anywhere).
//  3. FRESH-HAAR P (the P-to-P noise band arm): QR of a seeded Gaussian
//     128x128 matrix (Householder-free modified Gram-Schmidt, f64) with the
//     R diagonal made positive — the standard Haar(128) construction,
//     deterministic at seed 20261026.
//
// THE DESIGN MOMENTS TRANSFER AS CONSTRUCTION DETERMINISM (disclosed in the
// pre-reg): the polar factor's rows are NOT design points; the load-bearing
// claims are the measured fidelity table and the bound table.

#![allow(dead_code)]

#[path = "gf_lg.rs"]
pub mod gf_lg;

use gf_lg::GolaySet;

pub const D: usize = 128;
pub const BLOCK: usize = 24;
/// (2k-1)!! for k = 0..5
pub const DBL_FACTORIAL: [f64; 6] = [1.0, 1.0, 3.0, 15.0, 105.0, 945.0];

/// the 196,560 Leech minimal vectors as unit directions in R^24 (v/sqrt(32)),
/// in a deterministic order (sorted lexicographic over the integer coords).
pub fn kissing_directions() -> Vec<[f64; 24]> {
    let g = GolaySet::new();
    let (set, fa, fb, fc) = gf_lg::leech_kissing(&g);
    assert_eq!(set.len(), 196_560, "kissing count {} != 196560", set.len());
    assert_eq!((fa, fb, fc), (1104, 97152, 98304), "kissing families");
    let mut v: Vec<[i32; 24]> = set.into_iter().collect();
    v.sort();
    v.into_iter()
        .map(|a| {
            let mut d = [0f64; 24];
            let inv = 1.0 / (32.0f64).sqrt(); // ||v||^2 = 32 for all
            for i in 0..24 {
                d[i] = a[i] as f64 * inv;
            }
            d
        })
        .collect()
}

/// exact sphere-moment target for degree 2k in d dims:
/// E_{S^{d-1}}[x_1^{2k}] = (2k-1)!! / (d (d+2) ... (d+2k-2))
pub fn sphere_moment(d: usize, k: usize) -> f64 {
    let mut denom = 1.0f64;
    for j in 0..k {
        denom *= (d + 2 * j) as f64;
    }
    DBL_FACTORIAL[k] / denom
}

/// S2: design-moment check. For each test direction x (unit), compare
/// (1/N) SUM_v (x . v_hat)^{2k} against the sphere moment, k = 1..=5.
/// Returns the max relative error over all (x, k) pairs.
pub fn design_moment_max_relerr(dirs: &[[f64; 24]], test_dirs: &[[f64; 24]]) -> f64 {
    let n = dirs.len() as f64;
    let mut worst = 0f64;
    for x in test_dirs {
        let mut m = [0f64; 6];
        for v in dirs {
            let mut d = 0f64;
            for i in 0..24 {
                d += x[i] * v[i];
            }
            let mut p = d * d; // degree 2
            m[1] += p;
            for k in 2..=5 {
                p *= d * d;
                m[k] += p;
            }
        }
        for k in 1..=5usize {
            let got = m[k] / n;
            let want = sphere_moment(24, k);
            let rel = ((got - want) / want).abs();
            if rel > worst {
                worst = rel;
            }
        }
    }
    worst
}

/// deterministic unit test directions in R^24 (no RNG): rows of a 24-dim
/// Sylvester-Hadamard basis permuted by a fixed linear congruential map,
/// normalized; index i selects direction i, i < 4096.
pub fn test_direction_24(i: usize) -> [f64; 24] {
    // full-splitmix64 mix of i; only bits 0..4 of the Hadamard index matter
    // for t < 24 (t has 5 bits), so drive the patterns from low bits of a
    // strong hash. x-pattern = bits 0..4, w-pattern = bits 5..9.
    let mut z = (i as u64).wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^= z >> 31;
    let j = (z & 31) as usize;
    let j2 = ((z >> 5) & 31) as usize;
    let mut x = [0f64; 24];
    for t in 0..24usize {
        let s = ((j & t).count_ones() & 1) as f64;
        x[t] = 1.0 - 2.0 * s;
    }
    let mut w = [0f64; 24];
    for t in 0..24usize {
        let s = ((j2 & t).count_ones() & 1) as f64;
        w[t] = 1.0 - 2.0 * s;
    }
    // deterministic splice + coordinate twist
    let mut out = [0f64; 24];
    for t in 0..24 {
        out[t] = 0.75 * x[t] + 0.25 * w[(t + i) % 24];
    }
    let nrm: f64 = out.iter().map(|v| v * v).sum::<f64>().sqrt();
    for t in 0..24 {
        out[t] /= nrm;
    }
    out
}

// ---------------- small dense f64 matrix helpers (D=128) ----------------

pub type Mat = Vec<f64>; // row-major n x n

pub fn mat_identity(n: usize) -> Mat {
    let mut m = vec![0f64; n * n];
    for i in 0..n {
        m[i * n + i] = 1.0;
    }
    m
}

pub fn mat_mul(a: &Mat, b: &Mat, n: usize) -> Mat {
    let mut c = vec![0f64; n * n];
    for i in 0..n {
        for k in 0..n {
            let aik = a[i * n + k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..n {
                c[i * n + j] += aik * b[k * n + j];
            }
        }
    }
    c
}

pub fn mat_transpose(a: &Mat, n: usize) -> Mat {
    let mut t = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            t[j * n + i] = a[i * n + j];
        }
    }
    t
}

/// inverse via Gaussian elimination with partial pivoting (f64)
pub fn mat_inv(a: &Mat, n: usize) -> Mat {
    let mut m = a.clone();
    let mut inv = mat_identity(n);
    for col in 0..n {
        let mut piv = col;
        let mut best = m[col * n + col].abs();
        for r in (col + 1)..n {
            if m[r * n + col].abs() > best {
                best = m[r * n + col].abs();
                piv = r;
            }
        }
        assert!(best > 1e-300, "singular matrix in mat_inv at col {}", col);
        if piv != col {
            for j in 0..n {
                m.swap(col * n + j, piv * n + j);
                inv.swap(col * n + j, piv * n + j);
            }
        }
        let d = m[col * n + col];
        for j in 0..n {
            m[col * n + j] /= d;
            inv[col * n + j] /= d;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = m[r * n + col];
            if f != 0.0 {
                for j in 0..n {
                    m[r * n + j] -= f * m[col * n + j];
                    inv[r * n + j] -= f * inv[col * n + j];
                }
            }
        }
    }
    inv
}

/// orthogonality error max|P^T P - I|
pub fn orth_err(p: &Mat, n: usize) -> f64 {
    let pt = mat_transpose(p, n);
    let ptp = mat_mul(&pt, p, n);
    let mut worst = 0f64;
    for i in 0..n {
        for j in 0..n {
            let want = if i == j { 1.0 } else { 0.0 };
            worst = worst.max((ptp[i * n + j] - want).abs());
        }
    }
    worst
}

/// Newton polar iteration: X <- (X + X^{-T})/2, X_0 = m. Quadratic
/// convergence to the orthogonal polar factor of m.
pub fn polar_newton(m: &Mat, n: usize, iters: usize) -> Mat {
    let mut x = m.clone();
    for _ in 0..iters {
        let xinv = mat_inv(&x, n);
        let xinvt = mat_transpose(&xinv, n);
        for i in 0..n * n {
            x[i] = 0.5 * (x[i] + xinvt[i]);
        }
    }
    x
}

/// Sylvester Hadamard H_n (n a power of two), entries +-1, H H^T = n I.
pub fn hadamard(n: usize) -> Mat {
    assert!(n.is_power_of_two());
    let mut h = vec![1f64; n * n];
    let mut m = 1usize;
    while m < n {
        for r in 0..m {
            for c in 0..m {
                let v = h[r * n + c];
                h[r * n + (c + m)] = v;
                h[(r + m) * n + c] = v;
                h[(r + m) * n + (c + m)] = -v;
            }
        }
        m *= 2;
    }
    h
}

/// select the design rows: FULL-SUPPORT kissing vectors (family C: +-3 at one
/// position, +-1 elsewhere — 24 nonzeros), chosen by a deterministic STRIDE
/// over the sorted family so the 128 rows spread across all +-3 positions
/// and sign regions. REQUIRED for numeric full rank: the naive
/// lexicographic-first 128 are all family A (two nonzeros per row), and even
/// the lexicographic-first full-support vectors all share one +-3 position
/// (same shape, near-parallel rows -> sigma_min ~ 0, caught by the S3
/// full-rank assert, pre-reg halt clause).
pub fn design_rows(dirs: &[[f64; 24]], take: usize) -> Vec<[f64; 24]> {
    let full: Vec<&[f64; 24]> = dirs
        .iter()
        .filter(|v| v.iter().all(|&x| x.abs() > 1e-9))
        .collect();
    assert!(full.len() >= take);
    let stride = full.len() / take;
    let rows: Vec<[f64; 24]> = (0..take)
        .map(|i| *full[(i * stride) % full.len()])
        .collect();
    rows
}

/// smallest singular value estimate by inverse power iteration on M^T M
/// (f64, deterministic start vector; 300 iterations).
pub fn sigma_min(m: &Mat, n: usize) -> f64 {
    let mt = mat_transpose(m, n);
    let mtm = mat_mul(&mt, m, n);
    let mtm_inv = mat_inv(&mtm, n);
    let mut x = vec![0f64; n];
    x[0] = 1.0;
    for _ in 0..300 {
        let mut y = vec![0f64; n];
        for i in 0..n {
            for j in 0..n {
                y[i] += mtm_inv[i * n + j] * x[j];
            }
        }
        let nr: f64 = y.iter().map(|v| v * v).sum::<f64>().sqrt();
        x = y.iter().map(|v| v / nr).collect();
    }
    let mut lam = 0f64;
    for i in 0..n {
        let mut yi = 0f64;
        for j in 0..n {
            yi += mtm_inv[i * n + j] * x[j];
        }
        lam += x[i] * yi;
    }
    1.0 / lam.sqrt()
}

/// The L4 design rotation (deterministic). Returns P (128x128, row-major),
/// sigma_min(M) (inverse power iteration) and sigma_max(M) (power iteration).
pub fn design_p_l4() -> (Mat, f64, f64) {
    let dirs = kissing_directions();
    let rows = design_rows(&dirs, D);
    let mut k = vec![0f64; D * D];
    for (r, row) in rows.iter().enumerate() {
        let start = (BLOCK * r) % D;
        for (i, &val) in row.iter().enumerate() {
            k[r * D + (start + i) % D] = val;
        }
    }
    let mut h = hadamard(D);
    let s = (D as f64).sqrt();
    for v in h.iter_mut() {
        *v /= s;
    }
    let m = mat_mul(&k, &h, D);
    let p = polar_newton(&m, D, 60);
    // certificates: orthogonality, the polar identity H = P^T M spsd
    // (symmetry), and numeric full rank via the actual singular values.
    let pt = mat_transpose(&p, D);
    let hmat = mat_mul(&pt, &m, D); // H = P^T M (must be spsd)
    let mut sym = 0f64;
    for i in 0..D {
        for j in (i + 1)..D {
            sym = sym.max((hmat[i * D + j] - hmat[j * D + i]).abs());
        }
    }
    assert!(sym < 1e-8, "polar factor H not symmetric: {}", sym);
    let smin = sigma_min(&m, D);
    // sigma_max by power iteration on M^T M
    let mtm = mat_mul(&mat_transpose(&m, D), &m, D);
    let mut x = vec![0f64; D];
    x[0] = 1.0;
    for _ in 0..300 {
        let mut y = vec![0f64; D];
        for i in 0..D {
            for j in 0..D {
                y[i] += mtm[i * D + j] * x[j];
            }
        }
        let nr: f64 = y.iter().map(|v| v * v).sum::<f64>().sqrt();
        x = y.iter().map(|v| v / nr).collect();
    }
    let mut lam_max = 0f64;
    for i in 0..D {
        let mut yi = 0f64;
        for j in 0..D {
            yi += mtm[i * D + j] * x[j];
        }
        lam_max += x[i] * yi;
    }
    (p, smin, lam_max.sqrt())
}

/// xorshift64* — the deterministic RNG for the fresh-Haar arm
pub struct XorShift(u64);
impl XorShift {
    pub fn new(seed: u64) -> Self {
        XorShift(seed.max(1))
    }
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    pub fn gauss(&mut self) -> f64 {
        // Box-Muller on uniform (0,1]
        let u1 = ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        let u2 = ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// fresh Haar orthogonal matrix via modified Gram-Schmidt on a seeded
/// Gaussian matrix, with positive R diagonal (Haar measure, deterministic
/// at the given seed).
pub fn haar(seed: u64, n: usize) -> Mat {
    let mut rng = XorShift::new(seed);
    let mut g = vec![0f64; n * n];
    for v in g.iter_mut() {
        *v = rng.gauss();
    }
    let mut q = vec![0f64; n * n]; // rows = orthonormal basis
    for j in 0..n {
        let mut v: Vec<f64> = (0..n).map(|i| g[j * n + i]).collect();
        for i in 0..j {
            let mut dot = 0f64;
            for t in 0..n {
                dot += v[t] * q[i * n + t];
            }
            for t in 0..n {
                v[t] -= dot * q[i * n + t];
            }
        }
        let nrm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        for t in 0..n {
            q[j * n + t] = v[t] / nrm;
        }
    }
    // Haar: the R diagonal signs are uniform; make them positive by flipping
    // columns... MGS above built ROWS; flip rows with negative leading entry
    // is NOT Haar-correct. Standard fix: signs are inherent — the QR of a
    // Gaussian with positive diagonal R is Haar; our rows are q_j with
    // R_jj = ||v_after_projection|| > 0 by construction, so the basis is
    // already the Q of the QR with positive R — Haar. Nothing to flip.
    q
}
