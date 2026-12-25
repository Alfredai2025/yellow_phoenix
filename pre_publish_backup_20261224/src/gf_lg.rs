// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer
//
// gf_lg.rs — LEECH-GOLAY CELL, STAGE L1: the algebraic lattice quantizer
// (protocol gf-lg-v1; pre-reg LOCKED ~/yp_ann/MEASUREMENT_LEDGER.md
// ~10:0x 2026-10-26). EXCLUSIVE gf_lg namespace.
//
// MATH IMPLEMENTED HERE (own Rust; public-domain SPLAG-class algorithms;
// documentation: Conway & Sloane, SPLAG 3rd ed. — Ch.4 Construction A,
// Ch.11 the hexacode/MOG construction of the Golay code; construction
// statements cross-checked against the Wikipedia articles "Leech lattice"
// (Construction via the binary Golay code) and "Hexacode", 2026-10-26):
//
//  1. GF(4) = {0,1,w,w2}, w^2 = w+1 (irreducible x^2+x+1), element e =
//     u + v*w encoded as e = u | v<<1 (0=(0,0), 1=(1,0), w=(0,1), w2=(1,1)).
//  2. HEXACODE H = [6,3,4] over GF(4): H = {(a,b,c,f(1),f(w),f(w2)) :
//     f(x) = a x^2 + b x + c} (Conway; SPLAG Ch.11). Weight enumerator
//     0^1 4^45 6^18 (self-tested).
//  3. GOLAY G = [24,12,8] via the hexacode ("MOG" form): a 4x6 binary
//     matrix M (rows m0..m3, cols 0..5) is a Golay word iff
//       (i) per-column parity equals the top-row entry: m1+m2+m3 = 0 (mod 2)
//           in every column,
//       (ii) the score m1 + w*m2 + w2*m3 (elementwise over GF(4)) is a
//           hexacodeword.
//     Per column the map (m1,m2,m3) -> (score, t=m1+m2+m3) is a bijection
//     F_2^3 -> GF(4) x F_2 (proof: with s = u + v*w the unique solution of
//     (score, t) = (s, 0) is (m1,m2,m3) = (v, u, u+v)), hence |G| =
//     |H| * 2^6 = 4096. Bit layout: dim i (column i) occupies word bits
//     4i+0..4i+3 = (m0,m1,m2,m3). Verified by self-test against the
//     enumerator 1 + 759 x^8 + 2576 x^12 + 759 x^16 + x^24 and against an
//     independent quadratic-residue construction of G23 + parity extension.
//  4. LEECH (SPLAG/Wikipedia "using the binary Golay code"): a in Z^24 is
//     in L (unnormalized) iff
//       (i)   sum_i a_i == 4*a_j (mod 8) for every j,
//       (ii)  for each r in 0..4, the indicator word {i : a_i == r (mod 4)}
//             is in the Golay code.
//     Lambda = 2^{-3/2} * L = L / sqrt(8) is even unimodular, min norm 4,
//     kissing number 196560. Self-tests: the three minimal-vector families
//     ((+-4,+-4,0^22): 1104; (2^8 on an octad, even # of minus): 759*128;
//     (+-3,+-1^23) indexed by (codeword, position): 4096*24), a bounded
//     enumeration exclusion of every other ||a||^2 <= 32 shape, closure /
//     generator-determinant / evenness checks, and containment of all
//     196560 in the Construction-A superlattice below.
//  5. QUANTIZER LATTICES (the L1 deliverable). Per the pre-reg, the
//     quantizer works in the Construction-A class scaling:
//       GOLAY BLOCK  Lambda_A = { (c + 2z)/sqrt(8) : c in G, z in Z^24 }
//         (densest in its scale class; min norm 1/2; covolume 2^-24;
//          CONTAINS Lambda_Leech with index 2^24 — verified numerically).
//       E8 BLOCK (the 8 leftover dims): E8 = { (c + 2z)/2 : c in H8, z in
//         Z^8 }, H8 = [8,4,4] extended Hamming (generator [I4|B], B rows =
//         1^4+e_i) — kissing 240 (self-tested).
//     Exact nearest-point decode per block by separability: for target y
//     and per-block global scale s, with v_i = 2*sqrt(2)*y_i/s (Golay) the
//     per-coset cost decomposes as cost(c) = F0 + sum_{i: c_i=1} d_i with
//     F0 = sum_i e_i(0), d_i = e_i(1)-e_i(0), e_i(c) = (v_i - c -
//     2*rint((v_i-c)/2))^2, so the nearest coset is an exact 4096-way
//     minimum (per-coordinate nearest integer is optimal per coset because
//     2*Z^24 is rectangular; the mission's "exhaustive over the 2^12 coset
//     representatives + parity-fix" — at L1 the parity fix is not needed
//     because the quantizer target IS Lambda_A; Leech-restricted decoding
//     is documented as L1-polish/L2 material). Implemented as two 12-dim
//     subset-sum LUTs per (block, scale) + a linear 4096-way scan.
//
// NO external lattice/algebra libraries. Everything below is self-contained.

#![allow(dead_code)]

// ---------------- GF(4) ----------------
// elements: 0=0, 1=1, 2=w, 3=w2 ; w^2 = w+1, w^3 = 1.
pub const GF4_MUL: [[u8; 4]; 4] = [
    [0, 0, 0, 0],
    [0, 1, 2, 3],
    [0, 2, 3, 1],
    [0, 3, 1, 2],
];
#[inline]
pub fn gf4_add(a: u8, b: u8) -> u8 { a ^ b }
#[inline]
pub fn gf4_mul(a: u8, b: u8) -> u8 { GF4_MUL[a as usize][b as usize] }
/// element e = u + v*w  ->  (u, v)
#[inline]
pub fn gf4_uv(e: u8) -> (u8, u8) { (e & 1, e >> 1) }

// ---------------- hexacode ----------------
/// All 64 hexacodewords as [u8;6] over GF(4): (a,b,c,f(1),f(w),f(w2)),
/// f(x) = a x^2 + b x + c.
pub fn hexacode_words() -> [[u8; 6]; 64] {
    let mut out = [[0u8; 6]; 64];
    let mut n = 0usize;
    for a in 0..4u8 {
        for b in 0..4u8 {
            for c in 0..4u8 {
                let f1 = gf4_add(gf4_add(gf4_mul(a, 1), gf4_mul(b, 1)), c); // f(1)=a+b+c
                let fw = gf4_add(gf4_add(gf4_mul(a, 3), gf4_mul(b, 2)), c); // a w2 + b w + c
                let fw2 = gf4_add(gf4_add(gf4_mul(a, 2), gf4_mul(b, 3)), c); // a w + b w2 + c
                out[n] = [a, b, c, f1, fw, fw2];
                n += 1;
            }
        }
    }
    out
}

/// hexacode weight enumerator check -> (w0, w4, w6) counts; expect (1, 45, 18)
pub fn hexacode_weight_check() -> [usize; 7] {
    let h = hexacode_words();
    let mut cnt = [0usize; 7];
    for w in h.iter() {
        let wt = w.iter().filter(|&&x| x != 0).count();
        cnt[wt] += 1;
    }
    cnt
}

// ---------------- Golay [24,12,8] ----------------
/// Bit layout: column (dim) i occupies bits 4i..4i+3: bit 4i+0 = m0[i]
/// (top row), 4i+1 = m1[i], 4i+2 = m2[i], 4i+3 = m3[i].
/// Conditions: (i) m1+m2+m3 = 0 per column; (ii) score = m1 + w m2 + w2 m3
/// in the hexacode. For score s = u + v w with t = 0 the unique per-column
/// solution is (m1,m2,m3) = (v, u, u+v).
pub fn golay_words() -> [u32; 4096] {
    // MOG rule (SPLAG Ch.11 / Curtis): the 4x6 array M (rows m0..m3,
    // columns 0..5; bit 4c+r = row r of column c) is a Golay word iff
    //   (i)   all six column parities p_j = m0+m1+m2+m3 (mod 2) are equal,
    //   (ii)  the score m1 + w*m2 + w2*m3 (elementwise, over GF(4)) lies
    //         in the hexacode,
    //   (iii) the top-row parity equals the common column parity.
    // Count: 24 free bits - 6 (score in H) - 5 (parities equal) - 1 (iii)
    // = 2^12 words. Enumerate (h in H, m0 in F2^6, t in F2^6); the map
    // (m1,m2,m3) -> (score, t) is a bijection F2^3 -> GF(4) x F2, so per
    // column (s = h_j, t_j) reconstructs the triple uniquely.
    let h = hexacode_words();
    let mut out = [0u32; 4096];
    let mut n = 0usize;
    for hw in h.iter() {
        for m0 in 0..64usize {
            't: for t in 0..64usize {
                // condition (i): p_j = m0_j ^ t_j equal for all j
                let p0 = ((m0 ^ t) & 1) as u32;
                for j in 1..6 {
                    if (((m0 ^ t) >> j) & 1) as u32 != p0 {
                        continue 't;
                    }
                }
                // condition (iii): parity of top row = p0
                if (m0.count_ones() & 1) as u32 != p0 {
                    continue 't;
                }
                let mut w = 0u32;
                for j in 0..6usize {
                    let s = hw[j];
                    let (u, v) = gf4_uv(s);
                    let tj = ((t >> j) & 1) as u8;
                    // solve m1 + w m2 + w2 m3 = s, m1+m2+m3 = tj:
                    // u = m1^m3, v = m2^m3, m3 = tj ^ u ^ v
                    let m3 = tj ^ u ^ v;
                    let m1 = u ^ m3;
                    let m2 = v ^ m3;
                    debug_assert_eq!(gf4_add(gf4_add(m1, gf4_mul(2, m2)), gf4_mul(3, m3)), s);
                    w |= (((m0 >> j) & 1) as u32) << (4 * j + 0);
                    w |= (m1 as u32) << (4 * j + 1);
                    w |= (m2 as u32) << (4 * j + 2);
                    w |= (m3 as u32) << (4 * j + 3);
                }
                out[n] = w;
                n += 1;
            }
        }
    }
    assert_eq!(n, 4096, "MOG rule generated {} words, expected 4096", n);
    out
}

/// L2 AUDIT FIX (2026-10-26, protocol gf-lg-v2): canonical coordinate
/// mapping, ONE function used by every quantizer-path consumer. The MOG
/// word is a 4x6 array: bit 4j+r = row r, column j. Dimension i (0..24)
/// maps to cell (row = i/6, col = i%6) => bit 4*(i%6) + i/6. The L1
/// mapping (bit 4i) addressed 24 "columns" but the array has only 6, so
/// bits 4i for i >= 6 were ALWAYS ZERO: the Golay coset silently collapsed
/// to its 6-bit top row and the shipped L1 quantizer was actually
/// Z^6 x (2Z)^18 in the rotated basis, NOT the Golay lattice (covering
/// radius^2 19.5 v-units, found by the L2 ascent at 13.39 from a local
/// start). The CODE was always correct (enumerator/QR/self-duality/
/// Leech-containment checks use full words); only the bit->coordinate
/// mapping in the quantizer path was wrong. Supersedes all L1 quantizer
/// numbers (pack re-run, fidelity verdict re-measured).
#[inline]
pub fn golay_code_bit(w: u32, i: usize) -> u32 {
    (w >> (4 * (i % 6) + i / 6)) & 1
}

/// compact form: bit i = code symbol of dim i (canonical mapping)
pub fn golay_compact(words: &[u32; 4096]) -> [u32; 4096] {
    let mut out = [0u32; 4096];
    for (i, &w) in words.iter().enumerate() {
        let mut c = 0u32;
        for j in 0..24 {
            c |= golay_code_bit(w, j) << j;
        }
        out[i] = c;
    }
    out
}

#[inline]
pub fn popcount(x: u32) -> u32 { x.count_ones() }

/// weight enumerator of a 4096-word code -> counts indexed by weight
pub fn weight_histogram(words: &[u32]) -> [u64; 25] {
    let mut cnt = [0u64; 25];
    for &w in words {
        cnt[popcount(w) as usize] += 1;
    }
    cnt
}

/// full self-duality check (all pairwise dots zero) -> true if self-dual
pub fn is_self_dual(words: &[u32]) -> bool {
    for &a in words {
        for &b in words {
            if (a & b).count_ones() & 1 == 1 {
                return false;
            }
        }
    }
    true
}

/// independent QR construction of the extended Golay (cross-check):
/// G23 cyclic code, generator g(x) = x^11+x^10+x^6+x^5+x^4+x^2+1
/// (Wikipedia "Binary Golay code"); extend with an overall parity bit
/// placed at bit 24. Returns the 4096 words (bit 24 = parity).
pub fn golay_words_qr() -> [u32; 4096] {
    // generator polynomial coefficients, indexed so g[j] = coeff of x^{11-j}
    let mut g = [0u8; 12];
    // x^11 + x^10 + x^6 + x^5 + x^4 + x^2 + 1
    let exps = [11, 10, 6, 5, 4, 2, 0];
    for &e in &exps {
        g[11 - e] = 1;
    }
    // encode systematic [I12 | P]: message m (12 bits) -> m(x)*g(x) mod (x^23-1)?
    // Simpler: build all 2^12 multiples of g in the ring F2[x]/(x^23 - 1)
    // and read off 23-bit codewords, then extend with parity.
    let mut words = [0u32; 4096];
    for msg in 0..4096u32 {
        // multiply m(x) (deg<12) by g(x), keep degree < 23
        let mut cw = [0u8; 23];
        for i in 0..12u32 {
            if (msg >> i) & 1 == 1 {
                for j in 0..12u32 {
                    if g[j as usize] == 1 {
                        let d = i + (11 - j);
                        cw[d as usize] ^= 1;
                    }
                }
            }
        }
        let mut w = 0u32;
        let mut par = 0u32;
        for i in 0..23 {
            w |= (cw[i] as u32) << i;
            par ^= cw[i] as u32;
        }
        w |= par << 23; // overall parity extension
        words[msg as usize] = w;
    }
    words
}

// ---------------- Leech lattice conditions ----------------
/// membership of a in Z^24 in the unnormalized Leech set L
/// (a_i in a reasonable range; i32 to be safe)
pub struct GolaySet { pub words: [u32; 4096], pub sorted: Vec<u32> }

impl GolaySet {
    pub fn new() -> Self {
        let words = golay_words();
        let mut sorted = words.to_vec();
        sorted.sort_unstable();
        GolaySet { words, sorted }
    }
    #[inline]
    pub fn contains(&self, w: u32) -> bool {
        self.sorted.binary_search(&w).is_ok()
    }
}

pub fn leech_ok(a: &[i32; 24], g: &GolaySet) -> bool {
    let mut sum: i64 = 0;
    for &x in a.iter() { sum += x as i64; }
    for &x in a.iter() {
        if (sum - 4 * x as i64) % 8 != 0 { return false; }
    }
    let mut ind = [0u32; 4];
    for (i, &x) in a.iter().enumerate() {
        let r = ((x % 4) + 4) % 4;
        ind[r as usize] |= 1u32 << i;
    }
    for r in 0..4 {
        if !g.contains(ind[r]) { return false; }
    }
    true
}

/// squared norm of a / sqrt(8)
#[inline]
pub fn leech_norm2_over8(a: &[i32; 24]) -> i64 {
    let mut s = 0i64;
    for &x in a { s += (x as i64) * (x as i64); }
    s
}

// ---------------- E8 / extended Hamming [8,4,4] ----------------
/// H8 generator [I4 | B], B row i = 1^4 + e_i. words as 8-bit u16.
pub fn h8_words() -> [u16; 16] {
    let mut out = [0u16; 16];
    for m in 0..16usize {
        let mut w = m as u16; // systematic info bits 0..3
        for i in 0..4usize {
            let b = 0xFu16 ^ (1u16 << i); // row of B: 1^4 + e_i (weight 3)
            if (m >> i) & 1 == 1 {
                w ^= b << 4;
            }
        }
        out[m] = w;
    }
    out
}

// ---------------- Leech generator matrix (Wikipedia, "Leech generator
// matrix", rows divided by sqrt(8); reproduced here unnormalized) ------
pub fn leech_generator_unnorm() -> [[i32; 24]; 24] {
    // Each row is an integer vector of L (all row norms divisible by 8;
    // det = +-2^36). Layout: rows as listed in the public generator table.
    let m: [[i32; 24]; 24] = [
        [8,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
        [4,4,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
        [4,0,4,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
        [4,0,0,4,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
        [4,0,0,0,4,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
        [4,0,0,0,0,4,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
        [4,0,0,0,0,0,4,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
        [2,2,2,2,2,2,2,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
        [4,0,0,0,0,0,0,0,4,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
        [4,0,0,0,0,0,0,0,0,4,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
        [4,0,0,0,0,0,0,0,0,0,4,0,0,0,0,0,0,0,0,0,0,0,0,0],
        [2,2,2,2,0,0,0,0,2,2,2,2,0,0,0,0,0,0,0,0,0,0,0,0],
        [4,0,0,0,0,0,0,0,0,0,0,4,0,0,0,0,0,0,0,0,0,0,0,0],
        [2,2,0,0,2,2,0,0,2,2,0,0,2,2,0,0,0,0,0,0,0,0,0,0],
        [2,0,2,0,2,0,2,0,2,0,2,0,2,0,2,0,0,0,0,0,0,0,0,0],
        [2,0,0,2,2,0,0,2,2,0,0,2,2,0,0,2,0,0,0,0,0,0,0,0],
        [4,0,0,0,0,0,0,0,0,0,0,0,4,0,0,0,0,0,0,0,0,0,0,0],
        [2,0,2,0,2,0,0,2,2,2,0,0,0,0,0,0,2,2,0,0,0,0,0,0],
        [2,0,0,2,2,2,0,0,2,0,2,0,0,0,0,0,2,0,2,0,0,0,0,0],
        [2,2,0,0,2,0,2,0,2,0,0,2,0,0,0,0,2,0,0,2,0,0,0,0],
        [0,2,2,2,2,0,0,0,2,0,0,0,2,0,0,0,2,0,0,0,2,0,0,0],
        [0,0,0,0,0,0,0,0,2,2,0,0,2,2,0,0,2,2,0,0,2,2,0,0],
        [0,0,0,0,0,0,0,0,2,0,2,0,2,0,2,0,2,0,2,0,2,0,2,0],
        [-3,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
    ];
    m
}

/// determinant (f64, LU with partial pivoting) of a square matrix
pub fn det_f64(m: &[[f64; 24]; 24]) -> f64 {
    let mut a = *m;
    let mut det = 1.0f64;
    let mut sign = 1.0f64;
    for col in 0..24 {
        // partial pivot
        let mut piv = col;
        let mut best = a[col][col].abs();
        for r in (col + 1)..24 {
            if a[r][col].abs() > best {
                best = a[r][col].abs();
                piv = r;
            }
        }
        if best < 1e-12 {
            return 0.0;
        }
        if piv != col {
            a.swap(col, piv);
            sign = -sign;
        }
        let d = a[col][col];
        det *= d;
        for r in (col + 1)..24 {
            let f = a[r][col] / d;
            if f != 0.0 {
                for c in (col + 1)..24 {
                    a[r][c] -= f * a[col][c];
                }
            }
        }
    }
    sign * det
}

// ---------------- kissing-number machinery ----------------
/// count Leech minimal vectors (norm^2/8 == 4, i.e. ||a||^2 == 32) by the
/// three analytic families. Returns (set, fa, fb, fc) with fa+fb+fc the
/// family-multiplicity total and set.len() the distinct-vector count.
pub fn leech_kissing(
    g: &GolaySet,
) -> (std::collections::HashSet<[i32; 24]>, u64, u64, u64) {
    let mut set: std::collections::HashSet<[i32; 24]> = std::collections::HashSet::new();

    // family A: (+-4, +-4, 0^22): all pass (checked)
    let mut fa = 0u64;
    for i in 0..24 {
        for j in (i + 1)..24 {
            for &si in &[4i32, -4] {
                for &sj in &[4i32, -4] {
                    let mut a = [0i32; 24];
                    a[i] = si;
                    a[j] = sj;
                    assert!(leech_ok(&a, g), "family A member failed leech_ok");
                    set.insert(a);
                    fa += 1;
                }
            }
        }
    }

    // family B: (s_i * 2) on an octad support, even number of minus signs
    let mut fb = 0u64;
    for &w in g.words.iter() {
        if popcount(w) == 8 {
            let sup: Vec<usize> = (0..24).filter(|&i| (w >> i) & 1 == 1).collect();
            for k in 0..256u32 {
                if k.count_ones() & 1 == 1 {
                    continue; // even number of minus signs
                }
                let mut a = [0i32; 24];
                for (p, &i) in sup.iter().enumerate() {
                    a[i] = if (k >> p) & 1 == 1 { -2 } else { 2 };
                }
                assert!(leech_ok(&a, g), "family B member failed leech_ok");
                set.insert(a);
                fb += 1;
            }
        }
    }

    // family C: indexed by (codeword c, position j, sign sigma):
    // a_i = -(-1)^{c_i} for i != j, a_j = 3*sigma  (the passing subset has
    // ||a||^2 == 32 automatically when valid)
    let mut fc = 0u64;
    for &cw in g.words.iter() {
        for j in 0..24usize {
            for &sig in &[1i32, -1] {
                let mut a = [0i32; 24];
                for i in 0..24usize {
                    let bit = if i == j { 0 } else { (cw >> i) & 1 };
                    a[i] = if bit == 1 { 1 } else { -1 };
                }
                a[j] = 3 * sig;
                if leech_ok(&a, g) {
                    set.insert(a);
                    fc += 1;
                }
            }
        }
    }
    (set, fa, fb, fc)
}
/// bounded exclusion: test integer vectors with ||a||^2 <= 32 that are NOT
/// members of the three kissing families (family_set) and assert none
/// satisfy leech_ok. Enumerates every shape (multiset of |a_i|) with FULL
/// assignment coverage when the assignment count is <= cap, else a seeded
/// uniform-random sample of the assignment space. Returns
/// (shapes_total, shapes_full, shapes_sampled, assignments_tested,
///  unexpected_passes).
pub fn leech_kissing_exclusion(
    g: &GolaySet,
    family_set: &std::collections::HashSet<[i32; 24]>,
    cap: u64,
    sample_per_shape: u64,
    seed: u64,
) -> (u64, u64, u64, u64, u64) {
    // all shapes: non-decreasing multisets of values from {1,2,3,4,5} with
    // sum of squares <= 32 and count <= 24 (stored descending)
    let mut shapes: Vec<Vec<u8>> = Vec::new();
    fn rec(shapes: &mut Vec<Vec<u8>>, cur: &mut Vec<u8>, remaining: u32) {
        let start = cur.last().copied().unwrap_or(1);
        for v in start..=5u8 {
            let sq = (v as u32) * (v as u32);
            if sq > remaining || cur.len() >= 24 {
                continue;
            }
            cur.push(v);
            rec(shapes, cur, remaining - sq);
            cur.pop();
        }
        if !cur.is_empty() {
            shapes.push(cur.clone());
        }
    }
    rec(&mut shapes, &mut Vec::new(), 32);

    let mut rng = seed;
    let mut next_rand = move || {
        rng = rng.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    };

    let mut shapes_full = 0u64;
    let mut shapes_sampled = 0u64;
    let mut tested = 0u64;
    let mut passes = 0u64;

    fn place3(
        g: &GolaySet,
        shape: &[u8],
        coords: &mut [usize; 24],
        used: &mut [bool; 24],
        last_idx_for_run: &mut [usize; 24],
        pos: usize,
        tested: &mut u64,
        passes: &mut u64,
        family_set: &std::collections::HashSet<[i32; 24]>,
    ) {
        if pos == shape.len() {
            for s in 0..(1u32 << shape.len()) {
                let mut b = [0i32; 24];
                for i in 0..shape.len() {
                    let v = shape[i] as i32;
                    b[coords[i]] = if (s >> i) & 1 == 1 { -v } else { v };
                }
                *tested += 1;
                if leech_norm2_over8(&b) == 32
                    && !family_set.contains(&b)
                    && leech_ok(&b, g)
                {
                    *passes += 1;
                }
            }
            return;
        }
        let lo = if pos > 0 && shape[pos] == shape[pos - 1] {
            last_idx_for_run[pos - 1] + 1
        } else {
            0
        };
        for idx in lo..24 {
            if used[idx] {
                continue;
            }
            used[idx] = true;
            last_idx_for_run[pos] = idx;
            coords[pos] = idx;
            place3(g, shape, coords, used, last_idx_for_run, pos + 1, tested, passes, family_set);
            used[idx] = false;
        }
    }

    for shape in &shapes {
        let k = shape.len();
        // assignment count: multinomial position choices * 2^k signs
        let mut mult: u64 = 1;
        {
            let mut rem = 24u64;
            let mut i = 0;
            while i < k {
                let mut j = i;
                while j < k && shape[j] == shape[i] { j += 1; }
                let cnt = (j - i) as u64;
                for t in 0..cnt {
                    mult = mult * (rem - t) / (t + 1);
                }
                rem -= cnt;
                i = j;
            }
        }
        let total_assignments = mult.saturating_mul(1u64 << k);

        if total_assignments <= cap {
            shapes_full += 1;
            let mut coords = [0usize; 24];
            let mut used = [false; 24];
            let mut last_idx_for_run = [0usize; 24];
            place3(
                g, shape, &mut coords, &mut used, &mut last_idx_for_run,
                0, &mut tested, &mut passes, family_set,
            );
        } else {
            shapes_sampled += 1;
            for _ in 0..sample_per_shape {
                let mut perm: Vec<usize> = (0..24).collect();
                for i in (1..24).rev() {
                    let j = (next_rand() as usize) % (i + 1);
                    perm.swap(i, j);
                }
                let mut b = [0i32; 24];
                for (i, &v) in shape.iter().enumerate() {
                    let sgn = if (next_rand() & 1) == 1 { -1 } else { 1 };
                    b[perm[i]] = sgn * (v as i32);
                }
                tested += 1;
                if leech_norm2_over8(&b) == 32
                    && !family_set.contains(&b)
                    && leech_ok(&b, g)
                {
                    passes += 1;
                }
            }
        }
    }
    (shapes.len() as u64, shapes_full, shapes_sampled, tested, passes)
}

// ---------------- quantizer ----------------
/// nearest point in s * Lambda_A (Golay block): exact via separability.
/// y: 24 normalized coords; scale s (>0). Returns (coset index, z, err^2).
pub fn encode_golay_block(
    y: &[f32; 24],
    scale: f32,
    words: &[u32; 4096],
    compact: &[u32; 4096],
) -> (u16, [i8; 24], f32) {
    const SQRT8: f32 = 2.8284271247461903;
    // v_i = sqrt(8) * y_i / s  ->  lattice point p_i = s (c_i + 2 z_i)/sqrt(8)
    let mut v = [0f32; 24];
    for i in 0..24 {
        v[i] = SQRT8 * y[i] / scale;
    }
    // per-dim cost of parity bit c in {0,1}: e(c) = (v - c - 2 rint((v-c)/2))^2
    let mut f0 = [0f32; 24];
    let mut d = [0f32; 24];
    for i in 0..24 {
        let e0 = {
            let z = ((v[i] - 0.0) / 2.0).round_ties_even();
            let r = v[i] - 2.0 * z;
            r * r
        };
        let e1 = {
            let z = ((v[i] - 1.0) / 2.0).round_ties_even();
            let r = (v[i] - 1.0) - 2.0 * z;
            r * r
        };
        f0[i] = e0;
        d[i] = e1 - e0;
    }
    // subset-sum LUTs over the two 12-dim halves of the compact code bits
    let mut lut_lo = [0f32; 4096];
    let mut lut_hi = [0f32; 4096];
    lut_lo[0] = 0.0;
    for x in 1..4096usize {
        let lsb = x & x.wrapping_neg(); // lowest set bit
        let i = lsb.trailing_zeros() as usize; // dim index (0..12)
        lut_lo[x] = lut_lo[x ^ lsb] + d[i];
    }
    lut_hi[0] = 0.0;
    for x in 1..4096usize {
        let lsb = x & x.wrapping_neg();
        let i = 12 + lsb.trailing_zeros() as usize; // dims 12..24
        lut_hi[x] = lut_hi[x ^ lsb] + d[i];
    }
    let base: f32 = f0.iter().sum();
    let mut best = f32::INFINITY;
    let mut best_idx = 0u16;
    for (idx, &cw) in compact.iter().enumerate() {
        let cost = base + lut_lo[(cw & 0xFFF) as usize] + lut_hi[(cw >> 12) as usize];
        if cost < best {
            best = cost;
            best_idx = idx as u16;
        }
    }
    // extract z for the winning coset
    let cw = words[best_idx as usize];
    let mut z = [0i8; 24];
    for i in 0..24 {
        let c = golay_code_bit(cw, i) as f32;
        let zi = ((v[i] - c) / 2.0).round_ties_even();
        z[i] = zi.clamp(-128.0, 127.0) as i8;
    }
    // true squared error in y units
    let inv = scale / SQRT8;
    (best_idx, z, best * inv * inv)
}

/// nearest point in s * E8 (8-dim block, extended Hamming Construction A).
/// p_i = s (c_i + 2 z_i) / 2.
pub fn encode_e8_block(
    y: &[f32; 8],
    scale: f32,
    h8: &[u16; 16],
) -> (u8, [i8; 8], f32) {
    let mut v = [0f32; 8];
    for i in 0..8 {
        v[i] = 2.0 * y[i] / scale;
    }
    let mut best = f32::INFINITY;
    let mut best_idx = 0u8;
    let mut best_z = [0i8; 8];
    for (idx, &cw) in h8.iter().enumerate() {
        let mut cost = 0f32;
        let mut z = [0i8; 8];
        for i in 0..8 {
            let c = ((cw >> i) & 1) as f32;
            let zi = ((v[i] - c) / 2.0).round_ties_even();
            let r = (v[i] - c) - 2.0 * zi;
            cost += r * r;
            z[i] = zi as i8;
        }
        if cost < best {
            best = cost;
            best_idx = idx as u8;
            best_z = z;
        }
    }
    let inv = scale / 2.0;
    (best_idx, best_z, best * inv * inv)
}

/// reconstruct a Golay block point: p_i = s (c_i + 2 z_i)/sqrt(8), c_i =
/// the code symbol of dim i (canonical mapping golay_code_bit).
pub fn decode_golay_block(c_idx: u16, z: &[i8; 24], scale: f32, words: &[u32; 4096], out: &mut [f32; 24]) {
    const SQRT8: f32 = 2.8284271247461903;
    let cw = words[c_idx as usize];
    let k = scale / SQRT8;
    for i in 0..24 {
        let c = golay_code_bit(cw, i) as f32;
        out[i] = k * (c + 2.0 * (z[i] as f32));
    }
}

pub fn decode_e8_block(c_idx: u8, z: &[i8; 8], scale: f32, h8: &[u16; 16], out: &mut [f32; 8]) {
    let cw = h8[c_idx as usize];
    let k = scale / 2.0;
    for i in 0..8 {
        let c = ((cw >> i) & 1) as f32;
        out[i] = k * (c + 2.0 * (z[i] as f32));
    }
}
