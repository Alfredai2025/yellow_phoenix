// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer
//
// gf_b_kernel.rs — TRACK B B-phase-2 K1: the multi-rotation (M=4) 1-bit
// int-gather batch dot over the interleaved 64B code rows (protocol
// gf-b-v1; design ~/yp_ann/DESIGN_GF_B_KERNEL_20261025.md — the M f32
// epilogue resolution there BINDS). BODY TEMPLATE: src/sc2_kernel.rs
// (the SC2-c 8x16-transpose + split-shuffle-table int kernel, banked
// 17.0 ns/eval 2-bit) — the same transpose/lookup/accumulate machinery,
// run per rotation over each row's 16B plane. Cross-arch law applies:
// BOTH the NEON and the AVX2 arm must compile+run on the droplet.
//
// THE ESTIMATOR (per design doc + gf_b_fidelity.py, the B1 banked form):
//   per rotation m: qp = P_m qhat (f32, query prep); ONE global P per query;
//   qp_q[j] = round(qp[j] * 2^P) (i32); the row's sign bits b_j in {0,1}:
//     dot_int_m = sum_j (2 b_j - 1) qp_q[j] = 2*sum_{b=1} qp_q - sum_j qp_q
//   The kernel emits the DOUBLED gather sum di_m = 2*sum_{b=1} qp_q (i32)
//   via per-4-dim nibble tables (thi/tlo, i16, DOUBLED at build) — the
//   `- sum_j qp_q` part is a per-query-rotation constant (sq_m), applied
//   in the f32 epilogue by the caller. The tables are the SC2-c class:
//   per group g (4 dims), a 16-entry table per nibble half.
//
// FIDELITY CONTRACT (SC2-c verbatim): dot_b_rows_scalar below is the
// reference; every arch arm must return IDENTICAL i32 dots per
// (rotation, row). The bench bin enforces == on >=20M real (query,node)
// rotation-dots; a single mismatch is a kernel bug (HALT, pre-reg locked).

/// Per-rotation split shuffle-table layout (ALL SIMD arms): the two i16
/// tables (thi = hi-nibble dims, tlo = lo-nibble dims), each decomposed
/// into 16 lo bytes + 16 hi bytes per group. NEON: vzip1q(lo@idx, hi@idx)
/// rebuilds the i16; AVX2: or(shuf(lo), slli(shuf(hi),8)). Layout per
/// rotation: [thi: gg*16 | tlo: gg*16] for each of lo/hi.
#[derive(Debug)]
pub struct BSplitPrep {
    pub lo: Vec<u8>, // [2 * gg * 16]
    pub hi: Vec<u8>, // [2 * gg * 16]
}

/// Build the split prep for ONE rotation from the doubled i16 tables.
pub fn build_b_prep(t_hi: &[i16], t_lo: &[i16], gg: usize) -> BSplitPrep {
    assert!(t_hi.len() >= gg * 16 && t_lo.len() >= gg * 16);
    let mut p = BSplitPrep { lo: vec![0u8; gg * 32], hi: vec![0u8; gg * 32] };
    for g in 0..gg {
        for k in 0..16 {
            let a = t_hi[g * 16 + k];
            let b = t_lo[g * 16 + k];
            p.lo[g * 16 + k] = a as u8;
            p.hi[g * 16 + k] = (a >> 8) as u8;
            p.lo[gg * 16 + g * 16 + k] = b as u8;
            p.hi[gg * 16 + g * 16 + k] = (b >> 8) as u8;
        }
    }
    p
}

/// Scalar reference — one rotation, doubled-table int gather:
/// di = sum_g thi[g][b>>4] + tlo[g][b&15]  (= 2*sum_{set} qp_q, i32 exact).
/// `coff` is the rotation's plane offset within the row (m * gg for the
/// interleaved 64B rows, gg=16). The `- sq_m` folding happens in the
/// caller's epilogue (design doc: M f32 FMAs, per-row c_m).
#[inline]
pub fn dot_b_rows_scalar(codes: &[u8], ids: &[u32], stride: usize, coff: usize,
                         gg: usize, t_hi: &[i16], t_lo: &[i16], out: &mut [i32]) {
    debug_assert!(t_hi.len() >= gg * 16 && t_lo.len() >= gg * 16);
    for (j, &id) in ids.iter().enumerate() {
        let off = id as usize * stride + coff;
        let mut di = 0i32;
        for g in 0..gg {
            let b = codes[off + g] as usize;
            di += t_hi[g * 16 + (b >> 4)] as i32 + t_lo[g * 16 + (b & 15)] as i32;
        }
        out[j] = di;
    }
}

// ==================== aarch64 NEON arm ====================

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_b_batch_neon(preps: &[BSplitPrep; 4], codes: &[u8], ids: &[u32],
                           stride: usize, gg: usize, out: &mut [i32]) {
    use std::arch::aarch64::*;
    assert!(gg == 16, "gf_b kernel: gg must be 16 (one 16B plane per rotation, gg={gg})");
    let m0f = vdupq_n_u8(0x0F);
    let cp = codes.as_ptr();
    let mut base = 0usize;
    while base < ids.len() {
        let cnt = (ids.len() - base).min(8);
        for m in 0..4usize {
            let lane = |j: usize| -> *const u8 {
                cp.add(*ids.get_unchecked(base + j) as usize * stride + m * gg)
            };
            let z = vdupq_n_u8(0);
            let r0 = vld1q_u8(lane(0));
            let r1 = if cnt > 1 { vld1q_u8(lane(1)) } else { z };
            let r2 = if cnt > 2 { vld1q_u8(lane(2)) } else { z };
            let r3 = if cnt > 3 { vld1q_u8(lane(3)) } else { z };
            let r4 = if cnt > 4 { vld1q_u8(lane(4)) } else { z };
            let r5 = if cnt > 5 { vld1q_u8(lane(5)) } else { z };
            let r6 = if cnt > 6 { vld1q_u8(lane(6)) } else { z };
            let r7 = if cnt > 7 { vld1q_u8(lane(7)) } else { z };
            // 8x16 byte transpose: cols[k] = [column 2k (8B) | column 2k+1 (8B)]
            let a0 = vtrn1q_u8(r0, r1); let a1 = vtrn2q_u8(r0, r1);
            let a2 = vtrn1q_u8(r2, r3); let a3 = vtrn2q_u8(r2, r3);
            let a4 = vtrn1q_u8(r4, r5); let a5 = vtrn2q_u8(r4, r5);
            let a6 = vtrn1q_u8(r6, r7); let a7 = vtrn2q_u8(r6, r7);
            let w = |x: uint8x16_t| vreinterpretq_u16_u8(x);
            let d = |x: uint16x8_t| vreinterpretq_u32_u16(x);
            let b0 = vtrn1q_u16(w(a0), w(a2)); let b1 = vtrn2q_u16(w(a0), w(a2));
            let b2 = vtrn1q_u16(w(a1), w(a3)); let b3 = vtrn2q_u16(w(a1), w(a3));
            let b4 = vtrn1q_u16(w(a4), w(a6)); let b5 = vtrn2q_u16(w(a4), w(a6));
            let b6 = vtrn1q_u16(w(a5), w(a7)); let b7 = vtrn2q_u16(w(a5), w(a7));
            let cols = [
                vreinterpretq_u8_u32(vtrn1q_u32(d(b0), d(b4))),
                vreinterpretq_u8_u32(vtrn2q_u32(d(b0), d(b4))),
                vreinterpretq_u8_u32(vtrn1q_u32(d(b1), d(b5))),
                vreinterpretq_u8_u32(vtrn2q_u32(d(b1), d(b5))),
                vreinterpretq_u8_u32(vtrn1q_u32(d(b2), d(b6))),
                vreinterpretq_u8_u32(vtrn2q_u32(d(b2), d(b6))),
                vreinterpretq_u8_u32(vtrn1q_u32(d(b3), d(b7))),
                vreinterpretq_u8_u32(vtrn2q_u32(d(b3), d(b7))),
            ];
            // NEON TRN interleaves EVEN elements per stage (the banked SC2-c
            // finding): cols[k] holds columns [bitrev3(k) | bitrev3(k)+8] —
            // the group index bit-reverses, the data must not.
            const BITREV3: [usize; 8] = [0, 4, 2, 6, 1, 5, 3, 7];
            let mut acc0 = vdupq_n_s32(0);
            let mut acc1 = vdupq_n_s32(0);
            let tbase = gg * 16; // tlo half offset within the split tables
            for k in 0..8 {
                for hi_half in 0..2 {
                    let g = BITREV3[k] + hi_half * 8;
                    let src = if hi_half == 0 {
                        vget_low_u8(cols[k])
                    } else {
                        vget_high_u8(cols[k])
                    };
                    let idx = vcombine_u8(src, src);
                    let nhi = vshrq_n_u8(idx, 4);
                    let nlo = vandq_u8(idx, m0f);
                    let lhi = vld1q_u8(preps[m].lo.as_ptr().add(g * 16));
                    let hhi = vld1q_u8(preps[m].hi.as_ptr().add(g * 16));
                    let llo = vld1q_u8(preps[m].lo.as_ptr().add(tbase + g * 16));
                    let hlo = vld1q_u8(preps[m].hi.as_ptr().add(tbase + g * 16));
                    let vhi = vreinterpretq_s16_u8(vzip1q_u8(
                        vqtbl1q_u8(lhi, nhi), vqtbl1q_u8(hhi, nhi)));
                    let vlo = vreinterpretq_s16_u8(vzip1q_u8(
                        vqtbl1q_u8(llo, nlo), vqtbl1q_u8(hlo, nlo)));
                    let lo = vaddl_s16(vget_low_s16(vhi), vget_low_s16(vlo));
                    let hi = vaddl_s16(vget_high_s16(vhi), vget_high_s16(vlo));
                    acc0 = vaddq_s32(acc0, lo);
                    acc1 = vaddq_s32(acc1, hi);
                }
            }
            let mut tmp = [0i32; 8];
            vst1q_s32(tmp.as_mut_ptr(), acc0);
            vst1q_s32(tmp.as_mut_ptr().add(4), acc1);
            for j in 0..cnt {
                out[(base + j) * 4 + m] = tmp[j];
            }
        }
        base += 8;
    }
}

// ==================== x86_64 AVX2 arm ====================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_b_batch_avx2(preps: &[BSplitPrep; 4], codes: &[u8], ids: &[u32],
                           stride: usize, gg: usize, out: &mut [i32]) {
    use std::arch::x86_64::*;
    assert!(gg == 16, "gf_b kernel: gg must be 16 (one 16B plane per rotation, gg={gg})");
    let m0f = _mm_set1_epi8(0x0F);
    let cp = codes.as_ptr();
    let mut base = 0usize;
    while base < ids.len() {
        let cnt = (ids.len() - base).min(8);
        for m in 0..4usize {
            let lane = |j: usize| -> *const u8 {
                cp.add(*ids.get_unchecked(base + j) as usize * stride + m * gg)
            };
            let ld = |j: usize| -> __m128i {
                if j < cnt {
                    _mm_loadu_si128(lane(j) as *const __m128i)
                } else {
                    _mm_setzero_si128()
                }
            };
            let r0 = ld(0); let r1 = ld(1); let r2 = ld(2); let r3 = ld(3);
            let r4 = ld(4); let r5 = ld(5); let r6 = ld(6); let r7 = ld(7);
            let a0 = _mm_unpacklo_epi8(r0, r1); let a1 = _mm_unpackhi_epi8(r0, r1);
            let a2 = _mm_unpacklo_epi8(r2, r3); let a3 = _mm_unpackhi_epi8(r2, r3);
            let a4 = _mm_unpacklo_epi8(r4, r5); let a5 = _mm_unpackhi_epi8(r4, r5);
            let a6 = _mm_unpacklo_epi8(r6, r7); let a7 = _mm_unpackhi_epi8(r6, r7);
            let b0 = _mm_unpacklo_epi16(a0, a2); let b1 = _mm_unpackhi_epi16(a0, a2);
            let b2 = _mm_unpacklo_epi16(a1, a3); let b3 = _mm_unpackhi_epi16(a1, a3);
            let b4 = _mm_unpacklo_epi16(a4, a6); let b5 = _mm_unpackhi_epi16(a4, a6);
            let b6 = _mm_unpacklo_epi16(a5, a7); let b7 = _mm_unpackhi_epi16(a5, a7);
            let cols = [
                _mm_unpacklo_epi32(b0, b4), _mm_unpackhi_epi32(b0, b4),
                _mm_unpacklo_epi32(b1, b5), _mm_unpackhi_epi32(b1, b5),
                _mm_unpacklo_epi32(b2, b6), _mm_unpackhi_epi32(b2, b6),
                _mm_unpacklo_epi32(b3, b7), _mm_unpackhi_epi32(b3, b7),
            ];
            let tbase = gg * 16;
            let mut acc = _mm256_setzero_si256();
            for k in 0..8 {
                for hi_half in 0..2 {
                    let g = k * 2 + hi_half;
                    let src = if hi_half == 0 {
                        _mm_unpacklo_epi64(cols[k], cols[k])
                    } else {
                        _mm_unpackhi_epi64(cols[k], cols[k])
                    };
                    let nhi = _mm_and_si128(_mm_srli_epi16(src, 4), m0f);
                    let nlo = _mm_and_si128(src, m0f);
                    // vpshufb emits ONE byte per index byte: the i16 rebuild
                    // interleaves the lo/hi RESULT bytes (the banked SC2-c
                    // x86 fix — not or-shift from even index bytes).
                    let lut = |idx: __m128i, lo: *const u8, hi: *const u8| -> __m128i {
                        let rl = _mm_shuffle_epi8(_mm_loadu_si128(lo as *const __m128i), idx);
                        let rh = _mm_shuffle_epi8(_mm_loadu_si128(hi as *const __m128i), idx);
                        _mm_unpacklo_epi8(rl, rh)
                    };
                    let vhi = lut(nhi, preps[m].lo.as_ptr().add(g * 16),
                                  preps[m].hi.as_ptr().add(g * 16));
                    let vlo = lut(nlo, preps[m].lo.as_ptr().add(tbase + g * 16),
                                  preps[m].hi.as_ptr().add(tbase + g * 16));
                    acc = _mm256_add_epi32(acc,
                        _mm256_add_epi32(_mm256_cvtepi16_epi32(vhi),
                                         _mm256_cvtepi16_epi32(vlo)));
                }
            }
            let mut tmp = [0i32; 8];
            _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc);
            for j in 0..cnt {
                out[(base + j) * 4 + m] = tmp[j];
            }
        }
        base += 8;
    }
}

// ==================== dispatchers ====================

/// Arch dispatch (aarch64): the NEON arm. `out` is [lane][rotation] i32.
#[cfg(target_arch = "aarch64")]
pub unsafe fn dot_b_batch(preps: &[BSplitPrep; 4], codes: &[u8], ids: &[u32],
                          stride: usize, gg: usize, out: &mut [i32]) {
    debug_assert!(ids.len() <= 32 && out.len() >= ids.len() * 4);
    dot_b_batch_neon(preps, codes, ids, stride, gg, out);
}

/// x86_64 dispatch: AVX2 when detected, scalar fallback otherwise
/// (canonical i16 tables kept for the fallback + fidelity reference).
#[cfg(target_arch = "x86_64")]
pub unsafe fn dot_b_batch_x86(preps: &[BSplitPrep; 4], t_all: &[[i16; 512]; 4],
                              codes: &[u8], ids: &[u32], stride: usize, gg: usize,
                              out: &mut [i32]) {
    debug_assert!(ids.len() <= 32 && out.len() >= ids.len() * 4);
    if std::arch::is_x86_feature_detected!("avx2") {
        static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("[gf_b] x86_64 batch kernel: AVX2 DETECTED -> AVX2 arm ACTIVE \
                       (cross-arch law: RUNS on x86 silicon)");
        }
        dot_b_batch_avx2(preps, codes, ids, stride, gg, out);
    } else {
        static ONCE2: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !ONCE2.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("[gf_b] x86_64 batch kernel: AVX2 NOT DETECTED -> SCALAR FALLBACK \
                       (cross-arch law: x86 SIMD arm did NOT run)");
        }
        let mut one = [0i32; 32];
        for m in 0..4 {
            let (thi, tlo) = (&t_all[m][..256], &t_all[m][256..]);
            dot_b_rows_scalar(codes, ids, stride, m * gg, gg, thi, tlo, &mut one);
            for (j, &id) in ids.iter().enumerate() {
                out[j * 4 + m] = one[j];
            }
        }
    }
}

/// Scalar fallback for non-SIMD arches (portability builds).
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub unsafe fn dot_b_batch(_preps: &[BSplitPrep; 4], t_all: &[[i16; 512]; 4],
                          codes: &[u8], ids: &[u32], stride: usize, gg: usize,
                          out: &mut [i32]) {
    let mut one = [0i32; 32];
    for m in 0..4 {
        let (thi, tlo) = (&t_all[m][..256], &t_all[m][256..]);
        dot_b_rows_scalar(codes, ids, stride, m * gg, gg, thi, tlo, &mut one);
        for (j, &id) in ids.iter().enumerate() {
            out[j * 4 + m] = one[j];
        }
    }
}

// ==================== the estimator the kernel implements ====================
// (the design doc + gf_b_fidelity.py B1 form, int-fixed-point. Shared by the
// B2 bench and the B3 walk — ONE body. D=128, M=4, PLANE=16.)

pub const B_D: usize = 128;
pub const B_M: usize = 4;
pub const B_PLANE: usize = B_D / 8; // 16B per rotation plane
pub const B_ROW: usize = B_M * B_PLANE; // 64B interleaved row

/// Per-query prep: qhat = q/nr_q; per rotation qp = P_m qhat (B1 verbatim);
/// ONE global P per query (A1.1); qp_q = round(qp*2^P); the doubled nibble
/// tables thi/tlo (i16) + their split-byte SIMD form; sq_m = sum_j qp_q[j]
/// (the kernel's `- sq_m` epilogue constant, applied by the caller).
pub struct BQPrep {
    pub qpq: [Vec<i32>; B_M],
    pub sq: [i32; B_M],
    pub thi: [[i16; 256]; B_M],
    pub tlo: [[i16; 256]; B_M],
    pub preps: [BSplitPrep; B_M],
    pub p_sel: i32,
}

fn blank_bqprep() -> BQPrep {
    BQPrep {
        qpq: Default::default(), sq: [0; B_M], thi: [[0; 256]; B_M], tlo: [[0; 256]; B_M],
        preps: [
            BSplitPrep { lo: Vec::new(), hi: Vec::new() },
            BSplitPrep { lo: Vec::new(), hi: Vec::new() },
            BSplitPrep { lo: Vec::new(), hi: Vec::new() },
            BSplitPrep { lo: Vec::new(), hi: Vec::new() },
        ],
        p_sel: 0,
    }
}

/// Build ONE query's prep (the serial entry point; a 1-query wrapper over
/// b_prep_batch — ONE numeric implementation, so every consumer sees the
/// same bits regardless of entry point).
pub fn b_prep(q: &[f32], p_mat: &[f32]) -> (BQPrep, f32) {
    let mut sink = Vec::with_capacity(1);
    let nr_qs = b_prep_batch(&[q], p_mat, &mut sink);
    (sink.pop().unwrap(), nr_qs[0])
}

/// MESH-2 SHARED PREP (frontier-batch cell, pre-reg
/// ~/yp_ann/PREREG_FRONTIER_BATCH_20261107.md): build a WHOLE BATCH's
/// per-query preps in ONE pass. The P-matvec walks each P_m row ONCE,
/// dotted against every query's qhat while the row is hot (per-query it
/// re-streamed the 256KB P per query — the fixed-overhead audit's ~10us
/// prep term), the scratch is two flat per-BATCH allocations, and the
/// `sink` BQPrep buffers (pooled by the caller across chunks) are refilled
/// in place — no per-query allocs. The per-query arithmetic (qhat, k-order
/// matvec accumulation, the p_sel rule, the doubled tables, the split
/// layout) is IDENTICAL to the historical b_prep — b_prep IS this function
/// at k=1.
pub fn b_prep_batch(qs: &[&[f32]], p_mat: &[f32], sink: &mut Vec<BQPrep>) -> Vec<f32> {
    let d = B_D;
    let k = qs.len();
    assert!(p_mat.len() == B_M * d * d, "P must be [M,D,D]");
    // per-query qhat, flat
    let mut qhat = vec![0f32; k * d];
    let mut nr_qs = Vec::with_capacity(k);
    for (qi, q) in qs.iter().enumerate() {
        assert!(q.len() == d, "query dim != B_D");
        let nr_q = q.iter().map(|&v| v as f64 * v as f64).sum::<f64>().sqrt();
        nr_qs.push(nr_q as f32);
        let qh = &mut qhat[qi * d..(qi + 1) * d];
        for j in 0..d { qh[j] = (q[j] as f64 / nr_q) as f32; }
    }
    // ONE pass over P: row (m,j) dotted against ALL K queries while hot
    let mut qp = vec![0f32; k * B_M * d]; // [qi][m][j]
    for m in 0..B_M {
        let pm = &p_mat[m * d * d..(m + 1) * d * d];
        for j in 0..d {
            let row = &pm[j * d..j * d + d];
            for qi in 0..k {
                let mut s = 0f32;
                for kk in 0..d { s += row[kk] * qhat[qi * d + kk]; }
                qp[(qi * B_M + m) * d + j] = s;
            }
        }
    }
    // per query: p_sel rule + doubled nibble tables + split preps, refilling
    // the pooled sink buffers in place
    if sink.len() != k {
        *sink = (0..k).map(|_| blank_bqprep()).collect();
    }
    let gg = B_PLANE;
    for qi in 0..k {
        let qpi = &qp[qi * B_M * d..(qi + 1) * B_M * d];
        // ONE global P per query: largest p with the DOUBLED nibble tables
        // in i16 (8 * max|qp_q| <= 32767; 1-bit codes have no level side —
        // the SC1 balance half collapses, the fit half governs, design doc).
        let max_qp = qpi.iter().map(|&v| v.abs()).fold(0f32, f32::max) as f64;
        let mut psel: i32 = 1;
        for p in 1..=15i32 {
            let qpq_max = max_qp * (1u64 << p) as f64 + 0.5;
            if 8.0 * qpq_max <= i16::MAX as f64 { psel = p; } else { break; }
        }
        let sc = (1i64 << psel) as f64;
        let bp = &mut sink[qi];
        bp.p_sel = psel;
        for m in 0..B_M {
            let mut sq = 0i64;
            bp.qpq[m].clear();
            for j in 0..d {
                let v = (qpi[m * d + j] as f64 * sc).round() as i32;
                bp.qpq[m].push(v);
                sq += v as i64;
            }
            assert!(sq >= i32::MIN as i64 && sq <= i32::MAX as i64, "sq overflow");
            bp.sq[m] = sq as i32;
            // doubled nibble tables, MSB-first bit order (packbits big, the
            // B1 manifest convention): nibble v = dims 8g+0..3, bit3 = dim+0.
            for g in 0..gg {
                for v in 0..16usize {
                    let mut shi = 0i32;
                    let mut slo = 0i32;
                    for kk in 0..4 {
                        shi += (((v >> (3 - kk)) & 1) as i32) * bp.qpq[m][8 * g + kk];
                        slo += (((v >> (3 - kk)) & 1) as i32) * bp.qpq[m][8 * g + 4 + kk];
                    }
                    bp.thi[m][g * 16 + v] = (2 * shi) as i16;
                    bp.tlo[m][g * 16 + v] = (2 * slo) as i16;
                }
            }
            // split prep refilled in place (the build_b_prep layout, verbatim)
            bp.preps[m].lo.clear();
            bp.preps[m].hi.clear();
            bp.preps[m].lo.resize(gg * 32, 0);
            bp.preps[m].hi.resize(gg * 32, 0);
            for g in 0..gg {
                for kk in 0..16 {
                    let a = bp.thi[m][g * 16 + kk];
                    let b = bp.tlo[m][g * 16 + kk];
                    bp.preps[m].lo[g * 16 + kk] = a as u8;
                    bp.preps[m].hi[g * 16 + kk] = (a >> 8) as u8;
                    bp.preps[m].lo[gg * 16 + g * 16 + kk] = b as u8;
                    bp.preps[m].hi[gg * 16 + g * 16 + kk] = (b >> 8) as u8;
                }
            }
        }
    }
    nr_qs
}

// ==================== regression test ====================

#[cfg(test)]
mod tests {
    use super::*;

    /// LCG-driven synthetic corpus: kernel == scalar EXACTLY for every
    /// batch shape the walk and the bench use (the SC2-c contract, M=4).
    #[test]
    fn kernel_equals_scalar_all_shapes() {
        let n = 4096usize;
        let gg = 16usize; // one 16B plane per rotation, 64B rows
        let stride = 64usize;
        let mut x = 0x243F6A8885A308D3u64;
        let mut lcg = move || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
        let codes: Vec<u8> = (0..n * stride).map(|_| lcg() as u8).collect();
        // doubled i16 tables within the i16 bound, mixed signs
        let mut parr: Vec<BSplitPrep> = Vec::new();
        let mut tarr: Vec<[i16; 512]> = Vec::new();
        for _ in 0..4 {
            let th: Vec<i16> = (0..gg * 16)
                .map(|_| ((lcg() % 20001) as i16 - 10000) * 2).collect();
            let tl: Vec<i16> = (0..gg * 16)
                .map(|_| ((lcg() % 20001) as i16 - 10000) * 2).collect();
            parr.push(build_b_prep(&th, &tl, gg));
            let mut both = [0i16; 512];
            both[..256].copy_from_slice(&th);
            both[256..].copy_from_slice(&tl);
            tarr.push(both);
        }
        let parr: [BSplitPrep; 4] = parr.try_into().unwrap();
        let tarr: [[i16; 512]; 4] = tarr.try_into().unwrap();
        for &cnt in &[1usize, 3, 7, 8, 13, 32] {
            let ids: Vec<u32> = (0..cnt)
                .map(|_| (lcg() % (n - 1) as u64) as u32).collect();
            let mut a = vec![0i32; 32 * 4];
            let mut b = vec![0i32; 32 * 4];
            let mut one = [0i32; 32];
            for m in 0..4 {
                dot_b_rows_scalar(&codes, &ids, stride, m * gg, gg,
                                  &tarr[m][..256], &tarr[m][256..], &mut one);
                for (j, _) in ids.iter().enumerate() {
                    a[j * 4 + m] = one[j];
                }
            }
            unsafe {
                #[cfg(target_arch = "aarch64")]
                dot_b_batch(&parr, &codes, &ids, stride, gg, &mut b);
                #[cfg(target_arch = "x86_64")]
                dot_b_batch_x86(&parr, &tarr, &codes, &ids, stride, gg, &mut b);
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                dot_b_batch(&parr, &tarr, &codes, &ids, stride, gg, &mut b);
            }
            for j in 0..cnt {
                for m in 0..4 {
                    assert_eq!(a[j * 4 + m], b[j * 4 + m],
                        "cnt={cnt} j={j} m={m}: scalar={} kernel={}",
                        a[j * 4 + m], b[j * 4 + m]);
                }
            }
        }
    }
}
