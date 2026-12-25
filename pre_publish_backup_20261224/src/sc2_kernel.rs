// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer
//
// sc2_kernel.rs — SUNBIRD-CORE SC2-c: the int SIMD batch dot over the SC2
// fused-row / sidecar code bytes (protocol gf-sc2c-v1, ledger 2026-10-25
// ~01:5x PRE-REG). Council R5: i32 accumulators EVERYWHERE (the u16 precedent
// is dead: 32 groups x |t| <= 17408 => 64-term sums > 65535; even ONE byte's
// pair t01+t23 can reach 34816 > 32767, so no i16 pairwise add exists at any
// level). This module is a CHILD of rabitq (same #[path] discipline as
// sc_core.rs) so the walk and the bench share one body.
//
// STRUCTURE (pre-registered design): the batch entry consumes a whole
// 32-lane staged block (tiles of 8 lanes); an in-register 8x16 byte transpose
// turns each lane's 32 code bytes into per-group 8-lane index vectors so the
// per-group 16-entry i16 query tables vectorize (the scalar path pays 64
// dependent table loads per lane; here 2 table loads serve 8 lanes/group).
//   * aarch64: vqtbl1q (16B = 16 x i16 table... stored as 32B, only the low
//     16B table register is needed since nibble indices are 0-15) x 2 (t01
//     hi-nibble, t23 lo-nibble), vaddl_s16 + vaddq_s32 into 2 x i32x4
//     accumulators (NO vpadalq anywhere in the transposed layout: it merges
//     adjacent lanes — the R5 class error).
//   * x86_64:  split table layout (lo bytes + hi bytes as separate 16B
//     vpshufb tables, the i16 rebuilt via or(shuf(lo), slli(shuf(hi),8))),
//     runtime AVX2 gate, vpmovsxwd + vadd_epi32 accumulate (R5: no madd).
//   * VNNI GARNISH (compile-gated x86_64): pair tables ([t01[g] | t01[g+1]]
//     = 64B, one vpermb, avx512vbmi) with interleaved per-lane indices so
//     _mm256_dpwssd_epi32 (avx512vnni+vl) folds the SAME lane's two group
//     entries — the only arithmetically valid pair sum. Runtime-detected;
//     absent on the target -> NOT ENGAGED banner, still compile-checked.
//
// FIDELITY CONTRACT: dot_int_rows_scalar below is the reference (verbatim
// sc_core::dot_int_row algebra); every arch arm must return IDENTICAL i32
// dots. The bench bin enforces == on >=20M real (query,node) dots; a single
// mismatch is a kernel bug (HALT, per the locked pre-reg).

/// Scalar reference — verbatim the SC2-a per-lane int dot (i32 accumulator,
/// R5). Also the fallback arm on any arch without a SIMD path.
#[inline]
pub fn dot_int_rows_scalar(codes: &[u8], ids: &[u32], stride: usize, coff: usize,
                           gg: usize, t01: &[i16], t23: &[i16], out: &mut [i32]) {
    debug_assert!(t01.len() >= gg * 16 && t23.len() >= gg * 16);
    for (j, &id) in ids.iter().enumerate() {
        let off = id as usize * stride + coff;
        let mut di = 0i32;
        for g in 0..gg {
            let b = codes[off + g] as usize;
            di += t01[g * 16 + (b >> 4)] as i32 + t23[g * 16 + (b & 15)] as i32;
        }
        out[j] = di;
    }
}

// ==================== aarch64 NEON arm ====================

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_int_batch_neon(prep: &Sc2SplitPrep, codes: &[u8], ids: &[u32],
                             stride: usize, coff: usize, gg: usize, out: &mut [i32]) {
    use std::arch::aarch64::*;
    assert!(gg % 16 == 0 && gg <= 64, "kernel: gg must be a multiple of 16 (gg={gg})");
    let m0f = vdupq_n_u8(0x0F);
    let cp = codes.as_ptr();
    let mut base = 0usize;
    while base < ids.len() {
        let cnt = (ids.len() - base).min(8);
        let lane = |j: usize| -> *const u8 {
            cp.add(*ids.get_unchecked(base + j) as usize * stride + coff)
        };
        let mut acc0 = vdupq_n_s32(0); // walk lanes base+0..3
        let mut acc1 = vdupq_n_s32(0); // walk lanes base+4..7
        for half in 0..gg / 16 {
            let z = vdupq_n_u8(0);
            let r0 = vld1q_u8(lane(0).add(half * 16));
            let r1 = if cnt > 1 { vld1q_u8(lane(1).add(half * 16)) } else { z };
            let r2 = if cnt > 2 { vld1q_u8(lane(2).add(half * 16)) } else { z };
            let r3 = if cnt > 3 { vld1q_u8(lane(3).add(half * 16)) } else { z };
            let r4 = if cnt > 4 { vld1q_u8(lane(4).add(half * 16)) } else { z };
            let r5 = if cnt > 5 { vld1q_u8(lane(5).add(half * 16)) } else { z };
            let r6 = if cnt > 6 { vld1q_u8(lane(6).add(half * 16)) } else { z };
            let r7 = if cnt > 7 { vld1q_u8(lane(7).add(half * 16)) } else { z };
            // 8x16 byte transpose: cols[k] = [column 2k (8B) | column 2k+1 (8B)]
            let a0 = vtrn1q_u8(r0, r1); let a1 = vtrn2q_u8(r0, r1);
            let a2 = vtrn1q_u8(r2, r3); let a3 = vtrn2q_u8(r2, r3);
            let a4 = vtrn1q_u8(r4, r5); let a5 = vtrn2q_u8(r4, r5);
            let a6 = vtrn1q_u8(r6, r7); let a7 = vtrn2q_u8(r6, r7);
            // reinterpret between stages (the vtrn intrinsics are element-typed)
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
            // NEON TRN interleaves EVEN elements per stage (unlike x86
            // unpack's low-half interleave), so cols[k] holds columns
            // [bitrev3(k) | bitrev3(k)+8] — measured empirically, not
            // derived: the group index must bit-reverse, the data must not.
            const BITREV3: [usize; 8] = [0, 4, 2, 6, 1, 5, 3, 7];
            for k in 0..8 {
                for hi_half in 0..2 {
                    let g = half * 16 + BITREV3[k] + hi_half * 8;
                    let src = if hi_half == 0 {
                        vget_low_u8(cols[k])
                    } else {
                        vget_high_u8(cols[k])
                    };
                    // duplicate the 8 lane indices into both halves; the
                    // high-half lookups are ignored (same table => harmless).
                    let idx = vcombine_u8(src, src);
                    let nhi = vshrq_n_u8(idx, 4);
                    let nlo = vandq_u8(idx, m0f);
                    // split 16B lo/hi byte tables (vqtbl1q holds 16B = only
                    // 8 x i16 entries; the split layout is mandatory):
                    // v01 = zip(lo_tbl[nhi], hi_tbl[nhi]) as 8 x i16.
                    let l01 = vld1q_u8(prep.lo01.as_ptr().add(g * 16));
                    let h01 = vld1q_u8(prep.hi01.as_ptr().add(g * 16));
                    let l23 = vld1q_u8(prep.lo23.as_ptr().add(g * 16));
                    let h23 = vld1q_u8(prep.hi23.as_ptr().add(g * 16));
                    let v01 = vreinterpretq_s16_u8(vzip1q_u8(
                        vqtbl1q_u8(l01, nhi), vqtbl1q_u8(h01, nhi)));
                    let v23 = vreinterpretq_s16_u8(vzip1q_u8(
                        vqtbl1q_u8(l23, nlo), vqtbl1q_u8(h23, nlo)));
                    // R5: widen the i16 pair BEFORE any accumulation.
                    // widen per 64-bit half (stdarch has no 128-bit vaddl)
                    let lo = vaddl_s16(vget_low_s16(v01), vget_low_s16(v23));
                    let hi = vaddl_s16(vget_high_s16(v01), vget_high_s16(v23));
                    acc0 = vaddq_s32(acc0, lo);
                    acc1 = vaddq_s32(acc1, hi);
                }
            }
        }
        let mut tmp = [0i32; 8];
        vst1q_s32(tmp.as_mut_ptr(), acc0);
        vst1q_s32(tmp.as_mut_ptr().add(4), acc1);
        out[base..base + cnt].copy_from_slice(&tmp[..cnt]);
        base += 8;
    }
}

// ==================== x86_64 arms ====================

/// Split shuffle-table layout (ALL SIMD arms): per group, the 16 i16 entries
/// decomposed into 16 lo bytes + 16 hi bytes. NEON: vzip1q(lo_tbl@idx,
/// hi_tbl@idx) rebuilds the i16 (vqtbl1q holds 16B = only 8 i16 entries, so
/// the split is MANDATORY on aarch64 too — the 32B-table vqtbl2q variant
/// would need byte-offset indices, +4 ops/group). AVX2:
/// or(shuf(lo), slli_epi16(shuf(hi),8)).
pub struct Sc2SplitPrep {
    pub lo01: Vec<u8>,  // [gg*16]
    pub hi01: Vec<u8>,  // [gg*16]
    pub lo23: Vec<u8>,  // [gg*16]
    pub hi23: Vec<u8>,  // [gg*16]
}

pub fn build_split_prep(t01: &[i16], t23: &[i16], gg: usize) -> Sc2SplitPrep {
    let mut p = Sc2SplitPrep {
        lo01: vec![0u8; gg * 16], hi01: vec![0u8; gg * 16],
        lo23: vec![0u8; gg * 16], hi23: vec![0u8; gg * 16],
    };
    for g in 0..gg {
        for k in 0..16 {
            let a = t01[g * 16 + k];
            let b = t23[g * 16 + k];
            p.lo01[g * 16 + k] = a as u8;
            p.hi01[g * 16 + k] = (a >> 8) as u8;
            p.lo23[g * 16 + k] = b as u8;
            p.hi23[g * 16 + k] = (b >> 8) as u8;
        }
    }
    p
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_int_batch_avx2(prep: &Sc2SplitPrep, codes: &[u8], ids: &[u32],
                             stride: usize, coff: usize, gg: usize, out: &mut [i32]) {
    use std::arch::x86_64::*;
    assert!(gg % 16 == 0 && gg <= 64, "kernel: gg must be a multiple of 16 (gg={gg})");
    let m0f = _mm_set1_epi8(0x0F);
    let cp = codes.as_ptr();
    let mut base = 0usize;
    while base < ids.len() {
        let cnt = (ids.len() - base).min(8);
        let lane = |j: usize| -> *const u8 {
            cp.add(*ids.get_unchecked(base + j) as usize * stride + coff)
        };
        let mut acc = _mm256_setzero_si256();
        for half in 0..gg / 16 {
            let ld = |j: usize| -> __m128i {
                if j < cnt {
                    _mm_loadu_si128(lane(j).add(half * 16) as *const __m128i)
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
            for k in 0..8 {
                for hi_half in 0..2 {
                    let g = half * 16 + k * 2 + hi_half;
                    let src = if hi_half == 0 {
                        _mm_unpacklo_epi64(cols[k], cols[k])
                    } else {
                        _mm_unpackhi_epi64(cols[k], cols[k])
                    };
                    let nhi = _mm_and_si128(_mm_srli_epi16(src, 4), m0f);
                    let nlo = _mm_and_si128(src, m0f);
                    // vpshufb emits ONE byte per index byte, so the i16
                    // entry rebuild must interleave the lo/hi RESULT bytes
                    // (unpacklo) — not or-shift from even index bytes.
                    let lut = |idx: __m128i, lo: *const u8, hi: *const u8| -> __m128i {
                        let rl = _mm_shuffle_epi8(
                            _mm_loadu_si128(lo as *const __m128i), idx);
                        let rh = _mm_shuffle_epi8(
                            _mm_loadu_si128(hi as *const __m128i), idx);
                        _mm_unpacklo_epi8(rl, rh) // 8 x i16, lanes 0..7
                    };
                    let v01 = lut(nhi, prep.lo01.as_ptr().add(g * 16),
                                  prep.hi01.as_ptr().add(g * 16));
                    let v23 = lut(nlo, prep.lo23.as_ptr().add(g * 16),
                                  prep.hi23.as_ptr().add(g * 16));
                    // R5: widen each i16 vector BEFORE any add (no madd).
                    acc = _mm256_add_epi32(acc,
                        _mm256_add_epi32(_mm256_cvtepi16_epi32(v01),
                                         _mm256_cvtepi16_epi32(v23)));
                }
            }
        }
        let mut tmp = [0i32; 8];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc);
        out[base..base + cnt].copy_from_slice(&tmp[..cnt]);
        base += 8;
    }
}

/// VNNI/VBMI GARNISH (compile-gated x86_64): pair tables ([t[g] | t[g+1]]
/// = 64B, one vpermb, avx512vbmi) with interleaved per-lane indices so
/// _mm256_dpwssd_epi32 (avx512vnni+vl) folds the SAME lane's two group
/// entries — the only arithmetically valid pair sum (a cross-lane pair sum
/// would be the R5 violation). Runtime-detected.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vbmi,avx512vnni,avx512vl,avx2")]
unsafe fn dot_int_batch_vnni(pairs01: &[[u8; 64]], pairs23: &[[u8; 64]], codes: &[u8],
                             ids: &[u32], stride: usize, coff: usize, gg: usize,
                             out: &mut [i32]) {
    use std::arch::x86_64::*;
    assert!(gg % 16 == 0 && gg <= 64, "kernel: gg must be a multiple of 16 (gg={gg})");
    let ones = _mm256_set1_epi16(1);
    let m10 = _mm_set1_epi8(0x10);
    let m0f = _mm_set1_epi8(0x0F);
    let cp = codes.as_ptr();
    let mut base = 0usize;
    while base < ids.len() {
        let cnt = (ids.len() - base).min(8);
        let lane = |j: usize| -> *const u8 {
            cp.add(*ids.get_unchecked(base + j) as usize * stride + coff)
        };
        let mut acc = _mm256_setzero_si256();
        for half in 0..gg / 16 {
            let ld = |j: usize| -> __m128i {
                if j < cnt {
                    _mm_loadu_si128(lane(j).add(half * 16) as *const __m128i)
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
            for k in 0..8 {
                let g = half * 16 + k * 2; // group pair (g, g+1)
                let cola = cols[k];        // [col g (8B) | col g+1 (8B)]
                let nib = |src: __m128i| -> (__m128i, __m128i) {
                    (_mm_and_si128(_mm_srli_epi16(src, 4), m0f),
                     _mm_and_si128(src, m0f))
                };
                let (nhi_a, nlo_a) = nib(cola);
                // interleaved per-lane index: [a0, b0|0x10, a1, b1|0x10, ...]
                // (the 0x10 bit selects the second group's half of the pair
                // table; vpermb uses low 6 bits).
                let mkidx = |x: __m128i, y: __m128i| -> __m512i {
                    let y16 = _mm_or_si128(y, m10);
                    let lo = _mm_unpacklo_epi8(x, y16); // 16 useful index bytes
                    _mm512_castsi128_si512(lo)
                };
                let colb_hi = _mm_unpackhi_epi64(nhi_a, nhi_a);
                let colb_lo = _mm_unpackhi_epi64(nlo_a, nlo_a);
                let t01 = _mm512_permutexvar_epi8(
                    mkidx(nhi_a, colb_hi),
                    _mm512_loadu_si512(pairs01[g / 2].as_ptr() as *const __m512i));
                let t23 = _mm512_permutexvar_epi8(
                    mkidx(nlo_a, colb_lo),
                    _mm512_loadu_si512(pairs23[g / 2].as_ptr() as *const __m512i));
                // dpwssd pair-sums adjacent i16 = the same lane's groups g,g+1.
                acc = _mm256_dpwssd_epi32(acc, _mm512_castsi512_si256(t01), ones);
                acc = _mm256_dpwssd_epi32(acc, _mm512_castsi512_si256(t23), ones);
            }
        }
        let mut tmp = [0i32; 8];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc);
        out[base..base + cnt].copy_from_slice(&tmp[..cnt]);
        base += 8;
    }
}

/// Pair-table builder for the VNNI garnish: [t[2k] | t[2k+1]] as raw LE bytes.
#[cfg(target_arch = "x86_64")]
pub fn build_vnni_pairs(t: &[i16], gg: usize) -> Vec<[u8; 64]> {
    let mut v = Vec::with_capacity(gg / 2);
    for k in 0..gg / 2 {
        let mut row = [0u8; 64];
        for (slot, g) in [(0usize, 2 * k), (1, 2 * k + 1)] {
            for e in 0..16 {
                let b = t[g * 16 + e].to_le_bytes();
                row[slot * 32 + e * 2] = b[0];
                row[slot * 32 + e * 2 + 1] = b[1];
            }
        }
        v.push(row);
    }
    v
}

// ==================== dispatchers ====================

/// Arch dispatch for the batch kernel (aarch64 NEON / x86_64 AVX2 / scalar).
#[cfg(target_arch = "aarch64")]
pub unsafe fn dot_int_batch(prep: &Sc2SplitPrep, codes: &[u8], ids: &[u32],
                            stride: usize, coff: usize, gg: usize, out: &mut [i32]) {
    debug_assert!(ids.len() <= 32 && out.len() >= ids.len());
    dot_int_batch_neon(prep, codes, ids, stride, coff, gg, out);
}

/// x86_64 dispatch: AVX2 arm when detected, scalar fallback otherwise
/// (canonical t01/t23 kept for the fallback + fidelity reference).
#[cfg(target_arch = "x86_64")]
pub unsafe fn dot_int_batch_x86(prep: &Sc2SplitPrep, t01: &[i16], t23: &[i16],
                                codes: &[u8], ids: &[u32], stride: usize, coff: usize,
                                gg: usize, out: &mut [i32]) {
    debug_assert!(ids.len() <= 32 && out.len() >= ids.len());
    if std::arch::is_x86_feature_detected!("avx2") {
        static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("[sc2c] x86_64 batch kernel: AVX2 DETECTED -> AVX2 arm ACTIVE \
                       (cross-arch law: RUNS on x86 silicon)");
        }
        dot_int_batch_avx2(prep, codes, ids, stride, coff, gg, out);
    } else {
        static ONCE2: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !ONCE2.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("[sc2c] x86_64 batch kernel: AVX2 NOT DETECTED -> SCALAR FALLBACK \
                       (cross-arch law: x86 SIMD arm did NOT run)");
        }
        dot_int_rows_scalar(codes, ids, stride, coff, gg, t01, t23, out);
    }
}

/// x86_64 VNNI-garnish dispatch: returns true iff the garnish arm ran.
#[cfg(target_arch = "x86_64")]
pub unsafe fn dot_int_batch_vnni_dispatch(pairs01: &[[u8; 64]], pairs23: &[[u8; 64]],
                                          t01: &[i16], t23: &[i16], codes: &[u8],
                                          ids: &[u32], stride: usize, coff: usize,
                                          gg: usize, out: &mut [i32]) -> bool {
    if std::arch::is_x86_feature_detected!("avx512vbmi")
        && std::arch::is_x86_feature_detected!("avx512vnni")
        && std::arch::is_x86_feature_detected!("avx512vl") {
        static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("[sc2c] VNNI/VBMI garnish: DETECTED -> dpwssd+vpermb arm ACTIVE");
        }
        dot_int_batch_vnni(pairs01, pairs23, codes, ids, stride, coff, gg, out);
        true
    } else {
        static ONCE2: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !ONCE2.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("[sc2c] VNNI/VBMI garnish: NOT DETECTED on this x86_64 -> garnish \
                       NOT ENGAGED (compile-checked only; AVX2 arm unaffected)");
        }
        false
    }
}

/// Scalar fallback for non-SIMD arches (kept for portability builds).
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub unsafe fn dot_int_batch(_prep: &Sc2SplitPrep, codes: &[u8], ids: &[u32],
                            stride: usize, coff: usize, gg: usize,
                            t01: &[i16], t23: &[i16], out: &mut [i32]) {
    dot_int_rows_scalar(codes, ids, stride, coff, gg, t01, t23, out);
}

// ==================== regression test ====================

#[cfg(test)]
mod tests {
    use super::*;

    /// LCG-driven synthetic corpus: kernel == scalar EXACTLY for every
    /// (gg, stride, coff, count) combination the walk and the bench use.
    #[test]
    fn kernel_equals_scalar_all_shapes() {
        let n = 4096usize;
        let mut x = 0x243F6A8885A308D3u64;
        let mut lcg = move || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
        let codes: Vec<u8> = (0..n * 32).map(|_| lcg() as u8).collect();
        let rows: Vec<u8> = (0..64 + n * 320).map(|_| lcg() as u8).collect();
        for &gg in &[16usize, 32] {
            // tables within the i16 bound, mixed signs
            let t01: Vec<i16> = (0..gg * 16)
                .map(|_| (lcg() % 30001) as i16 - 15000).collect();
            let t23: Vec<i16> = (0..gg * 16)
                .map(|_| (lcg() % 30001) as i16 - 15000).collect();
            let prep = build_split_prep(&t01, &t23, gg);
            for &(stride, coff, base) in &[(gg, 0usize, &codes), (320usize, 256usize, &rows)] {
                for &cnt in &[1usize, 3, 7, 8, 13, 32] {
                    let ids: Vec<u32> = (0..cnt)
                        .map(|_| (lcg() % (n - 1) as u64) as u32).collect();
                    let mut a = vec![0i32; 32];
                    let mut b = vec![0i32; 32];
                    dot_int_rows_scalar(base, &ids, stride, coff, gg, &t01, &t23, &mut a);
                    unsafe {
                        #[cfg(target_arch = "aarch64")]
                        dot_int_batch(&prep, base, &ids, stride, coff, gg, &mut b);
                        #[cfg(target_arch = "x86_64")]
                        dot_int_batch_x86(&prep, &t01, &t23, base, &ids,
                                          stride, coff, gg, &mut b);
                        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                        dot_int_batch(&prep, base, &ids, stride, coff, gg,
                                      &t01, &t23, &mut b);
                    }
                    for j in 0..cnt {
                        assert_eq!(a[j], b[j],
                            "gg={gg} stride={stride} coff={coff} cnt={cnt} j={j}: \
                             scalar={} kernel={}", a[j], b[j]);
                    }
                }
            }
        }
    }
}
