// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer

//! glove2_kernel — 2-bit arm of the glove walk (serving-grade port of the
//! standalone /root/glove_probe/glove4/src/bin/glove2_simd.rs, itself a
//! bit-exact port of g2_probe_e2.py with E2_MARGIN=0 E2_FLUSH_J=0).
//!
//! ADDITIVE module: reuses the graph/walk plumbing from glove4_kernel; adds
//! the 2-bit codes layout (50 B/point; byte g = dims 4g..4g+3, dim 4g+j in
//! bits (6-2j)..(7-2j)) and the 4-level LUT (mu + {-1.5,-0.5,0.5,1.5}*sigma).
//! Per-lane FP order matches the probe (j outer, g inner) => bit-exact keys.
//! Parity EXACT vs e4_base_ef{1024,1536,2048,3072}.json (nq500) standalone.
//!
//! no_std + alloc: file I/O lives in the calling bin.

use alloc::collections::BinaryHeap;
use alloc::vec::Vec;
use core::cmp::Reverse;

use crate::glove4_kernel::{Graph, Kern, OrdF64, Visited, WalkOut, DQ};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

pub const BYTES2: usize = DQ / 4; // 50
const BLK: usize = 56 * 8; // 50 used + pad

// Fixed 4-level z values — identical to the probe.
pub const Z4: [f64; 4] = [-1.5, -0.5, 0.5, 1.5];

/// LV2[level][dim] = mu[dim] + Z4[level]*sigma[dim], flattened lv[level*DQ+dim].
pub fn build_lv2(mu: &[f64], sigma: &[f64]) -> [f64; 4 * DQ] {
    let mut lv = [0.0f64; 4 * DQ];
    for l in 0..4 {
        for d in 0..DQ {
            lv[l * DQ + d] = mu[d] + Z4[l] * sigma[d];
        }
    }
    lv
}

pub struct Kernel2<'a> {
    pub codes: &'a [u8],   // n * BYTES2
    pub dn2: &'a [f32],    // n
    pub lv: [f64; 4 * DQ], // lv[level*DQ + dim]
    pub lut: Vec<f64>,     // per-query: lut[dim*4 + level], padded +8 for zmm loads
}

impl<'a> Kernel2<'a> {
    pub fn new(codes: &'a [u8], dn2: &'a [f32], lv: [f64; 4 * DQ]) -> Self {
        Kernel2 { codes, dn2, lv, lut: alloc::vec![0.0; DQ * 4 + 8] }
    }
    pub fn prep(&mut self, qp: &[f64]) {
        for d in 0..DQ {
            let q = qp[d];
            for l in 0..4 {
                self.lut[d * 4 + l] = q * self.lv[l * DQ + d];
            }
        }
    }
    // Reference scalar key — probe's exact accumulation order (j outer, g inner).
    #[inline(always)]
    pub fn key(&self, cand: u32, qn2: f64) -> f64 {
        let c = &self.codes[cand as usize * BYTES2..cand as usize * BYTES2 + BYTES2];
        let mut dot = 0.0f64;
        for j in 0..4 {
            let sh = 6 - 2 * j;
            for g in 0..BYTES2 {
                let b = (c[g] >> sh) & 3;
                dot += self.lut[(4 * g + j) * 4 + b as usize];
            }
        }
        qn2 + self.dn2[cand as usize] as f64 - 2.0 * dot
    }
}

// ---------- 8x8 byte transpose ----------
#[inline(always)]
fn transpose8x8(a: &mut [u64; 8]) {
    let mut i = 0;
    while i < 8 {
        let t = ((a[i] >> 8) ^ a[i + 1]) & 0x00FF00FF00FF00FF;
        a[i] ^= t << 8;
        a[i + 1] ^= t;
        i += 2;
    }
    let mut i = 0;
    while i < 8 {
        let mut j = i;
        while j < i + 2 {
            let t = ((a[j] >> 16) ^ a[j + 2]) & 0x0000FFFF0000FFFF;
            a[j] ^= t << 16;
            a[j + 2] ^= t;
            j += 1;
        }
        i += 4;
    }
    for j in 0..4 {
        let t = ((a[j] >> 32) ^ a[j + 4]) & 0x00000000FFFFFFFF;
        a[j] ^= t << 32;
        a[j + 4] ^= t;
    }
}

// blk[g*8 + t] = byte g of candidate t's code row. 50 = 6*8 + 2 (tail w=2).
#[inline(always)]
fn build_blk8(codes: &[u8], cands: &[u32; 8], blk: &mut [u8; BLK]) {
    let mut rows = [0u64; 8];
    let mut g0 = 0usize;
    while g0 < BYTES2 {
        let w = if g0 + 8 <= BYTES2 { 8 } else { BYTES2 - g0 }; // 8, tail 2
        for t in 0..8 {
            let p = unsafe { codes.as_ptr().add(cands[t] as usize * BYTES2 + g0) };
            rows[t] = if w == 8 {
                unsafe { (p as *const u64).read_unaligned() }
            } else {
                debug_assert_eq!(w, 2);
                unsafe { (p as *const u16).read_unaligned() as u64 }
            };
        }
        transpose8x8(&mut rows);
        for j in 0..w {
            blk[(g0 + j) * 8..(g0 + j) * 8 + 8].copy_from_slice(&rows[j].to_le_bytes());
        }
        g0 += 8;
    }
}

// ---------- AVX-512 batch-8 kernel (bit-exact per lane) ----------
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn key_batch8_avx512(
    k: &Kernel2,
    cands: &[u32; 8],
    qn2: f64,
    blk: &[u8; BLK],
    out: &mut [f64; 8],
) {
    let lut = k.lut.as_ptr();
    let m3 = _mm512_set1_epi64(3);
    let mut acc = _mm512_setzero_pd();
    macro_rules! jplane {
        ($sh:literal, $j:literal) => {{
            let mut g = 0usize;
            while g < BYTES2 {
                let b8 = _mm_loadl_epi64(blk.as_ptr().add(g * 8) as *const __m128i);
                let idx = _mm512_cvtepu8_epi64(b8);
                let code = _mm512_and_si512(_mm512_srli_epi64(idx, $sh), m3);
                let t = _mm512_loadu_pd(lut.add((4 * g + $j) * 4));
                let sel = _mm512_permutexvar_pd(code, t);
                acc = _mm512_add_pd(acc, sel);
                g += 1;
            }
        }};
    }
    jplane!(6, 0);
    jplane!(4, 1);
    jplane!(2, 2);
    jplane!(0, 3);
    let mut a = [0f64; 8];
    _mm512_storeu_pd(a.as_mut_ptr(), acc);
    for t in 0..8 {
        out[t] = qn2 + k.dn2[cands[t] as usize] as f64 - 2.0 * a[t];
    }
}

// ---------- AVX2 batch-8 kernel (vpgatherqq; bit-exact per lane) ----------
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn key_batch8_avx2(
    k: &Kernel2,
    cands: &[u32; 8],
    qn2: f64,
    blk: &[u8; BLK],
    out: &mut [f64; 8],
) {
    let lut = k.lut.as_ptr();
    let m3 = _mm256_set1_epi64x(3);
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    macro_rules! jplane {
        ($sh:literal, $j:literal) => {{
            let mut g = 0usize;
            while g < BYTES2 {
                let p = blk.as_ptr().add(g * 8);
                let b0 = _mm_loadl_epi64(p as *const __m128i);
                let b1 = _mm_loadl_epi64(p.add(4) as *const __m128i);
                let i0 = _mm256_cvtepu8_epi64(b0);
                let i1 = _mm256_cvtepu8_epi64(b1);
                let c0 = _mm256_and_si256(_mm256_srli_epi64(i0, $sh), m3);
                let c1 = _mm256_and_si256(_mm256_srli_epi64(i1, $sh), m3);
                let tb = lut.add((4 * g + $j) * 4);
                acc0 = _mm256_add_pd(acc0, _mm256_i64gather_pd(tb, c0, 8));
                acc1 = _mm256_add_pd(acc1, _mm256_i64gather_pd(tb, c1, 8));
                g += 1;
            }
        }};
    }
    jplane!(6, 0);
    jplane!(4, 1);
    jplane!(2, 2);
    jplane!(0, 3);
    let mut a = [0f64; 8];
    _mm256_storeu_pd(a.as_mut_ptr(), acc0);
    _mm256_storeu_pd(a.as_mut_ptr().add(4), acc1);
    for t in 0..8 {
        out[t] = qn2 + k.dn2[cands[t] as usize] as f64 - 2.0 * a[t];
    }
}

/// Greedy best-first walk — identical protocol to glove4_kernel::greedy
/// (M=0 baseline path of g2_probe_e2.py): same visit order, same admission
/// rule, same eval counting.
pub fn greedy2(
    g: &Graph,
    k: &Kernel2,
    qn2: f64,
    ef: usize,
    visited: &mut Visited,
    kern: Kern,
    pf: bool,
) -> WalkOut {
    let mut cand: BinaryHeap<Reverse<(OrdF64, u32)>> = BinaryHeap::new();
    let mut res: BinaryHeap<(OrdF64, u32)> = BinaryHeap::new();
    let k0 = k.key(g.medoid, qn2);
    cand.push(Reverse((OrdF64(k0), g.medoid)));
    visited.set(g.medoid);
    let mut pops = 0u64;
    let mut evals = 0u64;
    let mut fresh: Vec<u32> = Vec::with_capacity(64);
    let mut blk = alloc::boxed::Box::new([0u8; BLK]);
    while let Some(Reverse((OrdF64(dc), c))) = cand.pop() {
        // PF: prefetch the NEXT queued pop's CSR edge span (peek; pure hint,
        // zero semantic change). Disable via the pf flag (GLOVE_NO_PF=1).
        #[cfg(target_arch = "x86_64")]
        if pf {
            if let Some(Reverse((_, nc))) = cand.peek() {
                let ns = g.off[*nc as usize] as usize;
                let ne = g.off[*nc as usize + 1] as usize;
                if ne > ns {
                    let p = unsafe { g.to.as_ptr().add(ns) };
                    unsafe {
                        _mm_prefetch(p as *const i8, _MM_HINT_T0);
                        _mm_prefetch(p.add(64) as *const i8, _MM_HINT_T0);
                    }
                }
            }
        }
        if res.len() >= ef && dc > res.peek().unwrap().0 .0 {
            break;
        }
        res.push((OrdF64(dc), c));
        if res.len() > ef {
            res.pop();
        }
        let (s, e) = (g.off[c as usize] as usize, g.off[c as usize + 1] as usize);
        pops += 1;
        if e > s {
            fresh.clear();
            for &nb in &g.to[s..e] {
                if !visited.get(nb) {
                    fresh.push(nb);
                }
            }
            if !fresh.is_empty() {
                fresh.sort_unstable();
                fresh.dedup();
                for &nb in fresh.iter() {
                    visited.set(nb);
                }
                evals += fresh.len() as u64;
                let thr = if res.len() >= ef { res.peek().unwrap().0 .0 } else { f64::INFINITY };
                #[cfg(target_arch = "x86_64")]
                if kern != Kern::Scalar {
                    for &nb in fresh.iter() {
                        let p = unsafe { k.codes.as_ptr().add(nb as usize * BYTES2) };
                        unsafe {
                            _mm_prefetch(p as *const i8, _MM_HINT_T0);
                            _mm_prefetch(p.add(64) as *const i8, _MM_HINT_T0);
                        }
                    }
                }
                let mut i = 0usize;
                match kern {
                    Kern::Avx512 => {
                        let mut keys = [0f64; 8];
                        while i + 8 <= fresh.len() {
                            let c8: &[u32; 8] = fresh[i..i + 8].try_into().unwrap();
                            build_blk8(k.codes, c8, &mut blk);
                            #[cfg(target_arch = "x86_64")]
                            unsafe {
                                key_batch8_avx512(k, c8, qn2, &blk, &mut keys)
                            };
                            for t in 0..8 {
                                let kn = keys[t];
                                if res.len() < ef || kn < thr {
                                    cand.push(Reverse((OrdF64(kn), fresh[i + t])));
                                }
                            }
                            i += 8;
                        }
                    }
                    Kern::Avx2 => {
                        let mut keys = [0f64; 8];
                        while i + 8 <= fresh.len() {
                            let c8: &[u32; 8] = fresh[i..i + 8].try_into().unwrap();
                            build_blk8(k.codes, c8, &mut blk);
                            #[cfg(target_arch = "x86_64")]
                            unsafe {
                                key_batch8_avx2(k, c8, qn2, &blk, &mut keys)
                            };
                            for t in 0..8 {
                                let kn = keys[t];
                                if res.len() < ef || kn < thr {
                                    cand.push(Reverse((OrdF64(kn), fresh[i + t])));
                                }
                            }
                            i += 8;
                        }
                    }
                    Kern::Scalar => {}
                }
                for &nb in fresh[i..].iter() {
                    let kn = k.key(nb, qn2);
                    if res.len() < ef || kn < thr {
                        cand.push(Reverse((OrdF64(kn), nb)));
                    }
                }
            }
        }
    }
    let pool = res.iter().map(|&(_, id)| id).collect();
    WalkOut { pool, pops, evals }
}
