// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer

//! glove2_kernel — 2-bit arm of the glove walk (serving-grade port of the
//! standalone /data/glove_probe/glove4/src/bin/glove2_simd.rs, itself a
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

// NIGHT COUNCIL ADD-1 (2026-12-02, pre-registered in COUNCIL_NIGHT_20261202.md):
// const-generic row STRIDE S (50 = packed champion, 64 = padded arm) and FUSED
// dn2 (bytes 50..54 of the row carry the f32 dec_norm2 — two random fetches
// become one cache line). Default instantiation <50, false> monomorphizes to
// the champion's exact arithmetic — bit-exact by construction (same bytes,
// same FP order; only addresses change).
pub struct Kernel2<'a, const S: usize = BYTES2, const FUSED: bool = false> {
    pub codes: &'a [u8],   // n * S (row payload = BYTES2 code bytes [+ fused dn2])
    pub dn2: &'a [f32],    // n (unused when FUSED)
    pub lv: [f64; 4 * DQ], // lv[level*DQ + dim]
    pub lut: Vec<f64>,     // per-query: lut[dim*4 + level], padded +8 for zmm loads
}

/// ADD-1: dec_norm2 of a candidate — side array (FUSED=false, champion) or
/// fused in-row at bytes 50..54 (FUSED=true). Same f32 bits either way.
#[inline(always)]
fn dn2_of<const S: usize, const FUSED: bool>(k: &Kernel2<'_, S, FUSED>, cand: u32) -> f32 {
    if FUSED {
        let o = cand as usize * S + BYTES2;
        f32::from_le_bytes(k.codes[o..o + 4].try_into().unwrap())
    } else {
        k.dn2[cand as usize]
    }
}

impl<'a, const S: usize, const FUSED: bool> Kernel2<'a, S, FUSED> {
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
        let c = &self.codes[cand as usize * S..cand as usize * S + BYTES2];
        let mut dot = 0.0f64;
        for j in 0..4 {
            let sh = 6 - 2 * j;
            for g in 0..BYTES2 {
                let b = (c[g] >> sh) & 3;
                dot += self.lut[(4 * g + j) * 4 + b as usize];
            }
        }
        qn2 + dn2_of::<S, FUSED>(self, cand) as f64 - 2.0 * dot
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
// ADD-1: row stride is the const-generic S (50 champion / 64 padded arm).
#[inline(always)]
fn build_blk8<const S: usize>(codes: &[u8], cands: &[u32; 8], blk: &mut [u8; BLK]) {
    let mut rows = [0u64; 8];
    let mut g0 = 0usize;
    while g0 < BYTES2 {
        let w = if g0 + 8 <= BYTES2 { 8 } else { BYTES2 - g0 }; // 8, tail 2
        for t in 0..8 {
            let p = unsafe { codes.as_ptr().add(cands[t] as usize * S + g0) };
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
unsafe fn key_batch8_avx512<const S: usize, const FUSED: bool>(
    k: &Kernel2<'_, S, FUSED>,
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
        out[t] = qn2 + dn2_of::<S, FUSED>(k, cands[t]) as f64 - 2.0 * a[t];
    }
}

// ---------- AVX2 batch-8 kernel (vpgatherqq; bit-exact per lane) ----------
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn key_batch8_avx2<const S: usize, const FUSED: bool>(
    k: &Kernel2<'_, S, FUSED>,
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
        out[t] = qn2 + dn2_of::<S, FUSED>(k, cands[t]) as f64 - 2.0 * a[t];
    }
}

// ---------- NIGHT COUNCIL ADD-3 (2026-12-02, pre-registered) ----------
// 4-ary heaps over order-mapped keys — port of the production MinHeap4/TopEf
// shape (rabitq.rs) into the campaign walk. f64 keys map to u64 by the
// sign-flip transform, which is EXACTLY f64::total_cmp order (incl.
// -0.0 < +0.0 and NaN placement); with ids as tiebreak the (key,id) order is
// total, so the pop sequence is heap-implementation-independent (E10
// speed-package note) and the walk is bit-identical by construction.
// Env GLOVE_HEAP4=1 (default OFF = std BinaryHeap pair, champion verbatim).

#[inline(always)]
fn ordmap(x: f64) -> u64 {
    let b = x.to_bits();
    if (b as i64) < 0 { !b } else { b | (1u64 << 63) }
}
#[inline(always)]
fn ordunmap(m: u64) -> f64 {
    let b = if m & (1u64 << 63) != 0 { m & !(1u64 << 63) } else { !m };
    f64::from_bits(b)
}

/// 4-ary MIN-heap over (mapped key, id) — the candidates queue
/// (production MinHeap4 sift logic, tuple compare = key-then-id).
struct Heap4Min {
    a: Vec<(u64, u32)>,
}
impl Heap4Min {
    fn with_capacity(c: usize) -> Self {
        Heap4Min { a: Vec::with_capacity(c) }
    }
    #[inline]
    fn is_empty(&self) -> bool {
        self.a.is_empty()
    }
    #[inline]
    fn peek(&self) -> Option<(u64, u32)> {
        self.a.first().copied()
    }
    fn push(&mut self, v: (u64, u32)) {
        let mut i = self.a.len();
        self.a.push(v);
        while i > 0 {
            let p = (i - 1) / 4;
            if self.a[p] <= v {
                break;
            }
            self.a[i] = self.a[p];
            i = p;
        }
        self.a[i] = v;
    }
    fn pop(&mut self) -> (u64, u32) {
        let top = self.a[0];
        let last = self.a.pop().unwrap();
        if !self.a.is_empty() {
            let mut i = 0usize;
            loop {
                let c0 = 4 * i + 1;
                if c0 >= self.a.len() {
                    break;
                }
                let mut mc = c0;
                let mut mv = self.a[c0];
                for c in (c0 + 1)..(c0 + 4).min(self.a.len()) {
                    if self.a[c] < mv {
                        mv = self.a[c];
                        mc = c;
                    }
                }
                if mv >= last {
                    break;
                }
                self.a[i] = mv;
                i = mc;
            }
            self.a[i] = last;
        }
        top
    }
}

/// 4-ary MAX-heap over (mapped key, id) — the results pool (production TopEf
/// shape: peek/pop expose the WORST of the set).
struct Heap4Max {
    a: Vec<(u64, u32)>,
}
impl Heap4Max {
    fn with_capacity(c: usize) -> Self {
        Heap4Max { a: Vec::with_capacity(c) }
    }
    #[inline]
    fn len(&self) -> usize {
        self.a.len()
    }
    #[inline]
    fn peek(&self) -> (u64, u32) {
        self.a[0]
    }
    fn push(&mut self, v: (u64, u32)) {
        let mut i = self.a.len();
        self.a.push(v);
        while i > 0 {
            let p = (i - 1) / 4;
            if self.a[p] >= v {
                break;
            }
            self.a[i] = self.a[p];
            i = p;
        }
        self.a[i] = v;
    }
    fn pop(&mut self) -> (u64, u32) {
        let top = self.a[0];
        let last = self.a.pop().unwrap();
        if !self.a.is_empty() {
            let mut i = 0usize;
            loop {
                let c0 = 4 * i + 1;
                if c0 >= self.a.len() {
                    break;
                }
                let mut mc = c0;
                let mut mv = self.a[c0];
                for c in (c0 + 1)..(c0 + 4).min(self.a.len()) {
                    if self.a[c] > mv {
                        mv = self.a[c];
                        mc = c;
                    }
                }
                if mv <= last {
                    break;
                }
                self.a[i] = mv;
                i = mc;
            }
            self.a[i] = last;
        }
        top
    }
}

/// ADD-3: candidates-queue contract (monomorphized at the greedy2_impl call
/// sites — zero per-op dispatch; production CandPool pattern).
trait CandQ {
    fn with_cap(c: usize) -> Self;
    fn is_empty(&self) -> bool;
    fn peek(&self) -> Option<(f64, u32)>;
    fn pop(&mut self) -> (f64, u32);
    fn push(&mut self, key: f64, id: u32);
}
/// ADD-3: results-pool contract (max-heap semantics: peek = worst).
trait ResQ {
    fn with_cap(c: usize) -> Self;
    fn len(&self) -> usize;
    fn peek_worst(&self) -> f64;
    fn push(&mut self, key: f64, id: u32);
    fn pop_worst(&mut self);
    /// OFFICIAL-PROTOCOL test (2026-12-02): pool entries with their walk
    /// keys (heap-array order) — the k=100 answer is formed from these.
    fn keyed(&self) -> Vec<(f64, u32)>;
}

struct StdCand(BinaryHeap<Reverse<(OrdF64, u32)>>);
impl CandQ for StdCand {
    fn with_cap(c: usize) -> Self {
        let _ = c;
        StdCand(BinaryHeap::new())
    }
    #[inline]
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    #[inline]
    fn peek(&self) -> Option<(f64, u32)> {
        self.0.peek().map(|&Reverse((OrdF64(k), id))| (k, id))
    }
    #[inline]
    fn pop(&mut self) -> (f64, u32) {
        let Reverse((OrdF64(k), id)) = self.0.pop().unwrap();
        (k, id)
    }
    #[inline]
    fn push(&mut self, key: f64, id: u32) {
        self.0.push(Reverse((OrdF64(key), id)));
    }
}
struct H4Cand(Heap4Min);
impl CandQ for H4Cand {
    fn with_cap(c: usize) -> Self {
        H4Cand(Heap4Min::with_capacity(c))
    }
    #[inline]
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    #[inline]
    fn peek(&self) -> Option<(f64, u32)> {
        self.0.peek().map(|(k, id)| (ordunmap(k), id))
    }
    #[inline]
    fn pop(&mut self) -> (f64, u32) {
        let (k, id) = self.0.pop();
        (ordunmap(k), id)
    }
    #[inline]
    fn push(&mut self, key: f64, id: u32) {
        self.0.push((ordmap(key), id));
    }
}
struct StdRes(BinaryHeap<(OrdF64, u32)>);
impl ResQ for StdRes {
    fn with_cap(c: usize) -> Self {
        let _ = c;
        StdRes(BinaryHeap::new())
    }
    #[inline]
    fn len(&self) -> usize {
        self.0.len()
    }
    #[inline]
    fn peek_worst(&self) -> f64 {
        self.0.peek().unwrap().0 .0
    }
    #[inline]
    fn push(&mut self, key: f64, id: u32) {
        self.0.push((OrdF64(key), id));
    }
    #[inline]
    fn pop_worst(&mut self) {
        self.0.pop();
    }
    fn keyed(&self) -> Vec<(f64, u32)> {
        self.0.iter().map(|&(OrdF64(k), id)| (k, id)).collect()
    }
}
struct H4Res(Heap4Max);
impl ResQ for H4Res {
    fn with_cap(c: usize) -> Self {
        H4Res(Heap4Max::with_capacity(c))
    }
    #[inline]
    fn len(&self) -> usize {
        self.0.len()
    }
    #[inline]
    fn peek_worst(&self) -> f64 {
        ordunmap(self.0.peek().0)
    }
    #[inline]
    fn push(&mut self, key: f64, id: u32) {
        self.0.push((ordmap(key), id));
    }
    #[inline]
    fn pop_worst(&mut self) {
        self.0.pop();
    }
    fn keyed(&self) -> Vec<(f64, u32)> {
        self.0.a.iter().map(|&(k, id)| (ordunmap(k), id)).collect()
    }
}

/// Greedy best-first walk — identical protocol to glove4_kernel::greedy
/// (M=0 baseline path of g2_probe_e2.py): same visit order, same admission
/// rule, same eval counting. ADD-3: the walk body is monomorphized over the
/// heap pair (StdCand/StdRes = champion verbatim; H4Cand/H4Res = GLOVE_HEAP4
/// arm) — the (key,id) total order makes pops implementation-independent, so
/// both arms are bit-identical by construction (answer-fnv gated).
pub fn greedy2<const S: usize, const FUSED: bool>(
    g: &Graph,
    k: &Kernel2<'_, S, FUSED>,
    qn2: f64,
    ef: usize,
    visited: &mut Visited,
    kern: Kern,
    pf: bool,
) -> WalkOut {
    greedy2_impl::<S, FUSED, StdCand, StdRes>(g, k, qn2, ef, visited, kern, pf)
}

/// ADD-3 arm (GLOVE_HEAP4=1): the same walk over the 4-ary heap pair.
pub fn greedy2_h4<const S: usize, const FUSED: bool>(
    g: &Graph,
    k: &Kernel2<'_, S, FUSED>,
    qn2: f64,
    ef: usize,
    visited: &mut Visited,
    kern: Kern,
    pf: bool,
) -> WalkOut {
    greedy2_impl::<S, FUSED, H4Cand, H4Res>(g, k, qn2, ef, visited, kern, pf)
}

fn greedy2_impl<const S: usize, const FUSED: bool, C: CandQ, R: ResQ>(
    g: &Graph,
    k: &Kernel2<'_, S, FUSED>,
    qn2: f64,
    ef: usize,
    visited: &mut Visited,
    kern: Kern,
    pf: bool,
) -> WalkOut {
    let mut cand = C::with_cap(ef);
    let mut res = R::with_cap(ef);
    let k0 = k.key(g.medoid, qn2);
    cand.push(k0, g.medoid);
    visited.set(g.medoid);
    let mut pops = 0u64;
    let mut evals = 0u64;
    let mut fresh: Vec<u32> = Vec::with_capacity(64);
    let mut blk = alloc::boxed::Box::new([0u8; BLK]);
    while !cand.is_empty() {
        let (dc, c) = cand.pop();
        // PF: prefetch the NEXT queued pop's CSR edge span (peek; pure hint,
        // zero semantic change). Disable via the pf flag (GLOVE_NO_PF=1).
        #[cfg(target_arch = "x86_64")]
        if pf {
            if let Some((_, nc)) = cand.peek() {
                let ns = g.off[nc as usize] as usize;
                let ne = g.off[nc as usize + 1] as usize;
                if ne > ns {
                    let p = unsafe { g.to.as_ptr().add(ns) };
                    unsafe {
                        _mm_prefetch(p as *const i8, _MM_HINT_T0);
                        _mm_prefetch(p.add(64) as *const i8, _MM_HINT_T0);
                    }
                }
            }
        }
        if res.len() >= ef && dc > res.peek_worst() {
            break;
        }
        res.push(dc, c);
        if res.len() > ef {
            res.pop_worst();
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
                let thr = if res.len() >= ef { res.peek_worst() } else { f64::INFINITY };
                #[cfg(target_arch = "x86_64")]
                if kern != Kern::Scalar {
                    for &nb in fresh.iter() {
                        let p = unsafe { k.codes.as_ptr().add(nb as usize * S) };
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
                            build_blk8::<S>(k.codes, c8, &mut blk);
                            #[cfg(target_arch = "x86_64")]
                            unsafe {
                                key_batch8_avx512(k, c8, qn2, &blk, &mut keys)
                            };
                            for t in 0..8 {
                                let kn = keys[t];
                                if res.len() < ef || kn < thr {
                                    cand.push(kn, fresh[i + t]);
                                }
                            }
                            i += 8;
                        }
                    }
                    Kern::Avx2 => {
                        let mut keys = [0f64; 8];
                        while i + 8 <= fresh.len() {
                            let c8: &[u32; 8] = fresh[i..i + 8].try_into().unwrap();
                            build_blk8::<S>(k.codes, c8, &mut blk);
                            #[cfg(target_arch = "x86_64")]
                            unsafe {
                                key_batch8_avx2(k, c8, qn2, &blk, &mut keys)
                            };
                            for t in 0..8 {
                                let kn = keys[t];
                                if res.len() < ef || kn < thr {
                                    cand.push(kn, fresh[i + t]);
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
                        cand.push(kn, nb);
                    }
                }
            }
        }
    }
    let keyed = res.keyed();
    let pool: Vec<u32> = keyed.iter().map(|&(_, id)| id).collect();
    let pool_keys: Vec<f64> = keyed.iter().map(|&(k, _)| k).collect();
    WalkOut { pool, pops, evals, pool_keys }
}

// ---------- NIGHT COUNCIL lever (e) (2026-12-02, pre-registered) ----------
// Per-EDGE target-code colocation (the VIBE-leader layout): each node's row
// carries its edge-target ids AND the targets' 50B codes + dn2, so a whole
// expansion is ONE sequential ~1.9KB row read instead of 1 CSR span + deg
// random code fetches + deg random dn2 fetches. Built offline by
// coloc_build (CLOC v1); attached via GLOVE_COLOC=<path> (default OFF =
// champion verbatim). BIT-EXACT BY CONSTRUCTION: the code/dn2 bytes are
// verbatim copies (load-time tripwire proves it), the key math and FP order
// are unchanged, and the eval SET / thr / heap total-order are collection-
// order independent — the edge-order mark-on-collect below yields the same
// fresh set, the same visited evolution, and the same eval count as the
// champion's collect->sort->dedup->mark (duplicates collapse to the same
// id either way). answer-fnv gated like every night lever.

const SLOT54: usize = 54; // 50B code + 4B dn2 (fused)
const CHDR: usize = 64; // CLOC header bytes

use alloc::string::String;

pub struct Coloc2 {
    pub raw: Vec<u8>,
    pub n: usize,
    pub k: usize,     // max degree (slots per row)
    pub slot: usize,  // runtime slot stride = bytes2 + 4 (54 @ d=200, 100 @ d=384, 196 @ d=768)
    pub bytes2: usize, // runtime 2-bit code payload = d/4
    pub row: usize,   // 4*k + slot*k
}

impl Coloc2 {
    /// Parse + verify a CLOC v1 image (already read into memory by the
    /// calling bin — no_std module discipline) against the LIVE
    /// graph/codes/dn2 (LFED tripwire class: size/oaths, full id-stream
    /// FNV + deg_total, 256 sampled rows' id/code/dn2 bytes). Loud refusal
    /// on any mismatch. Runtime-d (2026-12-13): slot = d/4 + 4 for any d%4==0.
    pub fn parse(raw: Vec<u8>, g: &Graph, codes: &[u8], dn2: &[f32]) -> Result<Coloc2, String> {
        if raw.len() < CHDR || &raw[0..4] != b"CLOC" {
            return Err("bad magic (CLOC)".into());
        }
        let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        if version != 1 {
            return Err(alloc::format!("CLOC version {version} != 1"));
        }
        let n = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
        let k = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
        let slot = u32::from_le_bytes(raw[20..24].try_into().unwrap()) as usize;
        let row = u32::from_le_bytes(raw[24..28].try_into().unwrap()) as usize;
        let deg_total = u64::from_le_bytes(raw[28..36].try_into().unwrap());
        let fnv = u64::from_le_bytes(raw[36..44].try_into().unwrap());
        if n == 0 || codes.len() % n != 0 {
            return Err(alloc::format!("codes size {} not a multiple of n {n}", codes.len()));
        }
        let bytes2 = codes.len() / n;
        if slot != bytes2 + 4 || row != 4 * k + slot * k {
            return Err(alloc::format!("bad k/slot/row: {k}/{slot}/{row} (expected slot={})", bytes2 + 4));
        }
        if raw.len() != CHDR + n * row {
            return Err(alloc::format!("size {} != {}", raw.len(), CHDR + n * row));
        }
        if n != g.n {
            return Err(alloc::format!("n {n} != graph n {}", g.n));
        }
        // full id-stream FNV + deg_total re-verify (LFED class)
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut dtot = 0u64;
        for u in 0..n {
            let deg = (g.off[u + 1] - g.off[u]) as usize;
            let base = CHDR + u * row;
            for t in 0..deg {
                let nb = u32::from_le_bytes(raw[base + t * 4..base + t * 4 + 4].try_into().unwrap());
                if nb != g.to[g.off[u] as usize + t] {
                    return Err(alloc::format!("id mismatch u={u} t={t}"));
                }
                for b in nb.to_le_bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            dtot += deg as u64;
        }
        if dtot != deg_total || h != fnv {
            return Err(alloc::format!(
                "tripwire FAIL: deg_total {dtot}!={deg_total} fnv {h:016x}!={fnv:016x}"
            ));
        }
        // sampled code/dn2 byte-verify (256 nodes, all their slots)
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..256 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = (state % n as u64) as usize;
            let (s, e) = (g.off[u] as usize, g.off[u + 1] as usize);
            let base = CHDR + u * row;
            for t in 0..(e - s) {
                let nb = u32::from_le_bytes(raw[base + t * 4..base + t * 4 + 4].try_into().unwrap());
                let so = base + 4 * k + t * slot;
                if &raw[so..so + bytes2]
                    != &codes[nb as usize * bytes2..(nb as usize + 1) * bytes2]
                {
                    return Err(alloc::format!("code mismatch u={u} t={t}"));
                }
                if &raw[so + bytes2..so + slot] != dn2[nb as usize].to_le_bytes() {
                    return Err(alloc::format!("dn2 mismatch u={u} t={t}"));
                }
            }
        }
        Ok(Coloc2 { raw, n, k, slot, bytes2, row })
    }
}

// blk[g*8 + t] = byte g of slot t's code payload inside the node's row.
#[inline(always)]
fn build_blk8_span(rowb: &[u8], cbase: usize, slots: &[u32; 8], blk: &mut [u8; BLK]) {
    let mut rows = [0u64; 8];
    let mut g0 = 0usize;
    while g0 < BYTES2 {
        let w = if g0 + 8 <= BYTES2 { 8 } else { BYTES2 - g0 };
        for t in 0..8 {
            let p = unsafe { rowb.as_ptr().add(cbase + slots[t] as usize * SLOT54 + g0) };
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

// Scalar key from a colocated slot — identical arithmetic to Kernel2::key.
#[inline(always)]
fn key_span(
    k: &Kernel2<'_, BYTES2, false>,
    rowb: &[u8],
    cbase: usize,
    slot: usize,
    qn2: f64,
) -> f64 {
    let so = cbase + slot * SLOT54;
    let c = &rowb[so..so + BYTES2];
    let mut dot = 0.0f64;
    for j in 0..4 {
        let sh = 6 - 2 * j;
        for g in 0..BYTES2 {
            let b = (c[g] >> sh) & 3;
            dot += k.lut[(4 * g + j) * 4 + b as usize];
        }
    }
    let dn2v = f32::from_le_bytes(rowb[so + BYTES2..so + SLOT54].try_into().unwrap());
    qn2 + dn2v as f64 - 2.0 * dot
}

// AVX-512 batch-8 over colocated slots — identical per-lane math to
// key_batch8_avx512; dn2 arrives pre-extracted from the same span.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn key_batch8_avx512_c(
    k: &Kernel2<'_, BYTES2, false>,
    qn2: f64,
    blk: &[u8; BLK],
    dn2s: &[f32; 8],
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
        out[t] = qn2 + dn2s[t] as f64 - 2.0 * a[t];
    }
}

// AVX2 fallback (bit-exact per lane), same shape as key_batch8_avx2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn key_batch8_avx2_c(
    k: &Kernel2<'_, BYTES2, false>,
    qn2: f64,
    blk: &[u8; BLK],
    dn2s: &[f32; 8],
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
        out[t] = qn2 + dn2s[t] as f64 - 2.0 * a[t];
    }
}

/// Colocated greedy walk — same protocol as greedy2 (identical visit set,
/// admission rule, eval counting; see the module note above for the
/// bit-exactness argument). The entry key uses the global packed codes
/// exactly like the champion.
pub fn greedy2c(
    g: &Graph,
    k: &Kernel2<'_, BYTES2, false>,
    cl: &Coloc2,
    qn2: f64,
    ef: usize,
    visited: &mut Visited,
    kern: Kern,
    pf: bool,
) -> WalkOut {
    greedy2c_impl::<StdCand, StdRes>(g, k, cl, qn2, ef, visited, kern, pf)
}

/// Coloc + 4-ary heap combo arm (GLOVE_COLOC + GLOVE_HEAP4).
pub fn greedy2c_h4(
    g: &Graph,
    k: &Kernel2<'_, BYTES2, false>,
    cl: &Coloc2,
    qn2: f64,
    ef: usize,
    visited: &mut Visited,
    kern: Kern,
    pf: bool,
) -> WalkOut {
    greedy2c_impl::<H4Cand, H4Res>(g, k, cl, qn2, ef, visited, kern, pf)
}

fn greedy2c_impl<C: CandQ, R: ResQ>(
    g: &Graph,
    k: &Kernel2<'_, BYTES2, false>,
    cl: &Coloc2,
    qn2: f64,
    ef: usize,
    visited: &mut Visited,
    kern: Kern,
    pf: bool,
) -> WalkOut {
    let mut cand = C::with_cap(ef);
    let mut res = R::with_cap(ef);
    let k0 = k.key(g.medoid, qn2);
    cand.push(k0, g.medoid);
    visited.set(g.medoid);
    let mut pops = 0u64;
    let mut evals = 0u64;
    let mut fresh: Vec<(u32, u32)> = Vec::with_capacity(64); // (id, slot)
    let mut blk = alloc::boxed::Box::new([0u8; BLK]);
    let cbase = 4 * cl.k;
    while !cand.is_empty() {
        let (dc, c) = cand.pop();
        // PF: prefetch the NEXT queued pop's coloc row head (peek; pure hint).
        #[cfg(target_arch = "x86_64")]
        if pf {
            if let Some((_, nc)) = cand.peek() {
                let deg = (g.off[nc as usize + 1] - g.off[nc as usize]) as usize;
                if deg > 0 {
                    let p = unsafe { cl.raw.as_ptr().add(CHDR + nc as usize * cl.row) };
                    unsafe {
                        _mm_prefetch(p as *const i8, _MM_HINT_T0);
                        _mm_prefetch(p.add(64) as *const i8, _MM_HINT_T0);
                    }
                }
            }
        }
        if res.len() >= ef && dc > res.peek_worst() {
            break;
        }
        res.push(dc, c);
        if res.len() > ef {
            res.pop_worst();
        }
        let (s, e) = (g.off[c as usize] as usize, g.off[c as usize + 1] as usize);
        pops += 1;
        if e > s {
            let deg = e - s;
            let rb0 = CHDR + c as usize * cl.row;
            let rowb = &cl.raw[rb0..rb0 + cl.row];
            fresh.clear();
            for t in 0..deg {
                let nb = u32::from_le_bytes(rowb[t * 4..t * 4 + 4].try_into().unwrap());
                if !visited.get(nb) {
                    visited.set(nb);
                    fresh.push((nb, t as u32));
                }
            }
            evals += fresh.len() as u64;
            let thr = if res.len() >= ef { res.peek_worst() } else { f64::INFINITY };
            #[cfg(target_arch = "x86_64")]
            if kern != Kern::Scalar {
                // the whole code area is one sequential span — stride hints
                let nbytes = deg * SLOT54;
                let mut o = 0usize;
                while o < nbytes {
                    let p = unsafe { rowb.as_ptr().add(cbase + o) };
                    unsafe {
                        _mm_prefetch(p as *const i8, _MM_HINT_T0);
                    }
                    o += 256;
                }
            }
            let mut i = 0usize;
            match kern {
                Kern::Avx512 => {
                    let mut keys = [0f64; 8];
                    let mut slots = [0u32; 8];
                    let mut dn2s = [0f32; 8];
                    while i + 8 <= fresh.len() {
                        for t in 0..8 {
                            let slot = fresh[i + t].1 as usize;
                            slots[t] = slot as u32;
                            let so = cbase + slot * SLOT54;
                            dn2s[t] =
                                f32::from_le_bytes(rowb[so + BYTES2..so + SLOT54].try_into().unwrap());
                        }
                        build_blk8_span(rowb, cbase, &slots, &mut blk);
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            key_batch8_avx512_c(k, qn2, &blk, &dn2s, &mut keys)
                        };
                        for t in 0..8 {
                            let kn = keys[t];
                            if res.len() < ef || kn < thr {
                                cand.push(kn, fresh[i + t].0);
                            }
                        }
                        i += 8;
                    }
                }
                Kern::Avx2 => {
                    let mut keys = [0f64; 8];
                    let mut slots = [0u32; 8];
                    let mut dn2s = [0f32; 8];
                    while i + 8 <= fresh.len() {
                        for t in 0..8 {
                            let slot = fresh[i + t].1 as usize;
                            slots[t] = slot as u32;
                            let so = cbase + slot * SLOT54;
                            dn2s[t] =
                                f32::from_le_bytes(rowb[so + BYTES2..so + SLOT54].try_into().unwrap());
                        }
                        build_blk8_span(rowb, cbase, &slots, &mut blk);
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            key_batch8_avx2_c(k, qn2, &blk, &dn2s, &mut keys)
                        };
                        for t in 0..8 {
                            let kn = keys[t];
                            if res.len() < ef || kn < thr {
                                cand.push(kn, fresh[i + t].0);
                            }
                        }
                        i += 8;
                    }
                }
                Kern::Scalar => {}
            }
            for &(nid, slot) in fresh[i..].iter() {
                let kn = key_span(k, rowb, cbase, slot as usize, qn2);
                if res.len() < ef || kn < thr {
                    cand.push(kn, nid);
                }
            }
        }
    }
    let keyed = res.keyed();
    let pool: Vec<u32> = keyed.iter().map(|&(_, id)| id).collect();
    let pool_keys: Vec<f64> = keyed.iter().map(|&(k, _)| k).collect();
    WalkOut { pool, pops, evals, pool_keys }
}
