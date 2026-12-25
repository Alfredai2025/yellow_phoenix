// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer

//! glove4_kernel — 4-bit LUT distance kernel + greedy-walk sweep support for
//! the glove 200-dim 4-bit arm (YPFL v3 graph + codes4bit layout).
//!
//! ADDITIVE module: self-contained, no edits to existing engine code paths.
//! Protocol-faithful port of the validated standalone bench
//! (/data/glove_probe/glove4, parity EXACT vs the campaign probe at
//! ef1536/2048/3072/3584/4096/4700, nq500).
//!
//! Kernel selection at runtime: AVX-512 (vpermt2pd pair-select, per-lane FP
//! order identical to the scalar reference => bit-exact keys) > AVX2
//! (vpgatherqq pair-select, also bit-exact) > scalar. `fast` mode
//! (pair-add accumulator) is NOT bit-exact and exists for experiments only.
//!
//! no_std + alloc: file I/O lives in the calling bin (src/bin/glove4_sweep.rs).

use alloc::collections::BinaryHeap;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::sync::atomic::{AtomicBool, Ordering as AOrd};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

// ---------- hugepage advisory (placement only; bit-identical results) ----------
// 2MB backing for the big random-access arrays via madvise(MADV_HUGEPAGE)
// + MADV_COLLAPSE (kernel 6.1+; errors ignored). Inline syscall: no new deps,
// no_std-safe. Default ON; bins disable via set_hugepages(false) (GLOVE_NO_HP=1).
static HP_ON: AtomicBool = AtomicBool::new(true);
pub fn set_hugepages(on: bool) {
    HP_ON.store(on, AOrd::Relaxed);
}
pub fn hugepages_on() -> bool {
    HP_ON.load(AOrd::Relaxed)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn sys_madvise(addr: *mut u8, len: usize, advice: i32) -> i64 {
    let ret: i64;
    core::arch::asm!(
        "syscall",
        inlateout("rax") 28i64 => ret, // SYS_madvise
        in("rdi") addr,
        in("rsi") len,
        in("rdx") advice as i64,
        out("rcx") _,
        out("r11") _,
        options(nostack)
    );
    ret
}
const MADV_HUGEPAGE: i32 = 14;
const MADV_COLLAPSE: i32 = 25;

pub fn advise_huge<T>(v: &[T]) {
    if !hugepages_on() {
        return;
    }
    let len = v.len() * core::mem::size_of::<T>();
    if len < (1 << 17) {
        return; // only >= 128KB allocations
    }
    let base = v.as_ptr() as usize;
    let start = (base + 4095) & !4095usize;
    let end = (base + len) & !4095usize;
    if end <= start {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        sys_madvise(start as *mut u8, end - start, MADV_HUGEPAGE);
        sys_madvise(start as *mut u8, end - start, MADV_COLLAPSE);
    }
}

pub const DQ: usize = 200;
pub const BYTES: usize = DQ / 2;
const BLK: usize = 104 * 8; // 100 used + pad

// scipy norm.ppf((arange(16)+0.5)/16) — identical constants to the probe.
pub const Z16: [f64; 16] = [
    -1.86273186742165153e+00, -1.31801089730353693e+00, -1.00999016924958207e+00,
    -7.76421761147927714e-01, -5.79132162255555971e-01, -4.02250065321725359e-01,
    -2.37202109328787686e-01, -7.84124127331121967e-02, 7.84124127331121967e-02,
    2.37202109328787686e-01, 4.02250065321725359e-01, 5.79132162255555971e-01,
    7.76421761147927714e-01, 1.00999016924958207e+00, 1.31801089730353693e+00,
    1.86273186742165153e+00,
];

#[derive(Clone, Copy, PartialEq)]
pub struct OrdF64(pub f64);
impl Eq for OrdF64 {}
impl PartialOrd for OrdF64 {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) }
}
impl Ord for OrdF64 {
    fn cmp(&self, o: &Self) -> Ordering { self.0.total_cmp(&o.0) }
}

fn read_u64le(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn read_u32le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

pub struct Graph {
    pub medoid: u32,
    pub n: usize,
    pub to: Vec<u32>,  // edge targets (CSR values)
    pub off: Vec<u32>, // n+1 offsets
}

/// Parse a YPFL v3 graph image (already read into memory by the caller).
pub fn load_graph(raw: &[u8]) -> Result<Graph, &'static str> {
    if raw.len() < 5 + 7 * 8 || &raw[0..4] != b"YPFL" {
        return Err("bad magic");
    }
    if raw[4] != 3 {
        return Err("bad version");
    }
    let medoid = read_u64le(raw, 5 + 5 * 8) as u32; // pd,m,l,efs,nl,medoid,n
    let n = read_u64le(raw, 5 + 6 * 8) as usize;
    let mut o = 5 + 7 * 8;
    let arena = read_u64le(raw, o) as usize;
    o += 8 + arena * 4 + 16 * n;
    let elen = read_u64le(raw, o) as usize;
    o += 8;
    if raw.len() < o + elen * 8 + (n + 1) * 4 {
        return Err("truncated graph");
    }
    let mut to = Vec::with_capacity(elen);
    for i in 0..elen {
        to.push(read_u32le(raw, o + i * 8)); // pairs (target, meta) -> target
    }
    o += elen * 8;
    let mut off = Vec::with_capacity(n + 1);
    for i in 0..=n {
        off.push(read_u32le(raw, o + i * 4));
    }
    advise_huge(&to);
    advise_huge(&off);
    Ok(Graph { medoid, n, to, off })
}

/// Parse mu/sigma vectors out of the est_meta JSON text (minimal scanner,
/// same semantics as the reference bench).
pub fn parse_meta(s: &str) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    let grab = |key: &str| -> Result<Vec<f64>, &'static str> {
        let k = alloc::format!("\"{}\"", key);
        let i = s.find(&k).ok_or("meta missing key")?;
        let a = s[i..].find('[').ok_or("meta missing [")? + i + 1;
        let b = s[a..].find(']').ok_or("meta missing ]")? + a;
        Ok(s[a..b]
            .split(',')
            .filter_map(|t| t.trim().parse::<f64>().ok())
            .collect())
    };
    let mu = grab("mu")?;
    let sigma = grab("sigma")?;
    if mu.len() != DQ || sigma.len() != DQ {
        return Err("meta dim mismatch");
    }
    Ok((mu, sigma))
}

/// LV[level][dim] = mu[dim] + Z16[level]*sigma[dim], flattened lv[level*DQ+dim].
pub fn build_lv(mu: &[f64], sigma: &[f64]) -> [f64; 16 * DQ] {
    let mut lv = [0.0f64; 16 * DQ];
    for l in 0..16 {
        for d in 0..DQ {
            lv[l * DQ + d] = mu[d] + Z16[l] * sigma[d];
        }
    }
    lv
}

pub struct Kernel<'a> {
    pub codes: &'a [u8],    // n * BYTES
    pub dn2: &'a [f32],     // n
    pub lv: [f64; 16 * DQ], // lv[level*DQ + dim]
    pub lut: Vec<f64>,      // per-query: lut[dim*16 + level]
}

impl<'a> Kernel<'a> {
    pub fn new(codes: &'a [u8], dn2: &'a [f32], lv: [f64; 16 * DQ]) -> Self {
        Kernel { codes, dn2, lv, lut: alloc::vec![0.0; DQ * 16] }
    }
    pub fn prep(&mut self, qp: &[f64]) {
        for d in 0..DQ {
            let q = qp[d];
            for l in 0..16 {
                self.lut[d * 16 + l] = q * self.lv[l * DQ + d];
            }
        }
    }
    #[inline(always)]
    pub fn key(&self, cand: u32, qn2: f64) -> f64 {
        let c = &self.codes[cand as usize * BYTES..cand as usize * BYTES + BYTES];
        let mut dot = 0.0f64;
        for g in 0..BYTES {
            let byte = c[g];
            dot += self.lut[(2 * g) * 16 + (byte >> 4) as usize];
            dot += self.lut[(2 * g + 1) * 16 + (byte & 15) as usize];
        }
        qn2 + self.dn2[cand as usize] as f64 - 2.0 * dot
    }
}

// ---------- visited bitset (same semantics as Vec<bool>, memset-clearable) ----------
pub struct Visited {
    w: Vec<u64>,
}
impl Visited {
    pub fn new(n: usize) -> Self {
        let w = alloc::vec![0u64; (n + 63) / 64];
        advise_huge(&w);
        Visited { w }
    }
    #[inline(always)]
    pub fn get(&self, i: u32) -> bool {
        (self.w[i as usize >> 6] >> (i as usize & 63)) & 1 != 0
    }
    #[inline(always)]
    pub fn set(&mut self, i: u32) {
        self.w[i as usize >> 6] |= 1u64 << (i as usize & 63);
    }
    pub fn clear(&mut self) {
        self.w.fill(0);
    }
}

// ---------- 8x8 byte transpose (u64 lanes) ----------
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

// Gather byte g of each of the 8 candidate rows into blk[g*8 + t].
#[inline(always)]
fn build_blk8(codes: &[u8], cands: &[u32; 8], blk: &mut [u8; BLK]) {
    let mut rows = [0u64; 8];
    let mut g0 = 0usize;
    while g0 < BYTES {
        let w = if g0 + 8 <= BYTES { 8 } else { BYTES - g0 }; // 8, tail 4
        for t in 0..8 {
            let p = unsafe { codes.as_ptr().add(cands[t] as usize * BYTES + g0) };
            rows[t] = if w == 8 {
                unsafe { (p as *const u64).read_unaligned() }
            } else {
                debug_assert_eq!(w, 4);
                unsafe { (p as *const u32).read_unaligned() as u64 }
            };
        }
        transpose8x8(&mut rows);
        for j in 0..w {
            blk[(g0 + j) * 8..(g0 + j) * 8 + 8].copy_from_slice(&rows[j].to_le_bytes());
        }
        g0 += 8;
    }
}

// ---------- AVX-512 batch-8 kernel ----------
// Per-lane FP order identical to scalar key() when PAIR=false (bit-exact).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn key_batch8_avx512<const PAIR: bool>(
    k: &Kernel,
    cands: &[u32; 8],
    qn2: f64,
    blk: &[u8; BLK],
    out: &mut [f64; 8],
) {
    let lut = k.lut.as_ptr();
    let m15 = _mm512_set1_epi64(15);
    let mut acc = _mm512_setzero_pd();
    let mut acclo = _mm512_setzero_pd();
    let mut g = 0usize;
    while g < BYTES {
        let b8 = _mm_loadl_epi64(blk.as_ptr().add(g * 8) as *const __m128i);
        let idx = _mm512_cvtepu8_epi64(b8);
        let hi = _mm512_srli_epi64(idx, 4);
        let lo = _mm512_and_si512(idx, m15);
        let t0 = _mm512_loadu_pd(lut.add(32 * g));
        let t1 = _mm512_loadu_pd(lut.add(32 * g + 8));
        let t2 = _mm512_loadu_pd(lut.add(32 * g + 16));
        let t3 = _mm512_loadu_pd(lut.add(32 * g + 24));
        let hv = _mm512_permutex2var_pd(t0, hi, t1);
        let lv = _mm512_permutex2var_pd(t2, lo, t3);
        if PAIR {
            acclo = _mm512_add_pd(acclo, _mm512_add_pd(hv, lv));
        } else {
            acc = _mm512_add_pd(acc, hv);
            acc = _mm512_add_pd(acc, lv);
        }
        g += 1;
    }
    let mut a = [0f64; 8];
    if PAIR {
        _mm512_storeu_pd(a.as_mut_ptr(), _mm512_add_pd(acc, acclo));
    } else {
        _mm512_storeu_pd(a.as_mut_ptr(), acc);
    }
    for t in 0..8 {
        out[t] = qn2 + k.dn2[cands[t] as usize] as f64 - 2.0 * a[t];
    }
}

// ---------- AVX2 batch-8 kernel (vpgatherqq select; bit-exact per lane) ----------
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn key_batch8_avx2(
    k: &Kernel,
    cands: &[u32; 8],
    qn2: f64,
    blk: &[u8; BLK],
    out: &mut [f64; 8],
) {
    let lut = k.lut.as_ptr();
    let m15 = _mm256_set1_epi64x(15);
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut g = 0usize;
    while g < BYTES {
        let p = blk.as_ptr().add(g * 8);
        let b0 = _mm_loadl_epi64(p as *const __m128i);
        let b1 = _mm_loadl_epi64(p.add(4) as *const __m128i);
        let i0 = _mm256_cvtepu8_epi64(b0);
        let i1 = _mm256_cvtepu8_epi64(b1);
        let hi0 = _mm256_srli_epi64(i0, 4);
        let hi1 = _mm256_srli_epi64(i1, 4);
        let lo0 = _mm256_and_si256(i0, m15);
        let lo1 = _mm256_and_si256(i1, m15);
        let bh = lut.add(32 * g);
        let bl = lut.add(32 * g + 16);
        let hv0 = _mm256_i64gather_pd(bh, hi0, 8);
        let hv1 = _mm256_i64gather_pd(bh, hi1, 8);
        let lv0 = _mm256_i64gather_pd(bl, lo0, 8);
        let lv1 = _mm256_i64gather_pd(bl, lo1, 8);
        acc0 = _mm256_add_pd(acc0, hv0);
        acc1 = _mm256_add_pd(acc1, hv1);
        acc0 = _mm256_add_pd(acc0, lv0);
        acc1 = _mm256_add_pd(acc1, lv1);
        g += 1;
    }
    let mut a = [0f64; 8];
    _mm256_storeu_pd(a.as_mut_ptr(), acc0);
    _mm256_storeu_pd(a.as_mut_ptr().add(4), acc1);
    for t in 0..8 {
        out[t] = qn2 + k.dn2[cands[t] as usize] as f64 - 2.0 * a[t];
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Kern {
    Scalar,
    Avx2,
    Avx512,
}

impl Kern {
    pub fn name(self) -> &'static str {
        match self {
            Kern::Scalar => "scalar",
            Kern::Avx2 => "avx2",
            Kern::Avx512 => "avx512",
        }
    }
}

/// Runtime kernel selection (highest available first). With the crate's
/// `std` feature (default) this uses OS-aware runtime detection; in no_std
/// builds it conservatively follows compile-time target features.
pub fn select_kern() -> Kern {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "std")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return Kern::Avx512;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return Kern::Avx2;
            }
        }
        #[cfg(not(feature = "std"))]
        {
            if cfg!(target_feature = "avx512f") {
                return Kern::Avx512;
            }
            if cfg!(target_feature = "avx2") {
                return Kern::Avx2;
            }
        }
    }
    Kern::Scalar
}

pub struct WalkOut {
    pub pool: Vec<u32>,
    pub pops: u64,
    pub evals: u64,
    /// OFFICIAL-PROTOCOL test (2026-12-02): the walk key of each pool entry
    /// (same order as `pool`) — needed to form the k=100 answer by key
    /// without re-scoring. Additive; consumers of `pool` are unchanged.
    pub pool_keys: Vec<f64>,
}

/// Greedy best-first walk — behavior-identical to the reference bench:
/// same visit order, same admission rule, same eval counting.
pub fn greedy(
    g: &Graph,
    k: &Kernel,
    qn2: f64,
    ef: usize,
    visited: &mut Visited,
    kern: Kern,
    fast: bool,
    margin: f64,
    pf: bool,
) -> WalkOut {
    use core::cmp::Reverse;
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
        // E2 terminal margin: break only when the best queued candidate is
        // worse than the current worst result by more than `margin` (M=0 baseline).
        if res.len() >= ef && dc > res.peek().unwrap().0 .0 + margin {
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
                        let p = unsafe { k.codes.as_ptr().add(nb as usize * BYTES) };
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
                                if fast {
                                    key_batch8_avx512::<true>(k, c8, qn2, &blk, &mut keys);
                                } else {
                                    key_batch8_avx512::<false>(k, c8, qn2, &blk, &mut keys);
                                }
                            }
                            for t in 0..8 {
                                let kn = keys[t];
                                if res.len() < ef || kn < thr + margin {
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
                                if res.len() < ef || kn < thr + margin {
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
                    if res.len() < ef || kn < thr + margin {
                        cand.push(Reverse((OrdF64(kn), nb)));
                    }
                }
            }
        }
    }
    let pool: Vec<u32> = res.iter().map(|&(_, id)| id).collect();
    let pool_keys: Vec<f64> = res.iter().map(|&(OrdF64(k), _)| k).collect();
    WalkOut { pool, pops, evals, pool_keys }
}
