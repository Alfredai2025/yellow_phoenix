// glove_engine.rs — WRAPPER PHASE 1 (2026-12-02, pre-registered in
// /data/glove_probe/WRAPPER_PHASE1_20261202.md): the ONE general engine
// binary of the crown family — runtime N/D read from the data files, no
// compile-time dataset constants.
//
//   n: from the YPFL graph header (load_graph). d: from est_meta.json
//   (mu length); code row bytes = d/4 asserted against codes2bit.u8 size.
//   d == 200 -> the existing parity-gated champion kernels (glove2_kernel,
//   ZERO kernel edits). d != 200 -> a self-contained runtime-d scalar
//   fallback walk (same protocol, unoptimized, labeled GENERIC-D; new
//   datasets gate their own numbers).
//
// Data-dir convention (what the VIBE fit() writes):
//   graph.ypfl  codes2bit.u8  dec_norm2.f32  est_meta.json  rot_P.f32
//   payload.f32 (row-normalized; the exact-rerank basis)
//   queries.f32 gt100.u32 (bench only)
//   rot_queries.f64.bin / rot_qn2.f64.bin (OPTIONAL precomputed rotated
//     queries — bench prefers them when present: bit-identical parity path)
//   coloc2bit.bin via GLOVE_COLOC=<path> (optional per-edge colocation arm)
//
// Subcommands:
//   bench <ef> <nq> <passes> [data_dir]  — glove_serve-compatible steady
//     protocol + answer-fnv (the parity instrument; same recipe).
//   serve [data_dir]                     — the crown serve protocol for the
//     VIBE prepared-query hooks: env EF / K_OUT (default 100) / RERANK=1 +
//     GLOVE_ROW64 / GLOVE_HEAP4 / GLOVE_COLOC / GLOVE_NO_HP / GLOVE_NO_PF;
//     loop: read exactly d*4 bytes (one raw f32 query) from stdin, write
//     K_OUT u32 LE ids to stdout, flush; stdin EOF = clean exit. The answer
//     = exact-f32-reranked top-K of the walk pool (RERANK=1; the official
//     basis — rerank is LOAD-BEARING, see COUNCIL_NIGHT_20261202.md).
//     GLOVE_EVLOG=1 prints "EV <evals>" per query on stderr (gate driver).

use std::fs;
use std::time::Instant;

use pams::glove2_kernel::{build_lv2, greedy2, greedy2_h4, greedy2c, greedy2c_h4, Coloc2, Kernel2, BYTES2};
use pams::glove4_kernel::{advise_huge, load_graph, select_kern, set_hugepages, Graph, Kern, Visited, DQ};

const FNV_OFF: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn read_f32_file(path: &str) -> Vec<f32> {
    let raw = fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Runtime-d est_meta parser (glove4_kernel::parse_meta asserts the const DQ;
/// the general engine reads any d).
fn parse_meta_dyn(path: &str) -> (Vec<f64>, Vec<f64>) {
    let s = fs::read_to_string(path).expect("read est_meta");
    let grab = |key: &str| -> Vec<f64> {
        let k = format!("\"{}\"", key);
        let i = s.find(&k).unwrap_or_else(|| panic!("meta missing {}", key));
        let a = s[i..].find('[').unwrap() + i + 1;
        let b = s[a..].find(']').unwrap() + a;
        s[a..b].split(',').filter_map(|t| t.trim().parse::<f64>().ok()).collect()
    };
    let mu = grab("mu");
    let sigma = grab("sigma");
    assert_eq!(mu.len(), sigma.len(), "meta mu/sigma length mismatch");
    (mu, sigma)
}

/// Rotation from rot_P.f32 (row-major d x d): qr[i] = sum_j P[i*d+j] * q[j],
/// f64 accumulate — copied VERBATIM from glove_vibe.rs (the official-protocol
/// runner) so serve-mode answers are bit-identical to the banked ones.
/// qn2 = sequential sum of squares (same order as glove_vibe).
struct Rot {
    p: Option<Vec<f32>>, // None = identity (no rot_P.f32 in the data dir)
    d: usize,
}
impl Rot {
    fn apply(&self, q: &[f32]) -> (Vec<f64>, f64) {
        let mut qr = vec![0f64; self.d];
        match &self.p {
            Some(p) => {
                for i in 0..self.d {
                    let mut acc = 0f64;
                    for j in 0..self.d {
                        acc += p[i * self.d + j] as f64 * q[j] as f64;
                    }
                    qr[i] = acc;
                }
            }
            None => {
                for i in 0..self.d {
                    qr[i] = q[i] as f64;
                }
            }
        }
        let mut qn2 = 0f64;
        for &v in qr.iter() {
            qn2 += v * v;
        }
        (qr, qn2)
    }
}

// ---------- GENERIC-D fallback walk (runtime d; scalar; same protocol) ----------
// Used only when d != 200 (no tuned kernels). Protocol identical to
// glove2_kernel::greedy2 (greedy best-first, ef-capped results, same
// admission rule and eval counting) so any dataset gets correct answers;
// speed is NOT the point of this arm (labeled GENERIC-D in every banner).
struct DynKernel<'a> {
    codes: &'a [u8], // n * (d/4)
    dn2: &'a [f32],
    lv: Vec<f64>,  // 4 * d, lv[level*d + dim]
    lut: Vec<f64>, // d * 4, lut[dim*4 + level]
    bytes: usize,  // d / 4
    // M3 fma path (2026-12-10): dot = qconst + sum_d qs[d]*code_d, exact algebra of the
    // lut form (Z4[b] = b - 1.5) but gather-free: qs in j-plane-major [j][g] for contiguous
    // SIMD loads. Used by the AVX-512 kernel; scalar/arm path keeps the lut (bit-exact golden).
    qs: Vec<f64>,     // [j*bytes + g] = q[4g+j] * sigma[4g+j], j-plane-major, len 4*bytes_pad
    qconst: f64,      // sum_d (q*mu - 1.5*q*sigma), dim-sequential f64 sum
    bytes_pad: usize, // bytes rounded up to multiple of 8
}
impl<'a> DynKernel<'a> {
    fn new(codes: &'a [u8], dn2: &'a [f32], mu: &[f64], sigma: &[f64]) -> Self {
        let d = mu.len();
        const Z4: [f64; 4] = [-1.5, -0.5, 0.5, 1.5];
        let mut lv = vec![0f64; 4 * d];
        for l in 0..4 {
            for dd in 0..d {
                lv[l * d + dd] = mu[dd] + Z4[l] * sigma[dd];
            }
        }
        DynKernel { codes, dn2, lv, lut: vec![0f64; d * 4], bytes: d / 4, qs: Vec::new(), qconst: 0.0, bytes_pad: 0 }
    }
    fn prep(&mut self, qp: &[f64]) {
        let d = self.lv.len() / 4;
        for dd in 0..d {
            let q = qp[dd];
            for l in 0..4 {
                self.lut[dd * 4 + l] = q * self.lv[l * d + dd];
            }
        }
        // M3 fma path precompute (algebraically exact vs the lut form).
        // lv[l*d+dd] = mu + Z4[l]*sigma, Z4 = [-1.5,-0.5,0.5,1.5]
        //   => sigma = lv[1] - lv[0];  mu = lv[0] + 1.5*sigma  (exact f64 reconstruction)
        //   => q*(mu + (b-1.5)*sigma) = (q*mu - 1.5*q*sigma) + (q*sigma)*b
        // qconst accumulates the per-dim constants dim-sequentially.
        let bytes = self.bytes;
        self.bytes_pad = bytes.div_ceil(8) * 8;
        let bp = self.bytes_pad;
        let mut qs = vec![0f64; 4 * bp];
        let mut qconst = 0f64;
        for g in 0..bytes {
            for j in 0..4 {
                let dd = 4 * g + j;
                let q = qp[dd];
                let s = self.lv[d + dd] - self.lv[dd];
                let m = self.lv[dd] + 1.5 * s;
                qs[j * bp + g] = q * s;
                qconst += q * m - 1.5 * q * s;
            }
        }
        self.qs = qs;
        self.qconst = qconst;
    }
    #[inline]
    fn key_row(&self, c: &[u8], dn2v: f32, qn2: f64) -> f64 {
        let mut dot = 0.0f64;
        for j in 0..4 {
            let sh = 6 - 2 * j;
            for g in 0..self.bytes {
                let b = (c[g] >> sh) & 3;
                dot += self.lut[(4 * g + j) * 4 + b as usize];
            }
        }
        qn2 + dn2v as f64 - 2.0 * dot
    }
    #[inline]
    fn key(&self, cand: u32, qn2: f64) -> f64 {
        let c = &self.codes[cand as usize * self.bytes..cand as usize * self.bytes + self.bytes];
        self.key_row(c, self.dn2[cand as usize], qn2)
    }
}

// ---------- GENERIC-D 4-ary heaps (M3 2026-12-10, ported from glove2_kernel ADD-3) ----------
// (key,id) order is total => pop sequence is heap-shape-independent => walk
// decisions bit-identical to the std BinaryHeap pair; sift is shallower.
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

// ---------- GENERIC-D SIMD batch kernels (2026-12-10, M1 of GENERIC_SIMD_KERNEL_PLAN_20261210) ----------
// Direct port of glove2_kernel::key_batch8_{avx512,avx2} j-plane structure to runtime d.
// SAME lut layout (lut[(4g+j)*4+b]), SAME j-plane f64 accumulation order, SAME final
// formula => keys bit-identical to DynKernel::key (parity-gated vs the release_pre_simd
// golden binary). greedy_dyn walk decisions unchanged; only the eval path is batched.
#[cfg(target_arch = "x86_64")]
fn build_blk8_dyn(codes: &[u8], bytes: usize, c8: &[u32; 8], blk: &mut [u8]) {
    // blk[g*8 + t] = byte g of candidate t's code row
    for (t, &c) in c8.iter().enumerate() {
        let row = &codes[c as usize * bytes..c as usize * bytes + bytes];
        for (g, &b) in row.iter().enumerate() {
            blk[g * 8 + t] = b;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dyn_key_batch8_avx512(
    k: &DynKernel,
    cands: &[u32; 8],
    qn2: f64,
    blk: &[u8],
    bytes: usize,
    out: &mut [f64; 8],
) {
    use std::arch::x86_64::*;
    let lut = k.lut.as_ptr();
    let m3 = _mm512_set1_epi64(3);
    let mut acc = _mm512_setzero_pd();
    macro_rules! jplane {
        ($sh:literal, $j:literal) => {{
            let mut g = 0usize;
            while g < bytes {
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

// ---------- M3 AVX-512 FMA kernel (2026-12-10) ----------
// Gather-free, transpose-free, 4 independent accumulator chains.
// dot = qconst + sum_d qs[d]*code_d — exact algebra of the lut form, so keys may
// differ from the lut scalar path in the last f64 bits (documented delta,
// recall-gated: |R_new - R_golden| <= 0.001). No blk transpose, no lut gathers.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn dyn_key_fma_avx512(k: &DynKernel, cand: u32, qn2: f64) -> f64 {
    let row = k.codes.as_ptr().add(cand as usize * k.bytes);
    dyn_key_fma_avx512_row(k, row, k.dn2[cand as usize], qn2)
}

// Row-pointer form shared by greedy_dyn (CSR codes) and greedy_dyn_coloc (colocated slot).
// Identical instruction sequence & FP order => bit-identical keys regardless of where the row lives.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dyn_key_fma_avx512_row(k: &DynKernel, row: *const u8, dn2v: f32, qn2: f64) -> f64 {
    use std::arch::x86_64::*;
    let bytes = k.bytes;
    let bp = k.bytes_pad;
    let qs = k.qs.as_ptr();
    let m3 = _mm512_set1_epi64(3);
    let mut acc0 = _mm512_setzero_pd();
    let mut acc1 = _mm512_setzero_pd();
    let mut acc2 = _mm512_setzero_pd();
    let mut acc3 = _mm512_setzero_pd();
    let mut g = 0usize;
    while g + 8 <= bytes {
        let w = (row.add(g) as *const u64).read_unaligned();
        let codes = _mm512_cvtepu8_epi64(_mm_cvtsi64_si128(w as i64));
        let c0 = _mm512_and_si512(_mm512_srli_epi64(codes, 6), m3);
        let c1 = _mm512_and_si512(_mm512_srli_epi64(codes, 4), m3);
        let c2 = _mm512_and_si512(_mm512_srli_epi64(codes, 2), m3);
        let c3 = _mm512_and_si512(codes, m3);
        acc0 = _mm512_fmadd_pd(_mm512_cvtepi64_pd(c0), _mm512_loadu_pd(qs.add(0 * bp + g)), acc0);
        acc1 = _mm512_fmadd_pd(_mm512_cvtepi64_pd(c1), _mm512_loadu_pd(qs.add(1 * bp + g)), acc1);
        acc2 = _mm512_fmadd_pd(_mm512_cvtepi64_pd(c2), _mm512_loadu_pd(qs.add(2 * bp + g)), acc2);
        acc3 = _mm512_fmadd_pd(_mm512_cvtepi64_pd(c3), _mm512_loadu_pd(qs.add(3 * bp + g)), acc3);
        g += 8;
    }
    let mut tail = 0f64;
    while g < bytes {
        let byte = *row.add(g);
        for (j, sh) in [(0usize, 6u8), (1, 4), (2, 2), (3, 0)] {
            let b = ((byte >> sh) & 3) as f64;
            tail += qs.add(j * bp + g).read() * b;
        }
        g += 1;
    }
    let s = _mm512_add_pd(_mm512_add_pd(acc0, acc1), _mm512_add_pd(acc2, acc3));
    let mut a = [0f64; 8];
    _mm512_storeu_pd(a.as_mut_ptr(), s);
    let dot = a.iter().sum::<f64>() + tail + k.qconst;
    qn2 + dn2v as f64 - 2.0 * dot
}

// Coloc transpose: byte g of slot t's code lives at rowb[cbase + slot_t*slot_b + g].
#[cfg(target_arch = "x86_64")]
fn build_blk8_dyn_coloc(rowb: &[u8], cbase: usize, slots: &[u32; 8], slot_b: usize, bytes: usize, blk: &mut [u8]) {
    for (t, &sl) in slots.iter().enumerate() {
        let so = cbase + sl as usize * slot_b;
        let row = &rowb[so..so + bytes];
        for (g, &b) in row.iter().enumerate() {
            blk[g * 8 + t] = b;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dyn_key_batch8_avx2(
    k: &DynKernel,
    dn2s: &[f32; 8],
    qn2: f64,
    blk: &[u8],
    bytes: usize,
    out: &mut [f64; 8],
) {
    use std::arch::x86_64::*;
    let lut = k.lut.as_ptr();
    let m3 = _mm256_set1_epi64x(3);
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    macro_rules! jplane {
        ($sh:literal, $j:literal) => {{
            let mut g = 0usize;
            while g < bytes {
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

struct DynWalkOut {
    pool: Vec<u32>,
    pool_keys: Vec<f64>,
    evals: u64,
}

fn greedy_dyn(
    g: &Graph,
    k: &DynKernel,
    qn2: f64,
    ef: usize,
    visited: &mut Visited,
) -> DynWalkOut {
    let mut cand = Heap4Min::with_capacity(ef + 64);
    let mut res = Heap4Max::with_capacity(ef + 1);
    let ordmap = |x: f64| -> u64 {
        let b = x.to_bits();
        if (b as i64) < 0 { !b } else { b | (1u64 << 63) }
    };
    let k0 = k.key(g.medoid, qn2);
    cand.push((ordmap(k0), g.medoid));
    visited.set(g.medoid);
    let mut evals = 0u64;
    let mut fresh: Vec<u32> = Vec::with_capacity(64);
    // M1 (2026-12-10): runtime SIMD level for the generic-d eval path.
    // 2 = AVX-512, 1 = AVX2, 0 = scalar. Walk logic is IDENTICAL at every level.
    #[cfg(target_arch = "x86_64")]
    let simd: u8 = if std::arch::is_x86_feature_detected!("avx512f") {
        2
    } else if std::arch::is_x86_feature_detected!("avx2") {
        1
    } else {
        0
    };
    #[cfg(target_arch = "x86_64")]
    let mut blk = vec![0u8; k.bytes * 8];
    loop {
        if cand.is_empty() {
            break;
        }
        let (dck, c) = cand.pop();
        if res.len() >= ef && dck > res.peek().0 {
            break;
        }
        res.push((dck, c));
        if res.len() > ef {
            res.pop();
        }
        let (s, e) = (g.off[c as usize] as usize, g.off[c as usize + 1] as usize);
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
                let thr = if res.len() >= ef { res.peek().0 } else { u64::MAX };
                let mut i = 0usize;
                #[cfg(target_arch = "x86_64")]
                if simd != 0 {
                    #[cfg(target_arch = "x86_64")]
                    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                    for &nb in fresh.iter() {
                        let p = unsafe { k.codes.as_ptr().add(nb as usize * k.bytes) };
                        unsafe {
                            _mm_prefetch(p as *const i8, _MM_HINT_T0);
                            _mm_prefetch(p.add(64) as *const i8, _MM_HINT_T0);
                        }
                    }
                    let mut keys = [0f64; 8];
                    if simd == 2 {
                        // M3 FMA path: per-candidate, no transpose, no gather
                        for &nb in fresh.iter() {
                            let kn = ordmap(unsafe { dyn_key_fma_avx512(k, nb, qn2) });
                            if res.len() < ef || kn < thr {
                                cand.push((kn, nb));
                            }
                        }
                        i = fresh.len();
                    } else {
                        while i + 8 <= fresh.len() {
                            let c8: &[u32; 8] = fresh[i..i + 8].try_into().unwrap();
                            build_blk8_dyn(k.codes, k.bytes, c8, &mut blk);
                            let dn2s = [
                                k.dn2[c8[0] as usize], k.dn2[c8[1] as usize],
                                k.dn2[c8[2] as usize], k.dn2[c8[3] as usize],
                                k.dn2[c8[4] as usize], k.dn2[c8[5] as usize],
                                k.dn2[c8[6] as usize], k.dn2[c8[7] as usize],
                            ];
                            unsafe {
                                dyn_key_batch8_avx2(k, &dn2s, qn2, &blk, k.bytes, &mut keys);
                            }
                            for t in 0..8 {
                                let kn = ordmap(keys[t]);
                                if res.len() < ef || kn < thr {
                                    cand.push((kn, fresh[i + t]));
                                }
                            }
                            i += 8;
                        }
                    }
                }
                for &nb in fresh[i..].iter() {
                    let kn = ordmap(k.key(nb, qn2));
                    if res.len() < ef || kn < thr {
                        cand.push((kn, nb));
                    }
                }
            }
        }
    }
    let mut keyed: Vec<(f64, u32)> = res
        .a
        .iter()
        .map(|&(m, id)| {
            let b = if m & (1u64 << 63) != 0 { m & !(1u64 << 63) } else { !m };
            (f64::from_bits(b), id)
        })
        .collect();
    keyed.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    DynWalkOut {
        pool: keyed.iter().map(|&(_, id)| id).collect(),
        pool_keys: keyed.iter().map(|&(k, _)| k).collect(),
        evals,
    }
}

// ---------- GENERIC-D COLOC WALKER (2026-12-13, turbo for all sizes) ----------
// Per-edge target-code colocation for runtime d (any d % 4 == 0). Coloc2::parse has
// already proven every edge id matches g.to in exact CSR order and every sampled
// code/dn2 byte matches codes2bit.u8 / dec_norm2.f32. This walker mirrors greedy_dyn
// step-for-step (same Heap4 pair, same sort/dedup/visited order, same DynKernel LUT /
// AVX-512 FMA / AVX2 batch-8 math) so keys and answers are bit-identical to coloc=OFF.
const CLOC_HDR: usize = 64;

fn greedy_dyn_coloc(
    g: &Graph,
    k: &DynKernel,
    cl: &Coloc2,
    qn2: f64,
    ef: usize,
    visited: &mut Visited,
) -> DynWalkOut {
    let mut cand = Heap4Min::with_capacity(ef + 64);
    let mut res = Heap4Max::with_capacity(ef + 1);
    let ordmap = |x: f64| -> u64 {
        let b = x.to_bits();
        if (b as i64) < 0 { !b } else { b | (1u64 << 63) }
    };
    let k0 = k.key(g.medoid, qn2);
    cand.push((ordmap(k0), g.medoid));
    visited.set(g.medoid);
    let mut evals = 0u64;
    let mut fresh: Vec<(u32, u32)> = Vec::with_capacity(64); // (neighbor_id, slot_in_row)
    let bytes = k.bytes;
    let slot_b = cl.slot;
    let row_b = cl.row;
    let cbase = 4 * cl.k;
    #[cfg(target_arch = "x86_64")]
    let simd: u8 = if std::arch::is_x86_feature_detected!("avx512f") {
        2
    } else if std::arch::is_x86_feature_detected!("avx2") {
        1
    } else {
        0
    };
    #[cfg(target_arch = "x86_64")]
    let mut blk = vec![0u8; bytes * 8];
    loop {
        if cand.is_empty() {
            break;
        }
        let (dck, c) = cand.pop();
        if res.len() >= ef && dck > res.peek().0 {
            break;
        }
        res.push((dck, c));
        if res.len() > ef {
            res.pop();
        }
        let (s, e) = (g.off[c as usize] as usize, g.off[c as usize + 1] as usize);
        if e > s {
            let rb0 = CLOC_HDR + c as usize * row_b;
            let rowb = &cl.raw[rb0..rb0 + row_b];
            fresh.clear();
            for t in 0..(e - s) {
                let nb = u32::from_le_bytes(rowb[t * 4..t * 4 + 4].try_into().unwrap());
                if !visited.get(nb) {
                    fresh.push((nb, t as u32));
                }
            }
            if !fresh.is_empty() {
                fresh.sort_unstable_by_key(|&(nb, _)| nb);
                fresh.dedup_by_key(|&mut (nb, _)| nb);
                for &(nb, _) in fresh.iter() {
                    visited.set(nb);
                }
                evals += fresh.len() as u64;
                let thr = if res.len() >= ef { res.peek().0 } else { u64::MAX };
                let mut i = 0usize;
                #[cfg(target_arch = "x86_64")]
                if simd != 0 {
                    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                    // The whole expansion is one sequential span — stride hints every 256B.
                    let nbytes = cbase + (e - s) * slot_b;
                    let mut o = 0usize;
                    while o < nbytes {
                        let p = unsafe { rowb.as_ptr().add(o) };
                        unsafe { _mm_prefetch(p as *const i8, _MM_HINT_T0); }
                        o += 256;
                    }
                    let mut keys = [0f64; 8];
                    if simd == 2 {
                        // M3 FMA path: per-candidate straight from the colocated slot.
                        for &(nb, sl) in fresh.iter() {
                            let so = cbase + sl as usize * slot_b;
                            let dn2v = f32::from_le_bytes(rowb[so + bytes..so + slot_b].try_into().unwrap());
                            let rowp = unsafe { rowb.as_ptr().add(so) };
                            let kn = ordmap(unsafe { dyn_key_fma_avx512_row(k, rowp, dn2v, qn2) });
                            if res.len() < ef || kn < thr {
                                cand.push((kn, nb));
                            }
                        }
                        i = fresh.len();
                    } else {
                        let mut slots = [0u32; 8];
                        let mut dn2s = [0f32; 8];
                        while i + 8 <= fresh.len() {
                            for t in 0..8 {
                                let sl = fresh[i + t].1;
                                slots[t] = sl;
                                let so = cbase + sl as usize * slot_b;
                                dn2s[t] = f32::from_le_bytes(rowb[so + bytes..so + slot_b].try_into().unwrap());
                            }
                            build_blk8_dyn_coloc(rowb, cbase, &slots, slot_b, bytes, &mut blk);
                            unsafe {
                                dyn_key_batch8_avx2(k, &dn2s, qn2, &blk, bytes, &mut keys);
                            }
                            for t in 0..8 {
                                let kn = ordmap(keys[t]);
                                if res.len() < ef || kn < thr {
                                    cand.push((kn, fresh[i + t].0));
                                }
                            }
                            i += 8;
                        }
                    }
                }
                for &(nb, sl) in fresh[i..].iter() {
                    let so = cbase + sl as usize * slot_b;
                    let dn2v = f32::from_le_bytes(rowb[so + bytes..so + slot_b].try_into().unwrap());
                    let kn = ordmap(k.key_row(&rowb[so..so + bytes], dn2v, qn2));
                    if res.len() < ef || kn < thr {
                        cand.push((kn, nb));
                    }
                }
            }
        }
    }
    let mut keyed: Vec<(f64, u32)> = res
        .a
        .iter()
        .map(|&(m, id)| {
            let b = if m & (1u64 << 63) != 0 { m & !(1u64 << 63) } else { !m };
            (f64::from_bits(b), id)
        })
        .collect();
    keyed.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    DynWalkOut {
        pool: keyed.iter().map(|&(_, id)| id).collect(),
        pool_keys: keyed.iter().map(|&(k, _)| k).collect(),
        evals,
    }
}

// ---------- shared loading ----------
struct Engine {
    g: Graph,
    codes: Vec<u8>,
    dn2: Vec<f32>,
    mu: Vec<f64>,
    sigma: Vec<f64>,
    rot: Rot,
    d: usize,
    coloc: Option<Coloc2>,
}

fn load_engine(d: &str) -> Engine {
    let g = {
        let graw = fs::read(format!("{}/graph.ypfl", d)).expect("read graph.ypfl");
        load_graph(&graw).expect("parse graph")
    };
    let codes = fs::read(format!("{}/codes2bit.u8", d)).expect("read codes2bit.u8");
    let dn2 = read_f32_file(&format!("{}/dec_norm2.f32", d));
    let (mu, sigma) = parse_meta_dyn(&format!("{}/est_meta.json", d));
    let dim = mu.len();
    assert_eq!(dim % 4, 0, "d must be a multiple of 4 (2-bit codec)");
    assert_eq!(codes.len(), g.n * (dim / 4), "codes size != n * d/4");
    assert_eq!(dn2.len(), g.n, "dn2 size != n");
    let rot = {
        let p = format!("{}/rot_P.f32", d);
        if std::path::Path::new(&p).exists() {
            let pm = read_f32_file(&p);
            assert_eq!(pm.len(), dim * dim, "rot_P size != d*d");
            Rot { p: Some(pm), d: dim }
        } else {
            eprintln!("[glove_engine] no rot_P.f32 — identity rotation");
            Rot { p: None, d: dim }
        }
    };
    let coloc = std::env::var("GLOVE_COLOC").ok().map(|p| {
        let raw = fs::read(&p).expect("GLOVE_COLOC read");
        let c = Coloc2::parse(raw, &g, &codes, &dn2).unwrap_or_else(|e| {
            eprintln!("=== GLOVE_COLOC TRIPWIRE FAIL: {e} ===");
            std::process::exit(2);
        });
        advise_huge(&c.raw);
        eprintln!("[glove_engine] COLOC ARMED: {} ({}MB, k={}, tripwire PASSED)", p, c.raw.len() >> 20, c.k);
        c
    });
    advise_huge(&codes);
    advise_huge(&dn2);
    eprintln!(
        "[glove_engine] loaded: n={} d={} edges={} medoid={} (runtime N/D from data files)",
        g.n,
        dim,
        g.to.len(),
        g.medoid
    );
    Engine { g, codes, dn2, mu, sigma, rot, d: dim, coloc }
}

// ---------- bench mode (glove_serve-compatible; the parity instrument) ----------
fn bench(ef: usize, nq_req: usize, passes: usize, d: &str) {
    let hp = std::env::var("GLOVE_NO_HP").map(|v| v != "1").unwrap_or(true);
    let pf = std::env::var("GLOVE_NO_PF").map(|v| v != "1").unwrap_or(true);
    set_hugepages(hp);
    let row64 = std::env::var("GLOVE_ROW64").map(|v| v == "1").unwrap_or(false);
    let heap4 = std::env::var("GLOVE_HEAP4").map(|v| v == "1").unwrap_or(false);
    let kern: Kern = select_kern();
    let e = load_engine(d);
    let fast = e.d == DQ;
    eprintln!(
        "[glove_engine] bench ef={} nq={} passes={} kernel={} hp={} pf={} row64={} heap4={} coloc={} path={}",
        ef, nq_req, passes, kern.name(), hp, pf, row64, heap4,
        e.coloc.is_some(),
        if fast { "d200-tuned" } else { "GENERIC-D" }
    );

    // queries: prefer the precomputed rotated pair (bit-identical parity
    // path); else rotate raw queries on the fly.
    let rotq_path = format!("{}/rot_queries.f64.bin", d);
    let rotqn2_path = format!("{}/rot_qn2.f64.bin", d);
    let (queries, qn2s): (Vec<Vec<f64>>, Vec<f64>) = if std::path::Path::new(&rotq_path).exists() {
        let qraw = fs::read(&rotq_path).expect("rot queries");
        let qn2raw = fs::read(&rotqn2_path).expect("rot qn2");
        let nq_total = qraw.len() / (e.d * 8);
        eprintln!("[glove_engine] using PRECOMPUTED rotated queries ({} total)", nq_total);
        let qs = (0..nq_total)
            .map(|qi| {
                (0..e.d)
                    .map(|j| f64::from_le_bytes(qraw[(qi * e.d + j) * 8..(qi * e.d + j) * 8 + 8].try_into().unwrap()))
                    .collect()
            })
            .collect();
        let ns = (0..nq_total)
            .map(|qi| f64::from_le_bytes(qn2raw[qi * 8..qi * 8 + 8].try_into().unwrap()))
            .collect();
        (qs, ns)
    } else {
        let qraw = read_f32_file(&format!("{}/queries.f32", d));
        let nq_total = qraw.len() / e.d;
        eprintln!("[glove_engine] rotating {} raw queries on the fly", nq_total);
        let mut qs = Vec::with_capacity(nq_total);
        let mut ns = Vec::with_capacity(nq_total);
        for qi in 0..nq_total {
            let (qr, qn2) = e.rot.apply(&qraw[qi * e.d..(qi + 1) * e.d]);
            qs.push(qr);
            ns.push(qn2);
        }
        (qs, ns)
    };
    let gtraw = fs::read(format!("{}/gt100.u32", d)).expect("gt100");
    let nq = nq_req.min(queries.len());

    // kernels (d==200 fast path mirrors glove_serve exactly)
    let codes64: Option<Vec<u8>> = if fast && row64 && e.coloc.is_none() {
        let mut v = vec![0u8; e.g.n * 64];
        for i in 0..e.g.n {
            v[i * 64..i * 64 + BYTES2].copy_from_slice(&e.codes[i * BYTES2..(i + 1) * BYTES2]);
            v[i * 64 + BYTES2..i * 64 + BYTES2 + 4].copy_from_slice(&e.dn2[i].to_le_bytes());
        }
        advise_huge(&v);
        Some(v)
    } else {
        None
    };
    let mut k2 = if fast && codes64.is_none() {
        Some(Kernel2::<BYTES2, false>::new(&e.codes, &e.dn2, build_lv2(&e.mu, &e.sigma)))
    } else {
        None
    };
    let mut k2p = codes64
        .as_ref()
        .map(|c| Kernel2::<64, true>::new(c, &e.dn2, build_lv2(&e.mu, &e.sigma)));
    let mut kdyn = if !fast {
        Some(DynKernel::new(&e.codes, &e.dn2, &e.mu, &e.sigma))
    } else {
        None
    };
    let mut visited = Visited::new(e.g.n);

    let mut ans_fnv: u64 = FNV_OFF;
    let (mut wall_meas, mut evals_meas, mut rec_meas, mut n_meas) = (0.0f64, 0u64, 0.0f64, 0usize);
    for pass in 1..=passes {
        let measured = passes >= 2 && pass > 1;
        let t0 = Instant::now();
        let (mut rec_sum, mut evals_sum) = (0.0f64, 0u64);
        for qi in 0..nq {
            let qp = &queries[qi];
            let qn2 = qn2s[qi];
            let (pool, pool_keys_unused, ev): (Vec<u32>, Vec<f64>, u64) = if !fast {
                let k = kdyn.as_mut().unwrap();
                k.prep(qp);
                visited.clear();
                let w = if let Some(cl) = e.coloc.as_ref() {
                    greedy_dyn_coloc(&e.g, k, cl, qn2, ef, &mut visited)
                } else {
                    greedy_dyn(&e.g, k, qn2, ef, &mut visited)
                };
                (w.pool, w.pool_keys, w.evals)
            } else if let Some(cl) = e.coloc.as_ref() {
                let k = k2.as_mut().unwrap();
                k.prep(qp);
                visited.clear();
                let w = if heap4 {
                    greedy2c_h4(&e.g, k, cl, qn2, ef, &mut visited, kern, pf)
                } else {
                    greedy2c(&e.g, k, cl, qn2, ef, &mut visited, kern, pf)
                };
                (w.pool, w.pool_keys, w.evals)
            } else if let Some(k) = k2.as_mut() {
                k.prep(qp);
                visited.clear();
                let w = if heap4 {
                    greedy2_h4(&e.g, k, qn2, ef, &mut visited, kern, pf)
                } else {
                    greedy2(&e.g, k, qn2, ef, &mut visited, kern, pf)
                };
                (w.pool, w.pool_keys, w.evals)
            } else {
                let k = k2p.as_mut().unwrap();
                k.prep(qp);
                visited.clear();
                let w = if heap4 {
                    greedy2_h4(&e.g, k, qn2, ef, &mut visited, kern, pf)
                } else {
                    greedy2(&e.g, k, qn2, ef, &mut visited, kern, pf)
                };
                (w.pool, w.pool_keys, w.evals)
            };
            let _ = pool_keys_unused;
            let gt: Vec<u32> = (0..100)
                .map(|j| u32::from_le_bytes(gtraw[(qi * 100 + j) * 4..(qi * 100 + j) * 4 + 4].try_into().unwrap()))
                .collect();
            let hits = pool.iter().filter(|id| gt.contains(id)).count();
            rec_sum += hits as f64 / 100.0;
            evals_sum += ev;
            {
                let mut ids = pool.clone();
                ids.sort_unstable();
                for &id in ids.iter() {
                    ans_fnv ^= id as u64;
                    ans_fnv = ans_fnv.wrapping_mul(FNV_PRIME);
                }
                ans_fnv ^= ev;
                ans_fnv = ans_fnv.wrapping_mul(FNV_PRIME);
                ans_fnv ^= hits as u64;
                ans_fnv = ans_fnv.wrapping_mul(FNV_PRIME);
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        if measured {
            wall_meas += dt;
            evals_meas += evals_sum;
            rec_meas += rec_sum;
            n_meas += 1;
            println!(
                "[glove_engine] pass {}/{}: R@100={:.5} evals={:.0} ({:.1}s)",
                pass, passes, rec_sum / nq as f64, evals_sum as f64 / nq as f64, dt
            );
        } else {
            println!("[glove_engine] pass {}/{} WARM: {}q in {:.1}s (excluded)", pass, passes, nq, dt);
        }
    }
    println!("[glove_engine] answer-fnv={:016x} (FNV-1a over sorted pool ids + evals + hits, all passes)", ans_fnv);
    if n_meas > 0 {
        let qps = (nq * n_meas) as f64 / wall_meas;
        let ns_per_eval = wall_meas * 1e9 / evals_meas as f64;
        println!(
            "[glove_engine] STEADY ef={}: qps={:.1} ns/eval={:.1} R@100={:.5} evals={:.0} (passes 2..{}, nq={}, 1 thread)",
            ef, qps, ns_per_eval, rec_meas / (nq * n_meas) as f64,
            evals_meas as f64 / (nq * n_meas) as f64, passes, nq
        );
    }
}

// ---------- shared walker (2026-12-09 socket refactor) ----------
// The walk code inside Walker::query is VERBATIM from the old serve() loop —
// same rotate, same 4-arm kernel dispatch, same rerank answer, same padding.
// Walker owns ALL mutable per-query state, so a single worker thread running
// query() is the only safe (and only needed — single-core design) executor.
// Engine/codes64 are Box::leak'd to 'static so kernels can live in the struct.
struct Walker {
    ef: usize,
    k_out: usize,
    evlog: bool,
    kern: Kern,
    heap4: bool,
    pf: bool,
    e: &'static Engine,
    fast: bool,
    payload: Option<memmap2::Mmap>,
    codes64: Option<&'static [u8]>,
    k2: Option<Kernel2<'static, BYTES2, false>>,
    k2p: Option<Kernel2<'static, 64, true>>,
    kdyn: Option<DynKernel<'static>>,
    visited: Visited,
}

impl Walker {
    fn new(d: &str) -> Walker {
        let hp = std::env::var("GLOVE_NO_HP").map(|v| v != "1").unwrap_or(true);
        let pf = std::env::var("GLOVE_NO_PF").map(|v| v != "1").unwrap_or(true);
        set_hugepages(hp);
        let ef: usize = std::env::var("EF").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
        let k_out: usize = std::env::var("K_OUT").ok().and_then(|v| v.parse().ok()).unwrap_or(100);
        let rerank = std::env::var("RERANK").ok().as_deref() == Some("1");
        let evlog = std::env::var("GLOVE_EVLOG").ok().as_deref() == Some("1");
        let row64 = std::env::var("GLOVE_ROW64").map(|v| v == "1").unwrap_or(false);
        let heap4 = std::env::var("GLOVE_HEAP4").map(|v| v == "1").unwrap_or(false);
        let kern: Kern = select_kern();
        let e: &'static Engine = Box::leak(Box::new(load_engine(d)));
        let fast = e.d == DQ;
        // rerank payload: mmap (the exact f32 basis; raw space = normalized train)
        let payload: Option<memmap2::Mmap> = if rerank {
            let f = fs::File::open(format!("{}/payload.f32", d)).expect("payload.f32 (RERANK=1 needs it)");
            let m = unsafe { memmap2::Mmap::map(&f).expect("mmap payload") };
            assert_eq!(m.len(), e.g.n * e.d * 4, "payload size != n*d*4");
            Some(m)
        } else {
            None
        };
        let codes64: Option<&'static [u8]> = if fast && row64 && e.coloc.is_none() {
            let mut v = vec![0u8; e.g.n * 64];
            for i in 0..e.g.n {
                v[i * 64..i * 64 + BYTES2].copy_from_slice(&e.codes[i * BYTES2..(i + 1) * BYTES2]);
                v[i * 64 + BYTES2..i * 64 + BYTES2 + 4].copy_from_slice(&e.dn2[i].to_le_bytes());
            }
            advise_huge(&v);
            Some(Box::leak(Box::new(v)))
        } else {
            None
        };
        let k2 = if fast && codes64.is_none() {
            Some(Kernel2::<BYTES2, false>::new(&e.codes, &e.dn2, build_lv2(&e.mu, &e.sigma)))
        } else {
            None
        };
        let k2p = codes64.map(|c| Kernel2::<64, true>::new(c, &e.dn2, build_lv2(&e.mu, &e.sigma)));
        let kdyn = if !fast {
            Some(DynKernel::new(&e.codes, &e.dn2, &e.mu, &e.sigma))
        } else {
            None
        };
        let visited = Visited::new(e.g.n);
        Walker { ef, k_out, evlog, kern, heap4, pf, e, fast, payload, codes64, k2, k2p, kdyn, visited }
    }

    fn dim(&self) -> usize {
        self.e.d
    }

    /// one raw f32 query in, exactly k_out ids out (u32::MAX padding).
    /// VERBATIM walk from the 2026-12-02 serve protocol (byte-identical answers).
    fn query(&mut self, rq: &[f32]) -> Vec<u32> {
        let (ef, k_out, evlog, kern, heap4, pf) =
            (self.ef, self.k_out, self.evlog, self.kern, self.heap4, self.pf);
        let e = self.e;
        // rotate + prep + walk (rotate VERBATIM glove_vibe — bit-identical keys)
        let (qr, qn2) = e.rot.apply(rq);
        let (pool, pool_keys, ev): (Vec<u32>, Vec<f64>, u64) = if !self.fast {
            let k = self.kdyn.as_mut().unwrap();
            k.prep(&qr);
            self.visited.clear();
            let w = if let Some(cl) = e.coloc.as_ref() {
                greedy_dyn_coloc(&e.g, k, cl, qn2, ef, &mut self.visited)
            } else {
                greedy_dyn(&e.g, k, qn2, ef, &mut self.visited)
            };
            (w.pool, w.pool_keys, w.evals)
        } else if let Some(cl) = e.coloc.as_ref() {
            let k = self.k2.as_mut().unwrap();
            k.prep(&qr);
            self.visited.clear();
            let w = if heap4 {
                greedy2c_h4(&e.g, k, cl, qn2, ef, &mut self.visited, kern, pf)
            } else {
                greedy2c(&e.g, k, cl, qn2, ef, &mut self.visited, kern, pf)
            };
            (w.pool, w.pool_keys, w.evals)
        } else if let Some(k) = self.k2.as_mut() {
            k.prep(&qr);
            self.visited.clear();
            let w = if heap4 {
                greedy2_h4(&e.g, k, qn2, ef, &mut self.visited, kern, pf)
            } else {
                greedy2(&e.g, k, qn2, ef, &mut self.visited, kern, pf)
            };
            (w.pool, w.pool_keys, w.evals)
        } else {
            let k = self.k2p.as_mut().unwrap();
            k.prep(&qr);
            self.visited.clear();
            let w = if heap4 {
                greedy2_h4(&e.g, k, qn2, ef, &mut self.visited, kern, pf)
            } else {
                greedy2(&e.g, k, qn2, ef, &mut self.visited, kern, pf)
            };
            (w.pool, w.pool_keys, w.evals)
        };
        if evlog {
            eprintln!("EV {}", ev);
        }
        // answer: exact-f32-reranked top-K (RERANK=1, the official basis) or
        // est-key top-K (informational only — fails the floor, see council).
        let mut ids: Vec<u32> = if let Some(pl) = self.payload.as_ref() {
            let mut scored: Vec<(f32, u32)> = Vec::with_capacity(pool.len());
            for &id in pool.iter() {
                let base = id as usize * e.d * 4;
                // SAFETY: mmap len asserted == n*d*4, id < n (walk invariant);
                // rows 4B-aligned (d*4 stride), file is f32 LE on an LE host.
                let row: &[f32] = unsafe {
                    std::slice::from_raw_parts(pl.as_ptr().add(base) as *const f32, e.d)
                };
                let mut s = 0f32;
                for j in 0..e.d {
                    let df = row[j] - rq[j];
                    s += df * df;
                }
                scored.push((s, id));
            }
            let take = k_out.min(scored.len());
            let mut idx: Vec<usize> = (0..scored.len()).collect();
            idx.select_nth_unstable_by(take - 1, |&a, &b| scored[a].0.total_cmp(&scored[b].0));
            idx.truncate(take);
            idx.iter().map(|&i| scored[i].1).collect()
        } else {
            let take = k_out.min(pool.len());
            let mut idx: Vec<usize> = (0..pool.len()).collect();
            idx.select_nth_unstable_by(take - 1, |&a, &b| pool_keys[a].total_cmp(&pool_keys[b]));
            idx.truncate(take);
            idx.iter().map(|&i| pool[i]).collect()
        };
        // frame guarantee: always exactly K_OUT ids on the pipe (pad u32::MAX)
        while ids.len() < k_out {
            ids.push(u32::MAX);
        }
        ids
    }
}

// ---------- serve mode (crown serve protocol; VIBE prepared-query hooks) ----------
// Subcommands:
//   serve [data_dir]        — stdin/stdout pipe protocol (UNCHANGED protocol).
//   serve-socket [data_dir] — one engine process, many local clients over a
//     unix socket (GLOVE_SOCK, default /tmp/glove_engine.sock). Conn threads
//     queue raw queries; ONE worker thread runs Walker::query (the kernel
//     state is per-query mutable, and the engine is single-core by design —
//     queueing is the honest concurrency semantics). GLOVE_IDLE_EXIT secs of
//     empty queue => clean exit (default 900) so stale servers self-reap.
//     Born 2026-12-09 as the VectorDBBench OOM fix: N worker processes used
//     to spawn N full engine copies (N x 3.1GB > 32GB RAM -> OOM kills).
fn serve(d: &str) {
    use std::io::{Read, Write};
    let mut w = Walker::new(d);
    eprintln!(
        "[glove_engine] serve: ready (ef={}, k={}, rerank={}, d={}, path={}, arms: row64={} heap4={} coloc={})",
        w.ef, w.k_out, w.payload.is_some(), w.e.d,
        if w.fast { "d200-tuned" } else { "GENERIC-D" },
        w.codes64.is_some(), w.heap4, w.e.coloc.is_some()
    );
    let sin_h = std::io::stdin();
    let mut sin = sin_h.lock();
    let sout_h = std::io::stdout();
    let mut sout = std::io::BufWriter::new(sout_h.lock());
    let mut buf = vec![0u8; w.dim() * 4];
    loop {
        if sin.read_exact(&mut buf).is_err() {
            break;
        }
        let rq: Vec<f32> = buf.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let ids = w.query(&rq);
        for &v in ids.iter().take(w.k_out) {
            sout.write_all(&v.to_le_bytes()).unwrap();
        }
        sout.flush().unwrap();
    }
    eprintln!("[glove_engine] serve: stdin EOF — clean exit");
}

// ---------- serve-socket mode (many clients, one engine; 2026-12-09) ----------
type SockQ = std::sync::Arc<(
    std::sync::Mutex<SockQueue>,
    std::sync::Condvar,
)>;

struct SockQueue {
    inner: std::collections::VecDeque<(Vec<f32>, std::sync::mpsc::Sender<Vec<u32>>)>,
    last_work: std::time::Instant,
}

fn sock_conn(mut s: std::os::unix::net::UnixStream, q: SockQ, dim: usize, k_out: usize) {
    use std::io::{Read, Write};
    let mut buf = vec![0u8; dim * 4];
    loop {
        if s.read_exact(&mut buf).is_err() {
            break; // client gone
        }
        let rq: Vec<f32> = buf.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let (tx, rx) = std::sync::mpsc::channel::<Vec<u32>>();
        {
            let mut g = q.0.lock().unwrap();
            g.inner.push_back((rq, tx));
            q.1.notify_one();
        }
        match rx.recv() {
            Ok(ids) => {
                let mut out = Vec::with_capacity(k_out * 4);
                for &v in ids.iter().take(k_out) {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                if s.write_all(&out).is_err() {
                    break;
                }
                let _ = s.flush();
            }
            Err(_) => break, // worker gone (idle exit) — client reconnects
        }
    }
}

fn serve_socket(d: &str) {
    use std::io::Read;
    let sock_path = std::env::var("GLOVE_SOCK").unwrap_or_else(|_| "/tmp/glove_engine.sock".to_string());
    let idle_exit: u64 = std::env::var("GLOVE_IDLE_EXIT").ok().and_then(|v| v.parse().ok()).unwrap_or(900);
    let w = Walker::new(d); // load engine FIRST; socket appears only when ready
    let dim = w.dim();
    let k_out = w.k_out;
    let _ = std::fs::remove_file(&sock_path); // stale socket from a dead server
    let listener = std::os::unix::net::UnixListener::bind(&sock_path)
        .unwrap_or_else(|e| panic!("bind {}: {e}", sock_path));
    eprintln!(
        "[glove_engine] serve-socket: ready (sock={}, pid={}, ef={}, k={}, d={}, idle_exit={}s)",
        sock_path, std::process::id(), w.ef, k_out, dim, idle_exit
    );
    let q: SockQ = std::sync::Arc::new((
        std::sync::Mutex::new(SockQueue { inner: std::collections::VecDeque::new(), last_work: std::time::Instant::now() }),
        std::sync::Condvar::new(),
    ));
    // the ONE worker (single-core engine: queries run serially, honestly)
    {
        let q = q.clone();
        std::thread::spawn(move || {
            let (m, cv) = &*q;
            let mut w = w;
            loop {
                let mut g = m.lock().unwrap();
                loop {
                    if let Some((rq, tx)) = g.inner.pop_front() {
                        g.last_work = std::time::Instant::now();
                        drop(g);
                        let ids = w.query(&rq);
                        let _ = tx.send(ids); // client may be gone — fine
                        g = m.lock().unwrap();
                        continue;
                    }
                    let (guard, _) = cv
                        .wait_timeout(g, std::time::Duration::from_secs(5))
                        .unwrap();
                    g = guard;
                    if g.inner.is_empty() && g.last_work.elapsed().as_secs() >= idle_exit {
                        eprintln!("[glove_engine] serve-socket: idle {}s — clean exit", idle_exit);
                        std::process::exit(0);
                    }
                }
            }
        });
    }
    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                let q = q.clone();
                std::thread::spawn(move || sock_conn(s, q, dim, k_out));
            }
            Err(_) => break,
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: {} <bench|serve|serve-socket> ...  (see file header)", a[0]);
        std::process::exit(2);
    }
    match a[1].as_str() {
        "bench" => {
            let ef: usize = a.get(2).expect("ef").parse().expect("ef");
            let nq: usize = a.get(3).expect("nq").parse().expect("nq");
            let passes: usize = a.get(4).expect("passes").parse().expect("passes");
            let d = a.get(5).map(|s| s.as_str()).unwrap_or("/data/glove_probe/vibe_data");
            bench(ef, nq, passes, d);
        }
        "serve" => {
            let d = a.get(2).map(|s| s.as_str()).unwrap_or("/data/glove_probe/vibe_data");
            serve(d);
        }
        "serve-socket" => {
            let d = a.get(2).map(|s| s.as_str()).unwrap_or("/data/glove_probe/vibe_data");
            serve_socket(d);
        }
        other => {
            eprintln!("unknown subcommand {:?} (bench|serve|serve-socket)", other);
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coloc_key_parity_runtime_d() {
        // Covers d=200 (50B), d=196 (49B — exercises 1-byte FMA tail), d=384 (96B), d=768 (192B).
        for &d in &[200usize, 196, 384, 768] {
            let bytes = d / 4;
            let slot_b = bytes + 4;
            let kmax = 13usize;
            let n = 64usize;
            let mut state = 0x1234_5678_9abc_def0u64;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let mut codes = vec![0u8; n * bytes];
            let mut dn2 = vec![0f32; n];
            for b in codes.iter_mut() {
                *b = (next() & 0xff) as u8;
            }
            for v in dn2.iter_mut() {
                *v = ((next() % 1000) as f32) / 1000.0;
            }
            let mu = vec![0.01f64; d];
            let sigma = vec![0.02f64; d];
            let mut k = DynKernel::new(&codes, &dn2, &mu, &sigma);
            let qp: Vec<f64> = (0..d).map(|i| (i as f64) * 0.001 - 0.1).collect();
            k.prep(&qp);
            let qn2 = 0.37f64;

            let mut rowb = vec![0u8; 4 * kmax + kmax * slot_b];
            for t in 0..kmax {
                let cand = (next() as usize % n) as u32;
                rowb[t * 4..t * 4 + 4].copy_from_slice(&cand.to_le_bytes());
                let so = 4 * kmax + t * slot_b;
                rowb[so..so + bytes].copy_from_slice(&codes[cand as usize * bytes..(cand as usize + 1) * bytes]);
                rowb[so + bytes..so + slot_b].copy_from_slice(&dn2[cand as usize].to_le_bytes());
            }
            let mut slots = [0u32; 8];
            let mut dn2s = [0f32; 8];
            let mut cands = [0u32; 8];
            for t in 0..8 {
                let sl = t % kmax;
                slots[t] = sl as u32;
                cands[t] = u32::from_le_bytes(rowb[sl * 4..sl * 4 + 4].try_into().unwrap());
                let so = 4 * kmax + sl * slot_b;
                dn2s[t] = f32::from_le_bytes(rowb[so + bytes..so + slot_b].try_into().unwrap());
            }

            // 1) Scalar LUT row vs CSR key — exact bit equality
            for t in 0..kmax {
                let cand = u32::from_le_bytes(rowb[t * 4..t * 4 + 4].try_into().unwrap());
                let so = 4 * kmax + t * slot_b;
                let dn2v = f32::from_le_bytes(rowb[so + bytes..so + slot_b].try_into().unwrap());
                let a = k.key(cand, qn2);
                let b = k.key_row(&rowb[so..so + bytes], dn2v, qn2);
                assert_eq!(a.to_bits(), b.to_bits(), "scalar LUT mismatch d={d} t={t}");
            }

            // 2) AVX2 batch-8 coloc vs CSR scalar — exact bit equality
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                let mut blk = vec![0u8; bytes * 8];
                build_blk8_dyn_coloc(&rowb, 4 * kmax, &slots, slot_b, bytes, &mut blk);
                let mut out = [0f64; 8];
                unsafe { dyn_key_batch8_avx2(&k, &dn2s, qn2, &blk, bytes, &mut out); }
                for t in 0..8 {
                    let want = k.key(cands[t], qn2);
                    assert_eq!(want.to_bits(), out[t].to_bits(), "avx2 mismatch d={d} t={t}");
                }
            }

            // 3) AVX-512 FMA coloc row vs CSR FMA — exact bit equality
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx512f") {
                for t in 0..kmax {
                    let cand = u32::from_le_bytes(rowb[t * 4..t * 4 + 4].try_into().unwrap());
                    let so = 4 * kmax + t * slot_b;
                    let dn2v = f32::from_le_bytes(rowb[so + bytes..so + slot_b].try_into().unwrap());
                    let rowp = unsafe { rowb.as_ptr().add(so) };
                    let a = unsafe { dyn_key_fma_avx512(&k, cand, qn2) };
                    let b = unsafe { dyn_key_fma_avx512_row(&k, rowp, dn2v, qn2) };
                    assert_eq!(a.to_bits(), b.to_bits(), "avx512 fma mismatch d={d} t={t}");
                }
            }
        }
    }
}
