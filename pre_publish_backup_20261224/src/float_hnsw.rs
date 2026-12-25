// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer

use std::collections::BinaryHeap;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// P39 measurement-only hop counters (env YP_COUNT_HOPS=1). Zero behavioral
/// effect when disabled: one relaxed atomic load per popped node.
pub static HOPS: AtomicU64 = AtomicU64::new(0);
pub static EDGE_HOPS: AtomicU64 = AtomicU64::new(0);

static HOPS_ON: OnceLock<bool> = OnceLock::new();

#[inline(always)]
fn hops_enabled() -> bool {
    *HOPS_ON.get_or_init(|| std::env::var("YP_COUNT_HOPS").map(|v| v == "1").unwrap_or(false))
}

/// P40: pruned-edge counter for the NGT-QG triangle-bound edge pruning
/// (env YP_PRUNE=1). Measurement-only: incremented only when pruning is
/// active, so zero effect (not even a read) when the env gate is unset.
pub static PRUNED_EDGES: AtomicU64 = AtomicU64::new(0);

static PRUNE_ON: OnceLock<bool> = OnceLock::new();

/// Council fix 4: one-shot loud-warning latch (YP_PRUNE=1 without a v5
/// edge-byte section).
static PRUNE_WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline(always)]
fn prune_enabled() -> bool {
    *PRUNE_ON.get_or_init(|| std::env::var("YP_PRUNE").map(|v| v == "1").unwrap_or(false))
}

/// P39/P40: reset the counters.
pub fn reset_hop_stats() {
    HOPS.store(0, Ordering::Relaxed);
    EDGE_HOPS.store(0, Ordering::Relaxed);
    PRUNED_EDGES.store(0, Ordering::Relaxed);
}

/// P39/P40: read the counters without resetting. Third element = pruned
/// edges skipped by the P40 triangle bound (0 unless YP_PRUNE=1).
pub fn read_hop_stats() -> (u64, u64, u64) {
    (HOPS.load(Ordering::Relaxed), EDGE_HOPS.load(Ordering::Relaxed),
     PRUNED_EDGES.load(Ordering::Relaxed))
}
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;

thread_local! {
    /// P38: decode scratch for fp16 navigation (one live vec_of at a time —
    /// the walk's usage pattern guarantees this: greedy carries its current
    /// distance as f32 (P32) and every distance call uses exactly one vec_of).
    static F16_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    /// P29: epoch-stamped visited scratch replacing the per-query SipHash
    /// HashSet. stamps[i] == gen means node i was visited THIS query. Grown to
    /// N on demand (reset on growth); the u32 generation wraps at ~4B queries
    /// per thread, at which point the stamp array is zeroed and generation
    /// restarts at 1 (a full re-zero is O(N) once per 4B queries — negligible,
    /// and correctness never depends on the wrap point).
    static VISITED_SCRATCH: RefCell<(Vec<u32>, u32)> = const { RefCell::new((Vec::new(), 0)) };
}

/// Run `f` with the thread-local visited array and this query's generation.
fn with_visited<T>(n: usize, f: impl FnOnce(&mut [u32], u32) -> T) -> T {
    VISITED_SCRATCH.with(|cell| {
        let mut b = cell.borrow_mut();
        if b.0.len() < n {
            b.0.clear();
            b.0.resize(n, 0);
            b.1 = 0;
        }
        b.1 = b.1.wrapping_add(1);
        if b.1 == 0 {
            b.0.fill(0);
            b.1 = 1;
        }
        let gen = b.1;
        f(&mut b.0, gen)
    })
}

/// P38: f32 -> fp16 bits (round-to-nearest-even), dependency-free.
#[inline(always)]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let mut exp = ((x >> 23) & 0xff) as i32;
    let mant = x & 0x007f_ffff;
    exp = exp - 127 + 15;
    if exp >= 0x1f {
        return sign | 0x7c00;                    // inf/overflow
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;                          // underflow to zero
        }
        let m = mant | 0x0080_0000;               // subnormal
        let shift = (14 - exp) as u32;            // 14..=24
        let m16 = (m >> shift) as u16;
        let round = ((m >> (shift - 1)) & 1) as u16;
        return sign | (m16 + round);
    }
    // P38 fix: RNE with exponent carry. dropped = guard(1) + sticky(12);
    // round up if >half, or exactly half with odd lsb (ties-to-even). The
    // mantissa increment may carry into the exponent — handled additively.
    let dropped = mant & 0x1fff;
    let m16 = mant >> 13;
    let round_up = (dropped > 0x1000) || (dropped == 0x1000 && (m16 & 1) == 1);
    let mant_out = m16 + round_up as u32;
    let exp_out = exp + ((mant_out >> 10) as i32);   // carry into exponent
    if exp_out >= 0x1f {
        return sign | 0x7c00;
    }
    sign | (((exp_out as u16) << 10) | ((mant_out & 0x3ff) as u16))
}

/// P38: decode one row of fp16 (u16, half-precision) into f32.
#[inline(always)]
unsafe fn decode_f16_row(src: *const u16, dst: *mut f32, d: usize) {
    // P39: rustc 1.89 marks NEON f16 intrinsics (vcvt_f32_f16) unstable
    // (stdarch_neon_f16) AND the generic aarch64-apple-darwin target has no
    // fp16 feature — soft-float libcalls measured 4x slow. Use the add-rebias
    // bit trick instead: (h&0x7fff)<<13 aligns f16 [exp|mant] into f32
    // [exp|mant] exactly; adding (112<<23) rebias by 2^112 handles normals.
    // Subnormals (f16 exp==0) select rebias 103<<23: the implicit-leading-1
    // error is a constant 2^-24 (6e-8 absolute) — negligible. inf/nan are
    // absent from payloads. Pure shifts/adds/selects — auto-vectorizes.
    unsafe {
        for i in 0..d {
            let h = *src.add(i) as u32;
            let rebias = if h & 0x7c00 == 0 { 0x3380_0000u32 } else { 0x3800_0000u32 };
            *dst.add(i) = f32::from_bits((((h & 0x7fff) << 13).wrapping_add(rebias)) | ((h & 0x8000) << 16));
        }
    }
}

/// P38: fp16 bits -> f32 (exact; handles normals, subnormals, zero, inf).
#[inline(always)]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as f32;
    if exp == 0 {
        sign * mant * (2f32).powi(-24)            // zero / subnormal
    } else if exp == 0x1f {
        sign * f32::INFINITY                       // inf / nan -> inf (payloads never nan)
    } else {
        sign * (1.0 + mant / 1024.0) * (2f32).powi(exp - 15)
    }
}

/// P36: software prefetch hint. aarch64 via stable inline asm (`prfm`); x86_64
/// via `_mm_prefetch` (hint-only, unconditionally available). Pure timing —
/// no semantic effect, recall bit-identical by construction.
#[inline(always)]
unsafe fn prefetch<T>(p: *const T) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{}]", in(reg) p, options(nostack, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch(p as *const i8, core::arch::x86_64::_MM_HINT_T0);
    }
}

/// P30: branchless sortable-key transform — maps f32 TOTAL order to u32 order
/// (sign-magnitude flip). Inverse is the same shape with the inverted sign
/// test (`unsort_key`). Correct for all floats including negatives, so it does
/// not assume unit-normalized vectors.
#[inline(always)]
fn sort_key(d: f32) -> u32 {
    let bits = d.to_bits();
    bits ^ (((bits as i32) >> 31) as u32 | 0x8000_0000)
}

#[inline(always)]
/// THE 2026-10-25 GF_PARIS FIX (audit-grade bug closure, ledger same-day):
/// the previous form `k ^ (((!k) as i32) >> 31) as u32 | 0x8000_0000` let the
/// `| 0x8000_0000` fall OUTSIDE the xor mask (Rust precedence: `^` binds
/// tighter than `|`), so unsort_key(sort_key(x)) == -x for every POSITIVE x —
/// every stored/reported distance of unit-vector pairs (all positive) was
/// sign-flipped: the build-side select_neighbors diversity heuristic and the
/// prune_neighbors ordering ran INVERTED on every float_hnsw build, and the
/// P40 prune bound received negative distances (sqrt(negative) = NaN -> the
/// comparisons silently never fired -> YP_PRUNE was a silent NO-OP, matching
/// the ledger's 'P40: IMPLEMENTED, NEVER MEASURED — zero chain/log hits').
/// Live walk decisions were always made on the u32 sort keys (order-correct),
/// so no banked WALK number used the flipped values; the fix restores the
/// inverse to `k ^ (mask | 0x8000_0000)` (mask inside the xor, same shape as
/// sort_key). P40 stays unmeasured post-fix; any future YP_PRUNE=1 gate runs
/// the INTENDED sound bound for the first time.
fn unsort_key(k: u32) -> f32 {
    f32::from_bits(k ^ (((( !k) as i32) >> 31) as u32 | 0x8000_0000))
}

pub struct FloatNode {
    pub id: u64,
    pub off: usize,   // P28 arena: offset into FloatHNSW.arena (contiguous f32)
}

impl FloatNode {
    pub fn new(id: u64, off: usize) -> Self {
        FloatNode { id, off }
    }
}

#[derive(Clone)]
pub struct FloatEdge {
    pub to: u32,     // P34: node index capped at u32::MAX (hnswlib-class; asserted)
    pub dist: f32,   // 8 bytes per edge
}

/// P34: immutable CSR edge view for one layer — one flat allocation, edges of
/// each node contiguous (offset..offset+len). Built lazily by `csr()` on the
/// first search after a batch of inserts; `insert` invalidates it.
struct LayerCsr {
    edges: Vec<FloatEdge>,
    off: Vec<u32>,   // nodes.len()+1 prefix offsets
}

impl Clone for LayerCsr {
    fn clone(&self) -> Self {
        LayerCsr { edges: self.edges.clone(), off: self.off.clone() }
    }
}

pub struct FloatHNSW {
    nodes: Vec<FloatNode>,
    arena: Vec<f32>,
    /// P38: fp16 navigation arena (u16 halves). When present, `arena` is
    /// empty and vec_of decodes on the fly into per-thread scratch.
    nav_f16: Option<Vec<u16>>,
    layers: Vec<Vec<Vec<FloatEdge>>>,   // mutable build-time store
    csr: Vec<LayerCsr>,                 // P34: immutable search-time store ("" => not built)
    have_csr: bool,
    /// P40: per-edge quantized dist(u,v) bytes, one array per layer parallel
    /// to csr[l].edges, plus the dequant scale (max_edge_dist/255). Populated
    /// only by save_v5/load of v5 files; empty for v2/v3/v4 and fresh builds
    /// (the walk pruning gate also requires YP_PRUNE=1).
    edge_q: Vec<Vec<u8>>,
    edge_q_scale: f32,
    /// P40: sqrt LUT for the prune bound — edge_q_lut[b] =
    /// sqrt(b*scale + scale), i.e. the sqrt of the dequantized UPPER bound
    /// of d(u,v) for byte b. Built at v5 load; empty otherwise.
    edge_q_lut: Vec<f32>,
    enter_point: Option<usize>,
    m: usize,
    m_l: f64,
    ef_construction: usize,
    ef_search: usize,
    dim: usize,
    /// P33 (CSR test harness): deterministic level RNG when built via
    /// `new_seeded`; None preserves the historical OS-seeded behavior.
    rng: Option<StdRng>,
}

#[inline]
fn cosine_dist_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    for i in 0..a.len() {
        dot += a[i] * b[i];
    }
    1.0 - dot
}

/// AVX-512 walk dot product (16-wide FMA; Ice Lake+ silicon incl. Xeon
/// Gold 6230). Written 2026-10-13; UNMEASURED until CI/Xeon runs it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn cosine_dist_avx512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= a.len() {
        let va = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i));
        acc = _mm512_fmadd_ps(va, vb, acc);
        i += 16;
    }
    let mut out = [0f32; 16];
    _mm512_storeu_ps(out.as_mut_ptr(), acc);
    let mut dot = out.iter().sum::<f32>();
    while i < a.len() {
        dot += a[i] * b[i];
        i += 1;
    }
    1.0 - dot
}

/// AVX2 walk dot product (8-wide FMA; any Haswell+ / the droplet).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn cosine_dist_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= a.len() {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let mut out = [0f32; 8];
    _mm256_storeu_ps(out.as_mut_ptr(), acc);
    let mut dot = out.iter().sum::<f32>();
    while i < a.len() {
        dot += a[i] * b[i];
        i += 1;
    }
    1.0 - dot
}

impl FloatHNSW {
    pub fn new(m: usize, ef_construction: usize, ef_search: usize) -> Self {
        let m = m.max(2);
        let m_l = 1.0 / (m as f64).ln();
        FloatHNSW {
            nodes: Vec::new(),
            arena: Vec::new(),
            nav_f16: None,
            layers: Vec::new(),
            csr: Vec::new(),
            have_csr: false,
            edge_q: Vec::new(),
            edge_q_scale: 0.0,
            edge_q_lut: Vec::new(),
            enter_point: None,
            m,
            m_l,
            ef_construction,
            ef_search,
            dim: 0,
            rng: None,
        }
    }

    /// Deterministic-seed constructor for equivalence testing (P33). Same
    /// parameters as `new`; level generation draws from a seeded StdRng so
    /// two builds from the same data produce the SAME graph.
    pub fn new_seeded(m: usize, ef_construction: usize, ef_search: usize, seed: u64) -> Self {
        let mut g = Self::new(m, ef_construction, ef_search);
        g.rng = Some(StdRng::seed_from_u64(seed));
        g
    }

    /// P28 arena accessor: the node's vector as a slice of the flat arena.
    /// P32: unchecked arena slice (offset is constructed exclusively by insert,
    // so off + d <= arena.len() is an invariant); nodes[i] stays bounds-checked.
    /// P38: when the fp16 arena is active, decodes into thread-local scratch.
    #[inline(always)]
    pub fn vec_of(&self, i: usize) -> &[f32] {
        let d = self.dim;
        if let Some(f16) = &self.nav_f16 {
            let base = i * d;
            debug_assert!(base + d <= f16.len());
            return F16_SCRATCH.with(|s| {
                let mut b = s.borrow_mut();
                if b.len() < d { b.resize(d, 0.0); }
                let ptr = b.as_mut_ptr();
                let src = unsafe { f16.as_ptr().add(base) };
                unsafe { decode_f16_row(src, ptr, d) };
                unsafe { std::slice::from_raw_parts(ptr, d) }
            });
        }
        let off = self.nodes[i].off;
        debug_assert!(off + d <= self.arena.len());
        unsafe { std::slice::from_raw_parts(self.arena.as_ptr().add(off), d) }
    }

    /// P38: convert the f32 arena to fp16 in place (build on f32, then
    /// convert before save/search; halves navigation bandwidth per hop).
    pub fn to_f16(&mut self) {
        assert!(self.nav_f16.is_none(), "to_f16: already converted");
        let d = self.dim;
        assert!(self.arena.len() == self.nodes.len() * d);
        let mut out = Vec::with_capacity(self.arena.len());
        for &v in &self.arena {
            out.push(f32_to_f16_bits(v));
        }
        self.nav_f16 = Some(out);
        self.arena = Vec::new();
        if !self.have_csr {
            self.build_csr();   // consumes self.layers — must run before any clearing
        }
    }

    #[inline(always)]
    fn max_degree_for_layer(&self, layer: usize) -> usize {
        if layer == 0 { self.m * 2 } else { self.m }
    }

    /// P35 test support: compare two graphs' edge stores node-by-node.
    /// `a` must be in mutable form, `b` in CSR form. Empty string = identical.
    pub fn edge_diff_summary(a: &FloatHNSW, b: &FloatHNSW) -> String {
        assert!(!a.have_csr && b.have_csr, "edge_diff_summary: forms");
        if a.layers.len() != b.csr.len() {
            return format!("layer count {} vs {}", a.layers.len(), b.csr.len());
        }
        for l in 0..a.layers.len() {
            for i in 0..a.nodes.len() {
                let ma = &a.layers[l][i];
                let lo = &b.csr[l];
                let mb = &lo.edges[lo.off[i] as usize..lo.off[i + 1] as usize];
                if ma.len() != mb.len() {
                    return format!("layer {l} node {i}: len {} vs {}", ma.len(), mb.len());
                }
                for (k, (ea, eb)) in ma.iter().zip(mb.iter()).enumerate() {
                    if ea.to != eb.to || ea.dist.to_bits() != eb.dist.to_bits() {
                        return format!("layer {l} node {i} edge {k}: ({},{:e}) vs ({},{:e})",
                                       ea.to, ea.dist, eb.to, eb.dist);
                    }
                }
            }
        }
        String::new()
    }

    /// P34: immutable CSR edges of (layer, node) — the search-hot accessor.
    #[cold]
    fn build_csr(&mut self) {
        let n = self.nodes.len();
        self.csr = self.layers.iter().map(|layer| {
            let total: usize = layer.iter().map(|e| e.len()).sum();
            let mut edges = Vec::with_capacity(total);
            let mut off = Vec::with_capacity(n + 1);
            off.push(0u32);
            for el in layer {
                edges.extend_from_slice(el);
                off.push(edges.len() as u32);
            }
            LayerCsr { edges, off }
        }).collect();
        // free the mutable store — searches run on CSR from here
        self.layers = Vec::new();
        self.have_csr = true;
    }

    /// Edges of (layer, idx) as one contiguous slice. Builds the CSR lazily.
    #[inline]
    fn edges_of(&self, layer: usize, idx: usize) -> &[FloatEdge] {
        if self.have_csr {
            let l = &self.csr[layer];
            &l.edges[l.off[idx] as usize..l.off[idx + 1] as usize]
        } else {
            &self.layers[layer][idx]
        }
    }

    fn cosine_dist(a: &[f32], b: &[f32]) -> f32 {
        // P25: NEON dot product (aarch64); AVX-512/AVX2 on x86_64 (runtime
        // detected); scalar fallback. Ranking-only distance (1 - dot on
        // unit-ish vectors), tie-class f32 sums.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let mut acc = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 4 <= a.len() {
                let va = vld1q_f32(a.as_ptr().add(i));
                let vb = vld1q_f32(b.as_ptr().add(i));
                acc = vmlaq_f32(acc, va, vb);
                i += 4;
            }
            let mut out = [0f32; 4];
            vst1q_f32(out.as_mut_ptr(), acc);
            let mut dot = out.iter().sum::<f32>();
            while i < a.len() {
                dot += a[i] * b[i];
                i += 1;
            }
            return 1.0 - dot;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return unsafe { cosine_dist_avx512(a, b) };
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return unsafe { cosine_dist_avx2(a, b) };
            }
            cosine_dist_scalar(a, b)
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            cosine_dist_scalar(a, b)
        }
    }


    /// P32: resolve the distance kernel ONCE per caller instead of per distance
    /// computation (is_x86_feature_detected! is a relaxed-atomic load + branch
    /// — trivial alone, measurable at thousands of calls/query on x86_64;
    /// aarch64 compiles to the direct NEON path either way).
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn dist_dispatch() -> fn(&[f32], &[f32]) -> f32 {
        if std::arch::is_x86_feature_detected!("avx512f") {
            |a, b| unsafe { cosine_dist_avx512(a, b) }
        } else if std::arch::is_x86_feature_detected!("avx2") {
            |a, b| unsafe { cosine_dist_avx2(a, b) }
        } else {
            cosine_dist_scalar
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    #[inline]
    fn dist_dispatch() -> fn(&[f32], &[f32]) -> f32 {
        Self::cosine_dist
    }

    fn random_level(&mut self) -> usize {
        let mut level = 0;
        const MAX_LAYERS: usize = 16;
        // P33: seeded path for deterministic test graphs (borrowck: take the
        // rng out, use it, put it back — keeps insert's &mut self simple).
        if let Some(mut rng) = self.rng.take() {
            while level < MAX_LAYERS - 1 && rng.random_bool(self.m_l) {
                level += 1;
            }
            self.rng = Some(rng);
        } else {
            let mut rng = rand::rng();
            while level < MAX_LAYERS - 1 && rng.random_bool(self.m_l) {
                level += 1;
            }
        }
        level
    }

    pub fn insert(&mut self, id: u64, vec: Vec<f32>) {
        assert!(!vec.is_empty(), "empty vector");
        debug_assert!(self.nodes.len() < u32::MAX as usize, "FloatHNSW: N > u32::MAX");
        // inserting after a CSR build: rehydrate the mutable store from CSR
        if self.have_csr {
            self.layers = self.csr.iter().map(|l| {
                (0..self.nodes.len()).map(|i| {
                    l.edges[l.off[i] as usize..l.off[i + 1] as usize].to_vec()
                }).collect()
            }).collect();
            self.csr = Vec::new();
            self.have_csr = false;
            // P40: the v5 edge-byte section is no longer valid once the graph
            // is mutated (new edges have no bytes; stale ones would mislead
            // the prune bound). Drop it together with the CSR form.
            self.edge_q = Vec::new();
            self.edge_q_scale = 0.0;
            self.edge_q_lut = Vec::new();
        }
        if self.dim == 0 {
            self.dim = vec.len();
        } else {
            assert_eq!(vec.len(), self.dim, "vector dimension mismatch");
        }

        let level = self.random_level();
        // THE 2026-10-25 GF_PARIS FIX #2 (ledger same-day): hnswlib semantics
        // — a node arriving ABOVE the current top level becomes the new ENTER
        // POINT (the old code never updated enter_point past the first node,
        // so the pyramid above node 0's level was never routable and every
        // query started from an arbitrary payload row). Detected via the Paris
        // OFF anchor (rec10 0.0003, greedy stuck in node 0's basin). Changes
        // the TOPOLOGY of any NEW build (the search start moves) — intended:
        // this is the published family behavior. Frozen save files + all banked
        // walk numbers are untouched (loads read the stored ep verbatim).
        let is_new_top = self.layers.len() <= level;
        while self.layers.len() <= level {
            self.layers.push(Vec::new());
        }
        let new_idx = self.nodes.len();
        let off = self.arena.len();
        self.arena.extend_from_slice(&vec);
        self.nodes.push(FloatNode::new(id, off));
        // Extend every existing layer so all nodes have an entry; empty entries
        // represent nodes that do not participate in that layer.
        for l in 0..self.layers.len() {
            while self.layers[l].len() <= new_idx {
                self.layers[l].push(Vec::new());
            }
        }

        if let Some(ep) = self.enter_point {
            let mut curr_ep = ep;
            let q = self.vec_of(new_idx).to_vec();
            let dfn = Self::dist_dispatch();
            for l in (level + 1..self.layers.len()).rev() {
                curr_ep = self.greedy_closest(curr_ep, l, &q, dfn);
            }
            for l in (0..=level).rev() {
                let neighbors = self.search_layer(curr_ep, l, &q, self.ef_construction, dfn);
                let pruned = self.select_neighbors(&neighbors, self.m);
                for &(nidx, dist) in &pruned {
                    self.layers[l][new_idx].push(FloatEdge { to: nidx as u32, dist });
                    self.layers[l][nidx].push(FloatEdge { to: new_idx as u32, dist });
                    let cap = self.max_degree_for_layer(l);
                    if self.layers[l][nidx].len() > cap {
                        self.prune_neighbors(l, nidx, cap);
                    }
                }
                if let Some(&(best_idx, _)) = pruned.first() {
                    curr_ep = best_idx;
                }
            }
            if is_new_top {
                // hnswlib: the highest-level node IS the enter point (fix #2).
                self.enter_point = Some(new_idx);
            }
        } else {
            self.enter_point = Some(new_idx);
        }
    }

    /// P32: carries the current node's distance across hops instead of
    /// recomputing cosine_dist(vec_of(curr), q) per while-iteration (identical
    /// values — cosine_dist is deterministic, so semantics are unchanged).
    fn greedy_closest(&self, ep: usize, level: usize, q: &[f32],
                      dist_fn: fn(&[f32], &[f32]) -> f32) -> usize {
        let mut curr = ep;
        let mut dist = dist_fn(self.vec_of(curr), q);
        let mut changed = true;
        while changed {
            changed = false;
            for edge in self.edges_of(level, curr) {
                let d2 = dist_fn(self.vec_of(edge.to as usize), q);
                if d2 < dist {
                    curr = edge.to as usize;
                    dist = d2;
                    changed = true;
                    break;
                }
            }
        }
        curr
    }

    fn search_layer(&self, ep: usize, level: usize, q: &[f32], ef: usize,
                    dist_fn: fn(&[f32], &[f32]) -> f32) -> Vec<(usize, f32)> {
        let ef = ef.max(1);
        let n = self.nodes.len();
        with_visited(n, |visited, gen| {
            // P30: 8-byte heap elements (u32 sort-key, u32 idx) with integer
            // compares instead of Reverse<(OrdF32, usize)> (16B, total_cmp).
            // candidates is a MAX-heap of (!key): pops the SMALLEST distance.
            // Node indices are cast to u32: graphs above 4B nodes are out of
            // scope (same constraint as hnswlib); asserted in debug builds.
            debug_assert!(n <= u32::MAX as usize, "FloatHNSW: N > u32::MAX");
            let mut candidates: BinaryHeap<(u32, u32)> = BinaryHeap::new();
            let mut results: BinaryHeap<(u32, u32)> = BinaryHeap::new();
            let key = sort_key(dist_fn(self.vec_of(ep), q));
            candidates.push((!key, ep as u32));
            results.push((key, ep as u32));
            visited[ep] = gen;

            while let Some((cinv, cidx)) = candidates.pop() {
                let ckey = !cinv;
                if results.len() >= ef {
                    if ckey > results.peek().unwrap().0 {
                        break;
                    }
                }
                // P36: prefetch this node's edge slice + first neighbor vectors
                // while we still have the early-exit check's latency to hide.
                let cedges = self.edges_of(level, cidx as usize);
                // P39: measurement-only hop counters (YP_COUNT_HOPS=1).
                if hops_enabled() {
                    HOPS.fetch_add(1, Ordering::Relaxed);
                    EDGE_HOPS.fetch_add(cedges.len() as u64, Ordering::Relaxed);
                }
                if let Some(first_edge) = cedges.first() {
                    unsafe { prefetch(first_edge) };
                }
                for e in cedges.iter().take(4) {
                    // P38: fp16 arena lays out rows at i*dim u16s (no off table)
                    let p = if let Some(f) = &self.nav_f16 {
                        unsafe { f.as_ptr().add(e.to as usize * self.dim) as *const u8 }
                    } else {
                        unsafe { self.arena.as_ptr().add(self.nodes[e.to as usize].off) as *const u8 }
                    };
                    unsafe { prefetch(p) };
                }
                // P40: NGT-QG edge pruning (env YP_PRUNE=1 AND a v5 file with
                // the edge-distance section). When the gate is unset this is a
                // cached-bool false: the section is never read and the walk is
                // bit-identical to the pre-P40 behavior.
                let prune_on = prune_enabled();
                let prune = prune_on && self.have_csr && !self.edge_q.is_empty();
                if prune_on && !prune && !PRUNE_WARNED.swap(true, Ordering::Relaxed) {
                    // Council fix 4: loud gate — a prune-requested run against a
                    // graph without the section silently no-ops otherwise.
                    eprintln!("[YP_PRUNE] WARNING: YP_PRUNE=1 but the loaded graph has no \
                               edge-distance section (not a v5 file) — pruning DISABLED");
                }
                let du = unsort_key(ckey);
                // P40 (council fix 1, STOP-SHIP): squared-euclidean-safe bound.
                // The walk distance is cosine_dist = 1 - dot = ||a-b||^2/2 on
                // unit vectors — a SQUARED euclidean, for which the plain
                // triangle inequality d(q,v) >= d(q,u) - d(u,v) is INVALID
                // (council counterexample: du=0.30, d(u,v)=0.05 -> linear
                // claims 0.25, true squared bound (sqrt(0.3)-sqrt(0.05))^2 =
                // 0.105). Sound form from squared-euclidean triangle:
                //   dist(q,v) >= max(0, sqrt(du) - sqrt(d(u,v)))^2
                // and the quantizer guarantees byte*scale + scale >= d(u,v),
                // so with t = sqrt(du) - sqrt_lut[byte]:
                //   t > 0 && t*t >= f  =>  dist(q,v) >= f  =>  prune is sound.
                // sqrt_lut[byte] = sqrt(byte*scale + scale), built at load —
                // zero per-edge sqrt cost. Sound for any metric that is a
                // monotone transform of squared euclidean; slightly loose for
                // a true L2 metric, which the cosine walk is not.
                let sdu = du.sqrt();
                let f = if results.len() >= ef {
                    unsort_key(results.peek().unwrap().0)
                } else { f32::INFINITY };
                let qbytes: &[u8] = if prune {
                    let l = &self.edge_q[level];
                    let s = self.csr[level].off[cidx as usize] as usize;
                    let e = self.csr[level].off[cidx as usize + 1] as usize;
                    &l[s..e]
                } else { &[] };
                let qlut = &self.edge_q_lut;
                for (ei, edge) in cedges.iter().enumerate() {
                    if prune {
                        let t = sdu - qlut[qbytes[ei] as usize];
                        if t > 0.0 && t * t >= f {
                            PRUNED_EDGES.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                    }
                    if visited[edge.to as usize] != gen {
                        visited[edge.to as usize] = gen;
                        let k = sort_key(dist_fn(self.vec_of(edge.to as usize), q));
                        let should_add = results.len() < ef || k < results.peek().unwrap().0;
                        if should_add {
                            candidates.push((!k, edge.to));
                            results.push((k, edge.to));
                            if results.len() > ef {
                                results.pop();
                            }
                        }
                    }
                }
            }

            // P31: the results MAX-heap pops LARGEST key first, so draining it
            // and reversing yields ascending-distance order with integer
            // compares only — the old partial_cmp sort of the ef-sized output
            // is gone. (Tie order among equal f32 distances may differ from a
            // stable sort; tie-class, recall-neutral in the guard band.)
            let mut out: Vec<(usize, f32)> = Vec::with_capacity(results.len());
            while let Some((k, i)) = results.pop() {
                out.push((i as usize, unsort_key(k)));
            }
            out.reverse();
            out
        })
    }

    fn select_neighbors(&self, candidates: &[(usize, f32)], m: usize) -> Vec<(usize, f32)> {
        if candidates.len() <= m {
            return candidates.to_vec();
        }

        let mut selected: Vec<(usize, f32)> = Vec::with_capacity(m);

        for &(cidx, cdist) in candidates {
            if selected.len() >= m {
                break;
            }

            // hnswlib-style diversity heuristic: skip candidates that are closer
            // to an already-selected neighbor than to the query.
            let mut skip = false;
            for &(sidx, _) in &selected {
                let d_cn = Self::cosine_dist(self.vec_of(cidx), self.vec_of(sidx));
                if d_cn < cdist {
                    skip = true;
                    break;
                }
            }

            if !skip {
                selected.push((cidx, cdist));
            }
        }

        selected
    }

    fn prune_neighbors(&mut self, level: usize, idx: usize, cap: usize) {
        let mut edges = self.layers[level][idx].clone();
        edges.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap());
        self.layers[level][idx] = edges.into_iter().take(cap).collect();
    }

    pub fn search(&self, q: &[f32], k: usize) -> Vec<(u64, f32)> {
        if k == 0 || self.nodes.is_empty() {
            return Vec::new();
        }
        let ef = self.ef_search.max(k);
        let ep = match self.enter_point {
            Some(e) => e,
            None => return Vec::new(),
        };
        self.search_from_ep(q, k, ef, ep)
    }

    /// P25/YPC: search starting from a given node index instead of the global
    /// enter point (crown-route seeding). ep == enter_point reproduces `search`.
    pub fn search_from_ep(&self, q: &[f32], k: usize, ef: usize, ep: usize) -> Vec<(u64, f32)> {
        if k == 0 || self.nodes.is_empty() || ep >= self.nodes.len() {
            return self.search(q, k);
        }
        let mut curr = ep;
        let dfn = Self::dist_dispatch();
        // P34: layer count lives in `csr` when the CSR form is active
        // (`layers` is empty then — do NOT skip the upper-layer descent).
        let num_layers = if self.have_csr { self.csr.len() } else { self.layers.len() };
        for l in (1..num_layers).rev() {
            curr = self.greedy_closest(curr, l, q, dfn);
        }
        let mut res = self.search_layer(curr, 0, q, ef, dfn);
        res.truncate(k);
        res.into_iter().map(|(idx, dist)| (self.nodes[idx].id, dist)).collect()
    }

    pub fn set_ef_search(&mut self, ef: usize) {
        self.ef_search = ef.max(1);
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Batch insert (vectors are concatenated: ids.len() * dim floats).
    pub fn insert_batch(&mut self, ids: &[u64], vecs: &[f32], dim: usize) {
        assert_eq!(ids.len() * dim, vecs.len());
        for (i, &id) in ids.iter().enumerate() {
            let v = vecs[i * dim..(i + 1) * dim].to_vec();
            self.insert(id, v);
        }
    }

    /// Save index to disk in version 3: flat arena + per-layer CSR edges
    /// (P34). `save_v2` keeps the legacy per-node layout.
    pub fn save(&self, path: &str) -> std::io::Result<()> {
        if self.nav_f16.is_some() {
            return self.save_v4(path);   // P38: fp16 arena variant
        }
        use std::io::Write;
        let mut file = std::fs::File::create(path)?;
        const MAGIC: &[u8] = b"YPFL";
        file.write_all(MAGIC)?;
        file.write_all(&[3u8])?; // version 3: CSR edges
        file.write_all(&(self.dim as u64).to_le_bytes())?;
        file.write_all(&(self.m as u64).to_le_bytes())?;
        file.write_all(&(self.ef_construction as u64).to_le_bytes())?;
        file.write_all(&(self.ef_search as u64).to_le_bytes())?;
        file.write_all(&(self.layers_for_io().0.len() as u64).to_le_bytes())?;
        let ep = self.enter_point.unwrap_or(usize::MAX);
        file.write_all(&(ep as u64).to_le_bytes())?;
        file.write_all(&(self.nodes.len() as u64).to_le_bytes())?;
        file.write_all(&(self.arena.len() as u64).to_le_bytes())?;
        for v in &self.arena {
            file.write_all(&v.to_le_bytes())?;
        }
        for node in &self.nodes {
            file.write_all(&node.id.to_le_bytes())?;
            file.write_all(&(node.off as u64).to_le_bytes())?;
        }
        // per layer: flat edges + offset table
        for l in &self.layers_for_io().0 {
            file.write_all(&(l.edges.len() as u64).to_le_bytes())?;
            for e in &l.edges {
                file.write_all(&e.to.to_le_bytes())?;
                file.write_all(&e.dist.to_le_bytes())?;
            }
            for off in &l.off {
                file.write_all(&off.to_le_bytes())?;
            }
        }
        Ok(())
    }

    /// P40 writer: version 5 — v3 body + trailer of per-layer u8 edge-distance
    /// bytes (quantized dist(u,v), byte = min(255, round(dist/scale)),
    /// scale = max_edge_dist/255 recorded as the trailing f32) + the scale.
    /// Explicit opt-in (never called by `save`): the caller decides when a v5
    /// file is wanted; `load` accepts v3 and v5 identically for the rest.
    pub fn save_v5(&self, path: &str) -> std::io::Result<()> {
        use std::io::Write;
        // Council fix 3: reject fp16-nav graphs loudly (v4-only) instead of
        // silently writing an empty-arena corrupt v5.
        assert!(self.nav_f16.is_none() && !self.arena.is_empty(),
            "save_v5: empty f32 arena (fp16-nav graphs are v4-only; refuse corrupt v5)");
        let layers = self.layers_for_io().0;
        let max_dist = layers.iter()
            .flat_map(|l| l.edges.iter())
            .map(|e| e.dist)
            .fold(0.0f32, f32::max);
        let scale = if max_dist > 0.0 { max_dist / 255.0 } else { 1.0 };
        let mut file = std::fs::File::create(path)?;
        const MAGIC: &[u8] = b"YPFL";
        file.write_all(MAGIC)?;
        file.write_all(&[5u8])?; // version 5: CSR edges + edge-distance bytes
        file.write_all(&(self.dim as u64).to_le_bytes())?;
        file.write_all(&(self.m as u64).to_le_bytes())?;
        file.write_all(&(self.ef_construction as u64).to_le_bytes())?;
        file.write_all(&(self.ef_search as u64).to_le_bytes())?;
        file.write_all(&(layers.len() as u64).to_le_bytes())?;
        let ep = self.enter_point.unwrap_or(usize::MAX);
        file.write_all(&(ep as u64).to_le_bytes())?;
        file.write_all(&(self.nodes.len() as u64).to_le_bytes())?;
        file.write_all(&(self.arena.len() as u64).to_le_bytes())?;
        for v in &self.arena {
            file.write_all(&v.to_le_bytes())?;
        }
        for node in &self.nodes {
            file.write_all(&node.id.to_le_bytes())?;
            file.write_all(&(node.off as u64).to_le_bytes())?;
        }
        // per layer: flat edges + offset table (identical to v3)
        for l in &layers {
            file.write_all(&(l.edges.len() as u64).to_le_bytes())?;
            for e in &l.edges {
                file.write_all(&e.to.to_le_bytes())?;
                file.write_all(&e.dist.to_le_bytes())?;
            }
            for off in &l.off {
                file.write_all(&off.to_le_bytes())?;
            }
        }
        // P40 trailer: per-layer quantized edge distances, then the scale
        for l in &layers {
            file.write_all(&(l.edges.len() as u64).to_le_bytes())?;
            let mut bytes = Vec::with_capacity(l.edges.len());
            for e in &l.edges {
                let q = (e.dist / scale).round();
                bytes.push(q.clamp(0.0, 255.0) as u8);
            }
            file.write_all(&bytes)?;
        }
        file.write_all(&scale.to_le_bytes())?;
        Ok(())
    }

    /// CSR form for I/O: borrow if built, else build a temporary copy from the
    /// mutable store (keeps `save`/`save_v2` non-mutating).
    fn layers_for_io(&self) -> (Vec<LayerCsr>, ()) {
        if self.have_csr {
            (self.csr.clone(), ())
        } else {
            let n = self.nodes.len();
            ((self.layers.iter().map(|layer| {
                let total: usize = layer.iter().map(|e| e.len()).sum();
                let mut edges = Vec::with_capacity(total);
                let mut off = Vec::with_capacity(n + 1);
                off.push(0u32);
                for el in layer {
                    edges.extend_from_slice(el);
                    off.push(edges.len() as u32);
                }
                LayerCsr { edges, off }
            }).collect()), ())
        }
    }

    /// P38 writer: version 4 — identical to v3 except the arena is u16 fp16.
    fn save_v4(&self, path: &str) -> std::io::Result<()> {
        use std::io::Write;
        let f16 = self.nav_f16.as_ref().expect("save_v4: nav_f16");
        let mut file = std::fs::File::create(path)?;
        const MAGIC: &[u8] = b"YPFL";
        file.write_all(MAGIC)?;
        file.write_all(&[4u8])?; // version 4: CSR edges + fp16 arena
        file.write_all(&(self.dim as u64).to_le_bytes())?;
        file.write_all(&(self.m as u64).to_le_bytes())?;
        file.write_all(&(self.ef_construction as u64).to_le_bytes())?;
        file.write_all(&(self.ef_search as u64).to_le_bytes())?;
        file.write_all(&(self.layers_for_io().0.len() as u64).to_le_bytes())?;
        let ep = self.enter_point.unwrap_or(usize::MAX);
        file.write_all(&(ep as u64).to_le_bytes())?;
        file.write_all(&(self.nodes.len() as u64).to_le_bytes())?;
        file.write_all(&(f16.len() as u64).to_le_bytes())?;
        for v in f16 {
            file.write_all(&v.to_le_bytes())?;
        }
        for node in &self.nodes {
            file.write_all(&node.id.to_le_bytes())?;
            file.write_all(&(node.off as u64).to_le_bytes())?;
        }
        for l in &self.layers_for_io().0 {
            file.write_all(&(l.edges.len() as u64).to_le_bytes())?;
            for e in &l.edges {
                file.write_all(&e.to.to_le_bytes())?;
                file.write_all(&e.dist.to_le_bytes())?;
            }
            for off in &l.off {
                file.write_all(&off.to_le_bytes())?;
            }
        }
        Ok(())
    }

    /// Legacy writer: version 2 layout (per-node edge Vecs). Retained so v2
    /// files remain producible (equivalence testing, downgrades).
    pub fn save_v2(&self, path: &str) -> std::io::Result<()> {
        use std::io::Write;
        // materialize per-node lists from CSR if that is the live form
        let node_lists: Vec<Vec<Vec<FloatEdge>>> = if self.have_csr {
            self.csr.iter().map(|l| {
                (0..self.nodes.len())
                    .map(|i| l.edges[l.off[i] as usize..l.off[i + 1] as usize].to_vec())
                    .collect()
            }).collect()
        } else {
            self.layers.clone()
        };
        let mut file = std::fs::File::create(path)?;
        const MAGIC: &[u8] = b"YPFL";
        file.write_all(MAGIC)?;
        file.write_all(&[2u8])?; // version 2: flat arena
        file.write_all(&(self.dim as u64).to_le_bytes())?;
        file.write_all(&(self.m as u64).to_le_bytes())?;
        file.write_all(&(self.ef_construction as u64).to_le_bytes())?;
        file.write_all(&(self.ef_search as u64).to_le_bytes())?;
        file.write_all(&(node_lists.len() as u64).to_le_bytes())?;
        let ep = self.enter_point.unwrap_or(usize::MAX);
        file.write_all(&(ep as u64).to_le_bytes())?;
        file.write_all(&(self.nodes.len() as u64).to_le_bytes())?;

        let num_layers = node_lists.len();
        // arena first: n*dim f32 flat
        file.write_all(&(self.arena.len() as u64).to_le_bytes())?;
        for v in &self.arena {
            file.write_all(&v.to_le_bytes())?;
        }
        for (idx, node) in self.nodes.iter().enumerate() {
            file.write_all(&node.id.to_le_bytes())?;
            file.write_all(&(node.off as u64).to_le_bytes())?;
            for layer in 0..num_layers {
                let count = node_lists[layer][idx].len() as u32;
                file.write_all(&count.to_le_bytes())?;
                for edge in &node_lists[layer][idx] {
                    file.write_all(&edge.to.to_le_bytes())?;
                    file.write_all(&edge.dist.to_le_bytes())?;
                }
            }
        }
        Ok(())
    }

    /// Load index from disk.
    pub fn load(path: &str) -> std::io::Result<Self> {
        use std::io::Read;
        let mut file = std::fs::File::open(path)?;
        let mut buf8 = [0u8; 8];
        let mut buf4 = [0u8; 4];
        let mut magic = [0u8; 4];
        file.read_exact(&mut magic)?;
        if &magic != b"YPFL" {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad magic"));
        }
        let mut version = [0u8; 1];
        file.read_exact(&mut version)?;
        if version[0] != 2 && version[0] != 3 && version[0] != 4 && version[0] != 5 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "unsupported version (v1 graphs predate the arena; rebuild)"));
        }
        file.read_exact(&mut buf8)?; let dim = u64::from_le_bytes(buf8) as usize;
        file.read_exact(&mut buf8)?; let m = u64::from_le_bytes(buf8) as usize;
        file.read_exact(&mut buf8)?; let ef_construction = u64::from_le_bytes(buf8) as usize;
        file.read_exact(&mut buf8)?; let ef_search = u64::from_le_bytes(buf8) as usize;
        file.read_exact(&mut buf8)?; let num_layers = u64::from_le_bytes(buf8) as usize;
        file.read_exact(&mut buf8)?; let ep_raw = u64::from_le_bytes(buf8) as usize;
        let enter_point = if ep_raw == usize::MAX { None } else { Some(ep_raw) };
        file.read_exact(&mut buf8)?; let node_count = u64::from_le_bytes(buf8) as usize;

        let mut arena = Vec::new();
        if version[0] != 4 {
            // P38: v4 stores a u16 fp16 arena — its branch reads it below.
            file.read_exact(&mut buf8)?; let arena_len = u64::from_le_bytes(buf8) as usize;
            arena.reserve(arena_len);
            for _ in 0..arena_len {
                file.read_exact(&mut buf4)?;
                arena.push(f32::from_le_bytes(buf4));
            }
        }
        let mut nodes = Vec::with_capacity(node_count);

        if version[0] == 4 {
            // P38: fp16 arena (u16), then nodes, then per-layer CSR.
            file.read_exact(&mut buf8)?; let f16_len = u64::from_le_bytes(buf8) as usize;
            let mut nav = Vec::with_capacity(f16_len);
            let mut buf2 = [0u8; 2];
            for _ in 0..f16_len {
                file.read_exact(&mut buf2)?;   // u16 = 2 bytes (buf4 here would 2x overread)
                nav.push(u16::from_le_bytes(buf2));
            }
            for _ in 0..node_count {
                file.read_exact(&mut buf8)?; let id = u64::from_le_bytes(buf8);
                file.read_exact(&mut buf8)?; let off = u64::from_le_bytes(buf8) as usize;
                nodes.push(FloatNode { id, off });
            }
            let mut csr = Vec::with_capacity(num_layers);
            for _ in 0..num_layers {
                file.read_exact(&mut buf8)?;
                let edges_len = u64::from_le_bytes(buf8) as usize;
                let mut edges = Vec::with_capacity(edges_len);
                for _ in 0..edges_len {
                    file.read_exact(&mut buf4)?; let to = u32::from_le_bytes(buf4);
                    file.read_exact(&mut buf4)?; let dist = f32::from_le_bytes(buf4);
                    edges.push(FloatEdge { to, dist });
                }
                let mut off = Vec::with_capacity(node_count + 1);
                for _ in 0..=node_count {
                    file.read_exact(&mut buf4)?;
                    off.push(u32::from_le_bytes(buf4));
                }
                csr.push(LayerCsr { edges, off });
            }
            let m_l = 1.0 / (m as f64).ln();
            return Ok(Self {
                nodes, arena: Vec::new(), nav_f16: Some(nav), layers: Vec::new(),
                csr, have_csr: true, enter_point, m, m_l,
                ef_construction, ef_search, dim, rng: None,
                edge_q: Vec::new(), edge_q_scale: 0.0, edge_q_lut: Vec::new(),
            });
        }

        if version[0] == 3 || version[0] == 5 {
            // CSR layout (on-disk order matches save(): arena, nodes, then per
            // layer — flat edges followed by the (n+1) offset table).
            // P40: v5 appends a trailer of per-layer u8 edge-distance bytes
            // (parallel to each layer's edge array) + a trailing f32 scale.
            for _ in 0..node_count {
                file.read_exact(&mut buf8)?; let id = u64::from_le_bytes(buf8);
                file.read_exact(&mut buf8)?; let off = u64::from_le_bytes(buf8) as usize;
                nodes.push(FloatNode { id, off });
            }
            let mut csr = Vec::with_capacity(num_layers);
            for _ in 0..num_layers {
                file.read_exact(&mut buf8)?;
                let edges_len = u64::from_le_bytes(buf8) as usize;
                let mut edges = Vec::with_capacity(edges_len);
                for _ in 0..edges_len {
                    file.read_exact(&mut buf4)?; let to = u32::from_le_bytes(buf4);
                    file.read_exact(&mut buf4)?; let dist = f32::from_le_bytes(buf4);
                    edges.push(FloatEdge { to, dist });
                }
                let mut off = Vec::with_capacity(node_count + 1);
                for _ in 0..=node_count {
                    file.read_exact(&mut buf4)?;
                    off.push(u32::from_le_bytes(buf4));
                }
                csr.push(LayerCsr { edges, off });
            }
            let mut edge_q: Vec<Vec<u8>> = Vec::new();
            let mut edge_q_scale = 0.0f32;
            let mut edge_q_lut: Vec<f32> = Vec::new();
            if version[0] == 5 {
                for l in &csr {
                    file.read_exact(&mut buf8)?;
                    let q_len = u64::from_le_bytes(buf8) as usize;
                    if q_len != l.edges.len() {
                        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                            format!("v5 edge_q length mismatch: {} vs edges {}", q_len, l.edges.len())));
                    }
                    let mut q = vec![0u8; q_len];
                    file.read_exact(&mut q)?;
                    edge_q.push(q);
                }
                file.read_exact(&mut buf4)?;
                edge_q_scale = f32::from_le_bytes(buf4);
                // P40 (council fix 1): sqrt LUT for the squared-euclidean-safe
                // triangle bound; element b = sqrt of the dequantized upper
                // bound of d(u,v) for byte b.
                edge_q_lut = (0..256u32)
                    .map(|b| (b as f32 * edge_q_scale + edge_q_scale).sqrt())
                    .collect();
            }
            let m_l = 1.0 / (m as f64).ln();
            return Ok(Self {
                nodes, arena, nav_f16: None, layers: Vec::new(), csr, have_csr: true,
                enter_point, m, m_l, ef_construction, ef_search, dim, rng: None,
                edge_q, edge_q_scale, edge_q_lut,
            });
        }

        // version 2: per-node edge lists
        let mut layers: Vec<Vec<Vec<FloatEdge>>> = (0..num_layers)
            .map(|_| vec![Vec::new(); node_count])
            .collect();

        for _ in 0..node_count {
            file.read_exact(&mut buf8)?; let id = u64::from_le_bytes(buf8);
            file.read_exact(&mut buf8)?; let off = u64::from_le_bytes(buf8) as usize;
            let idx = nodes.len();
            for layer in 0..num_layers {
                file.read_exact(&mut buf4)?;
                let count = u32::from_le_bytes(buf4) as usize;
                for _ in 0..count {
                    file.read_exact(&mut buf4)?; let to = u32::from_le_bytes(buf4);
                    file.read_exact(&mut buf4)?; let dist = f32::from_le_bytes(buf4);
                    layers[layer][idx].push(FloatEdge { to, dist });
                }
            }
            nodes.push(FloatNode { id, off });
        }

        let m_l = 1.0 / (m as f64).ln();
        let mut g = Self {
            nodes,
            arena,
            nav_f16: None,
            layers,
            csr: Vec::new(),
            have_csr: false,
            enter_point,
            m,
            m_l,
            ef_construction,
            ef_search,
            dim,
            rng: None,   // loaded graphs use OS-seeded levels for future inserts
            edge_q: Vec::new(),
            edge_q_scale: 0.0,
            edge_q_lut: Vec::new(),
        };
        g.build_csr();   // v2 graphs load straight into the CSR search form
        Ok(g)
    }
}

// ============ ANALYSIS-ONLY (glove miss autopsy, 2026-11-27) ============
// Additive trace surface for PREREG_GLOVE_MISS_AUTOPSY_20261127.md.
// No engine behavior change: nothing here is called by search/build paths.
impl FloatHNSW {
    /// Walk layer 0 exactly like search() (greedy upper descent + ef pool),
    /// but with a LOCAL visited bitmap, and return:
    ///   (top-k (id,dist) results, visited node indices, per-visited-node
    ///    layer-0 adjacency as node indices)
    pub fn autopsy_walk(&self, q: &[f32], ef: usize, k: usize)
        -> (Vec<(u64, f32)>, Vec<u32>, Vec<(u32, Vec<u32>)>)
    {
        let n = self.nodes.len();
        let ep = match self.enter_point { Some(e) => e, None => return (vec![], vec![], vec![]) };
        let dfn = Self::dist_dispatch();
        let mut curr = ep;
        let num_layers = if self.have_csr { self.csr.len() } else { self.layers.len() };
        for l in (1..num_layers).rev() {
            curr = self.greedy_closest(curr, l, q, dfn);
        }
        // layer-0 ef walk with local visited
        let mut visited = vec![false; n];
        let mut candidates: BinaryHeap<(u32, u32)> = BinaryHeap::new(); // (!key, idx)
        let mut results: BinaryHeap<(u32, u32)> = BinaryHeap::new();     // (key, idx)
        let key = sort_key(dfn(self.vec_of(curr), q));
        candidates.push((!key, curr as u32));
        results.push((key, curr as u32));
        visited[curr] = true;
        while let Some((cinv, cidx)) = candidates.pop() {
            let ckey = !cinv;
            if results.len() >= ef && ckey > results.peek().unwrap().0 { break; }
            for e in self.edges_of(0, cidx as usize).iter() {
                let t = e.to as usize;
                if !visited[t] {
                    visited[t] = true;
                    let dk = sort_key(dfn(self.vec_of(t), q));
                    if results.len() < ef || dk < results.peek().unwrap().0 {
                        candidates.push((!dk, t as u32));
                        results.push((dk, t as u32));
                        if results.len() > ef { results.pop(); }
                    }
                }
            }
        }
        let mut res: Vec<(u32, u32)> = results.into_vec();
        res.sort_by_key(|&(k0, _)| k0);
        res.truncate(k);
        let topk: Vec<(u64, f32)> = res.iter().map(|&(k0, i)| (self.nodes[i as usize].id, f32::from_bits(!k0))).collect();
        let vis: Vec<u32> = (0..n as u32).filter(|&i| visited[i as usize]).collect();
        let adj: Vec<(u32, Vec<u32>)> = vis.iter().map(|&u| {
            (u, self.edges_of(0, u as usize).iter().map(|e| e.to).collect())
        }).collect();
        (topk, vis, adj)
    }

    /// id -> node index map (analysis only).
    pub fn id_index_map(&self) -> std::collections::HashMap<u64, u32> {
        self.nodes.iter().enumerate().map(|(i, nd)| (nd.id, i as u32)).collect()
    }

    /// exact vector of node index (analysis convenience; vec_of is already pub).
    pub fn vec_of_idx(&self, i: u32) -> &[f32] { self.vec_of(i as usize) }
}

impl FloatHNSW {
    /// analysis-only: layer-0 degree of node index.
    pub fn degree_of_idx(&self, i: u32) -> usize { self.edges_of(0, i as usize).len() }
    /// analysis-only: layer-0 neighbor indices of node index.
    pub fn neighbors_of_idx(&self, i: u32) -> Vec<u32> {
        self.edges_of(0, i as usize).iter().map(|e| e.to).collect()
    }
    /// analysis-only: graph dimension.
    pub fn dim_of(&self) -> usize { self.dim }
}

impl FloatHNSW {
    /// analysis-only: external id of node index.
    pub fn id_of_idx(&self, i: u32) -> u64 { self.nodes[i as usize].id }
}
