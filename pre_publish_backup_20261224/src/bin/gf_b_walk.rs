// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer
//
// gf_b_walk.rs — TRACK B B-phase-2 GATE B3: THE WALK KILL GATE (protocol
// gf-b-v1; design doc ~/yp_ann/DESIGN_GF_B_KERNEL_20261025.md — the M f32
// epilogue resolution BINDS; predictions locked B2/B3 there BEFORE any run:
// recall 0.942..0.946 @ef128, walk 125-140us; KILL = recall < 0.9425 OR
// walk >= 140us = the codec family closes, third-strike class).
//
// MISSION: the M=4 sign-voting walk (the B1/B2 estimator: M=4 1-bit
// rotations, fused plain-mean vote, int-fixed-point K1 kernel + the M f32
// 1/s_v epilogue, SC2 int-key slotting) on the SAME chassis as the banked
// champion (walk_int structure verbatim: MinHeap4 candidates, TopEf results
// [YP_MR_TOPK=1 semantics], staged 32-blocks, po ramp, worst0-frozen
// sweep, lazy eviction), SAME graph (lightfoot lfed), SAME entry
// (ypfl enter_point, single-layer), SAME verify oath (exact f32 L2 re-rank
// of the candidate band; gt100 basis; recall + recall@10 dual), SAME
// protocol as the SC4 pairs (nq10000 reps2, ef == YP_CAND cells 128/64,
// per-query wall = prep + walk + band + verify — the champion-comparable
// clock composition).
//
// THE BARS: recall@10-dual >= 0.9425 (champion banked 0.9448) AND
// walk_p50 < 140us (champion banked, mode-4 + po=32) at ef128.
//
// THE BAND LEG IS LABELED UNSOUND-CERT: the 2-bit-calibrated certificate
// (champion sv/rv) is applied to the Track-B estimator's keys — exactly the
// gf-p2b protocol (clean/band both, labeled). The CLEAN leg (exact re-rank
// of ALL candidates, no certificate) is the honest codec-quality arbiter.
//
// INTERLEAVE CELL (Phase 1, pre-reg ~/yp_ann/PREREG_INTERLEAVE_20261107.md,
// GO 2026-11-07): fixed-K multi-query interleaving (K = 1/2/4/8) at the
// QUERY-SCHEDULING layer only — K independent query state machines walk in
// ONE thread, strict round-robin (one pop step per live query per turn).
// Per-query walk semantics are UNCHANGED (own candidate heap / results /
// visited-gen); the K pop chains give the memory system K outstanding
// fetches = memory-level parallelism. YP_K=1 is byte-protocol-identical to
// the gf-b-v1 serial gate (same clock composition: prep+walk+band-verify).
// YP_GUARD=1 runs the guard (serial vs K per-query pops/evals/vskip +
// result-set fnv BIT-IDENTICAL at K=1,2,4,8) and exits 1 on any drift —
// no timing is trustworthy until the guard passes (pre-reg kill rule).
//
//
// FRONTIER-BATCH CELL (Phase 2, pre-reg
// ~/yp_ann/PREREG_FRONTIER_BATCH_20261107.md, GO 2026-11-07): the step pops
// the top-YP_P best candidates per round (p in {2,4}, default 1 = the
// serial/Phase-1 reference, VERBATIM); the p rows' edge lists chain into
// ONE staged batch sequence for the unchanged per-32-block kernel+admission
// pass; MESH 1 = a lookahead prefetch issue for round r+1's top candidates
// (visible in the widened frontier) before the round's eval; MESH 2 = the
// per-query prep runs ONCE PER BATCH (gf_b_kernel::b_prep_batch — one P
// pass, pooled buffers; b_prep is its 1-query wrapper, so all paths share
// one numeric implementation). GUARD IS RECALL-PARITY, NOT BIT-IDENTICAL
// (committing to the top-p changes visit order BY DESIGN): YP_FGUARD=1 runs
// (K,p) in {(1,1),(1,2),(1,4),(2,2)} per ef cell and requires recall within
// +/-0.001 AND pops/query within +10% of the (1,1) leg, exiting 1 else.
// The interleave YP_GUARD (bit-identical, p=1) is UNCHANGED.
//
// usage: gf_b_walk <codes_m4.u8> <sv_m4.f32> <norm.f32> <P_m4.f32> \
//                  <lfed> <payload.f32> <gt.npy> <champ_sv.f32> <champ_rv.f32> \
//                  [nq] [ep]
// env:   YP_EFS (default "128,64")  YP_REPS (2)  YP_CAND (128)  YP_GF_PFPO (32)
//        YP_BAND (1)  GF_B_CLEAN (1)  YP_DUMP_RES (1 for the determinism guard)
//        YP_K (interleave width 1/2/4/8, default 1)  YP_GUARD (1 = counter guard)
//        YP_P (frontier batch width 1/2/4, default 1)  YP_FGUARD (1 = parity guard)
//        YP_TOPM (COG 2: 1 = sorted top-M candidate/results pools, bit-identical
//        pop order; default 0 = the scalar 4-ary heaps)

use std::convert::TryInto;
use std::time::Instant;

#[path = "../gf_b_kernel.rs"]
mod gf_b_kernel;

use gf_b_kernel::{B_M, B_PLANE, B_ROW};

const E_REF: i32 = 7; // SCALE_REF = 2^7 (banked SC2 manifest; B's K
                      // coefficient 2*nr <= champion k_inv = 2nr/sv => same
                      // e_ref strictly INSIDE the headroom, asserted/query)
const SQRT_D: f32 = 11.3137085;

// ==================== the champion's pools (verbatim semantics) ============

/// 4-ary min-heap over packed-u64 words (the champion's MinHeap4).
struct MinHeap4 { a: Vec<u64> }
impl MinHeap4 {
    fn with_capacity(c: usize) -> Self { MinHeap4 { a: Vec::with_capacity(c) } }
    #[inline] fn len(&self) -> usize { self.a.len() }
    #[inline] fn is_empty(&self) -> bool { self.a.is_empty() }
    #[inline] fn peek(&self) -> Option<u64> { self.a.first().copied() }
    fn push(&mut self, v: u64) {
        let mut i = self.a.len();
        self.a.push(v);
        while i > 0 {
            let p = (i - 1) / 4;
            if self.a[p] <= v { break; }
            self.a[i] = self.a[p];
            i = p;
        }
        self.a[i] = v;
    }
    fn pop(&mut self) -> u64 {
        let top = self.a[0];
        let last = self.a.pop().unwrap();
        if !self.a.is_empty() {
            let mut i = 0usize;
            loop {
                let c0 = 4 * i + 1;
                if c0 >= self.a.len() { break; }
                let mut mc = c0;
                let mut mv = self.a[c0];
                for c in (c0 + 1)..(c0 + 4).min(self.a.len()) {
                    if self.a[c] < mv { mv = self.a[c]; mc = c; }
                }
                if mv >= last { break; }
                self.a[i] = mv;
                i = mc;
            }
            self.a[i] = last;
        }
        top
    }
}

/// MATCH-RIVALS ARM 0 (gf_mr0): textbook top-ef RESULTS pool — the exact
/// mirror-image of MinHeap4 (4-ary max-heap; peek/pop expose the WORST
/// key; drain pops descending). YP_MR_TOPK=1 semantics, the champion gate
/// arm.
struct TopEf { a: Vec<u64> }
impl TopEf {
    fn with_capacity(c: usize) -> Self { TopEf { a: Vec::with_capacity(c) } }
    #[inline] fn len(&self) -> usize { self.a.len() }
    #[inline] fn is_empty(&self) -> bool { self.a.is_empty() }
    #[inline] fn peek(&self) -> Option<u64> { self.a.first().copied() }
    fn push(&mut self, v: u64) {
        let mut i = self.a.len();
        self.a.push(v);
        while i > 0 {
            let p = (i - 1) / 4;
            if self.a[p] >= v { break; }
            self.a[i] = self.a[p];
            i = p;
        }
        self.a[i] = v;
    }
    fn pop(&mut self) -> u64 {
        let top = self.a[0];
        let last = self.a.pop().unwrap();
        if !self.a.is_empty() {
            let mut i = 0usize;
            loop {
                let c0 = 4 * i + 1;
                if c0 >= self.a.len() { break; }
                let mut mc = c0;
                let mut mv = self.a[c0];
                for c in (c0 + 1)..(c0 + 4).min(self.a.len()) {
                    if self.a[c] > mv { mv = self.a[c]; mc = c; }
                }
                if mv <= last { break; }
                self.a[i] = mv;
                i = mc;
            }
            self.a[i] = last;
        }
        top
    }
}

#[inline(always)]
fn ku_of(k: i64) -> u32 { ((k as i32) as u32) ^ 0x8000_0000 }

// ==================== COG 2: the sorted top-M (CAGRA arXiv:2308.15136) ===
//
// Replaces the per-candidate scalar 4-ary heap push with ONE sorted merge
// per round. Words are UNIQUE — (ku << 32) | node_id, id unique per pool —
// so the 4-ary min-heap pops in EXACT ascending word order and the mirror
// max-heap (TopEf) in exact descending word order. A sorted array therefore
// reproduces the heap's pop/peek sequences BIT-IDENTICALLY: the selection
// rule stays exact best-first (no approximation anywhere). Pops are lazy
// (head offset, compacted on the next merge), so a pop round costs O(1);
// the round's admissions are collected unsorted and merge once (CAGRA's
// sorted top-M shape, batch insert instead of scalar heap sift-up).
struct TopM {
    a: Vec<u64>,      // ascending by word; valid window [head, head+len)
    head: usize,      // lazy-pop offset, compacted on merge
    len: usize,       // logical length
    scratch: Vec<u64>, // merge target (pooled, swapped with a)
    cap: usize,       // hard cap on logical len; overflow dropped from the
                       // TOP (max side) — the results-pool eviction semantics
}

impl TopM {
    fn with_capacity(c: usize) -> Self {
        TopM { a: Vec::with_capacity(c), head: 0, len: 0,
               scratch: Vec::with_capacity(c), cap: 0 }
    }
    #[inline] fn len(&self) -> usize { self.len }
    #[inline] fn is_empty(&self) -> bool { self.len == 0 }
    #[inline] fn peek_min(&self) -> Option<u64> {
        if self.len == 0 { None } else { Some(self.a[self.head]) }
    }
    #[inline] fn peek_max(&self) -> Option<u64> {
        if self.len == 0 { None } else { Some(self.a[self.head + self.len - 1]) }
    }
    #[inline] fn pop_min(&mut self) -> u64 {
        let v = self.a[self.head];
        self.head += 1;
        self.len -= 1;
        v
    }
    fn clear(&mut self) { self.head = 0; self.len = 0; }

    /// Merge a SORTED-ascending batch into the pool (one linear pass,
    /// compacting lazy pops), enforcing `cap` from the max side. The
    /// exclusive owner may pass an unsorted batch ONLY via sort_unstable
    /// first (the walk does exactly that for the candidate pool).
    fn merge_sorted(&mut self, batch: &[u64]) {
        if self.head == 0 && batch.is_empty() { return; }
        let (lo, hi) = (self.head, self.head + self.len);
        let total = self.len + batch.len();
        self.scratch.clear();
        self.scratch.reserve(total);
        let a = &self.a;
        let (mut i, mut j) = (lo, 0usize);
        while i < hi && j < batch.len() {
            if a[i] <= batch[j] { self.scratch.push(a[i]); i += 1; }
            else { self.scratch.push(batch[j]); j += 1; }
        }
        while i < hi { self.scratch.push(a[i]); i += 1; }
        while j < batch.len() { self.scratch.push(batch[j]); j += 1; }
        let keep = if self.cap > 0 { self.cap.min(self.scratch.len()) }
                   else { self.scratch.len() };
        if keep < self.scratch.len() {
            // cap exceeded: keep the SMALLEST `keep` (scratch ascending — the
            // largest words drop off the max side == TopEf eviction pops)
            self.a.clear();
            self.a.extend_from_slice(&self.scratch[..keep]);
            self.scratch.clear();
        } else {
            std::mem::swap(&mut self.a, &mut self.scratch);
            self.scratch.clear(); // the old a returns to the pool empty
        }
        self.head = 0;
        self.len = self.a.len();
    }
}

struct Lcg(u64);
impl Lcg {
    fn next_n(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % n
    }
}

fn read_f32(path: &str) -> Vec<f32> {
    std::fs::read(path).expect("read f32 file").chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn read_npy_i64(path: &str) -> Vec<Vec<i64>> {
    let b = std::fs::read(path).expect(path);
    assert_eq!(&b[0..6], b"\x93NUMPY", "not npy");
    let major = b[6];
    let (hlen, hstart) = if major == 1 {
        (u16::from_le_bytes([b[8], b[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12)
    };
    let header = String::from_utf8_lossy(&b[hstart..hstart + hlen]).to_string();
    assert!(header.contains("'<i8'"), "gt must be <i8");
    let shape: Vec<usize> = {
        let s = header.split("'shape':").nth(1).unwrap()
            .split('(').nth(1).unwrap().split(')').next().unwrap();
        s.split(',').filter_map(|t| t.trim().parse().ok()).collect()
    };
    let data = &b[hstart + hlen..];
    let (nr, nc) = (shape[0], shape[1]);
    assert!(data.len() >= nr * nc * 8, "npy data short");
    let mut out = vec![vec![0i64; nc]; nr];
    for r in 0..nr {
        for c in 0..nc {
            let o = (r * nc + c) * 8;
            out[r][c] = i64::from_le_bytes(data[o..o + 8].try_into().unwrap());
        }
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn prefetch<T>(p: *const T) {
    // the champion's P36 prefetch (rabitq.rs) verbatim
    core::arch::asm!("prfm pldl1keep, [{}]", in(reg) p, options(nostack, preserves_flags));
}
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch<T>(p: *const T) {
    std::arch::x86_64::_mm_prefetch(p as *const i8, std::arch::x86_64::_MM_HINT_T0);
}
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
unsafe fn prefetch(_p: *const u8) {}

/// The B factors row: [0..16) sv 4x f32 | [16..20) NR2 i32 | [20..24) C i32
/// | [24..32) zero pad. 64B codes (separate array, the kernel's gather
/// target) + this 32B row = the design doc's 2-line 92B-class payload
/// (nr folded OFFLINE into C = max(1, round(2*nr*2^10)); sv > 0 asserted).
const FROW: usize = 32;

struct Factors { buf: Vec<u8>, n: usize }
impl Factors {
    #[inline(always)]
    fn sv(&self, t: usize) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr().add(t * FROW) as *const f32, B_M) }
    }
    #[inline(always)]
    fn nr2(&self, t: usize) -> i32 {
        i32::from_le_bytes(self.buf[t * FROW + 16..t * FROW + 20].try_into().unwrap())
    }
    #[inline(always)]
    fn c(&self, t: usize) -> i32 {
        i32::from_le_bytes(self.buf[t * FROW + 20..t * FROW + 24].try_into().unwrap())
    }
}

// ==================== the M=4 B-walk (the walk_int chassis, B scoring) ====

struct WalkOut {
    res: Vec<(u64, f32)>, // (node, rank-key f32 = K / 2^E_REF) — the gate shape
    pops: u64,
    evals: u64,
    vskip: u64,
}

/// The walk as a resumable state machine (the interleave cell, Phase 1):
/// the body below is VERBATIM the serial while-loop of gf-b-v1, split into
/// enter() (entry eval + push) / step() (ONE pop iteration) / finish()
/// (TopEf drain). `step` touches ONLY this query's own candidate heap,
/// results heap, visited-gen buffer and scratch — so K states walked in
/// strict round-robin produce bit-identical per-query walks (guard: YP_GUARD).
struct BWalk<'a> {
    codes: &'a [u8],
    factors: &'a Factors,
    lf: &'a pams::rabitq::LfEdges,
    gamma: f64,
    cm_pre: f32,
    po: usize,
    // FRONTIER-BATCH CELL: top-p pops per round (1 = the serial reference).
    p: usize,
    // COG 2: YP_TOPM=1 swaps the scalar 4-ary heaps for the sorted top-M
    // (bit-identical pop order — words unique, see TopM).
    topm: bool,
    nr2_max: f64,
    nr_max: f64,
    nr_q: f32,
    ef: usize,
    candidates: MinHeap4,
    results: TopEf,
    candidates_tm: TopM,
    results_tm: TopM,
    // COG 2 round batches: cand = the whole round's admissions (merged
    // once, after the last block); res = one block's (already ascending).
    cand_batch: Vec<u64>,
    res_batch: Vec<u64>,
    visited: Vec<u32>,
    gen: u32,
    edge_buf: Vec<u32>,
    seg: Vec<usize>,
    out4: [i32; 32 * 4],
    // x86/non-SIMD dispatch needs the canonical i16 tables (fallback +
    // fidelity reference); built ONCE per query at enter(), not per block.
    #[cfg(any(target_arch = "x86_64", not(target_arch = "aarch64")))]
    t_all: Box<[[i16; 512]; B_M]>,
    pops: u64,
    evals: u64,
    vskip: u64,
    done: bool,
    trace: bool,
}

impl<'a> BWalk<'a> {
    fn new(codes: &'a [u8], factors: &'a Factors, lf: &'a pams::rabitq::LfEdges,
           po: usize, p: usize, topm: bool, nr2_max: f64, nr_max: f64,
           n: usize) -> Self {
        let lf_k = lf.k;
        BWalk {
            codes, factors, lf,
            gamma: 0.0, cm_pre: 0.0, po, p, topm, nr2_max, nr_max, nr_q: 0.0, ef: 0,
            candidates: MinHeap4::with_capacity(64),
            results: TopEf::with_capacity(64),
            candidates_tm: TopM::with_capacity(64),
            results_tm: TopM::with_capacity(64),
            cand_batch: Vec::with_capacity(64),
            res_batch: Vec::with_capacity(32),
            visited: vec![0u32; n],
            gen: 0,
            edge_buf: Vec::with_capacity(lf_k),
            seg: Vec::with_capacity(lf_k.div_ceil(32)),
            out4: [0i32; 32 * 4],
            #[cfg(any(target_arch = "x86_64", not(target_arch = "aarch64")))]
            t_all: Box::new([[0i16; 512]; B_M]),
            pops: 0, evals: 0, vskip: 0,
            done: true,
            trace: std::env::var("GF_B_TRACE").map(|v| v == "1").unwrap_or(false),
        }
    }

    /// Per-query (re)start: the SCALE_REF headroom assert + the entry eval,
    /// VERBATIM the head of the serial b_walk. The visited buffer is reused
    /// across queries via the generation counter (same scheme as the shared
    /// array in the serial gate; each state's gen is private, so interleaved
    /// queries never see each other's marks).
    fn enter(&mut self, bp: &gf_b_kernel::BQPrep, gamma: f64, cm_pre: f32,
             ep: usize, nr_q: f32, ef: usize) {
        let scale = (1i64 << E_REF) as f64;
        // the SCALE_REF headroom safety net (sc2_prep verbatim shape; B's
        // coefficient is 2*nr with |est_cos| <= 2.0 safety)
        let rank_span = self.nr2_max + 2.0 * (2.0 * self.nr_max) * (nr_q as f64) * 2.0;
        assert!(rank_span * scale < (1u64 << 31) as f64,
            "gf_b SCALE_REF=2^{E_REF} headroom exceeded (nr_q={nr_q})");
        self.gen += 1;
        if self.gen == 0 { self.visited.fill(0); self.gen = 1; }
        self.gamma = gamma; self.cm_pre = cm_pre; self.nr_q = nr_q; self.ef = ef;
        self.candidates.a.clear();
        self.results.a.clear();
        if self.topm {
            self.candidates_tm.clear();
            self.results_tm.clear();
            self.results_tm.cap = ef; // eviction cap (the ef-bound results pool)
            self.cand_batch.clear();
            self.res_batch.clear();
        }
        self.pops = 0; self.evals = 0; self.vskip = 0; self.done = false;
        #[cfg(any(target_arch = "x86_64", not(target_arch = "aarch64")))]
        for m in 0..B_M {
            self.t_all[m][..256].copy_from_slice(&bp.thi[m]);
            self.t_all[m][256..].copy_from_slice(&bp.tlo[m]);
        }
        // Entry: ONE int key for both pools (the champion's B-walk analog).
        let mut di4 = [0i32; B_M];
        for m in 0..B_M {
            let mut one = [0i32; 1];
            gf_b_kernel::dot_b_rows_scalar(self.codes, &[ep as u32], B_ROW, m * B_PLANE,
                                           B_PLANE, &bp.thi[m], &bp.tlo[m], &mut one);
            di4[m] = one[0];
        }
        let mut fused = 0f32;
        for m in 0..B_M {
            fused += (di4[m] - bp.sq[m]) as f32 * (cm_pre / self.factors.sv(ep)[m]);
        }
        let ke = self.factors.nr2(ep) as i64
            - (gamma * self.factors.c(ep) as f64 * fused as f64).round() as i64;
        let w0 = (ku_of(ke) as u64) << 32 | ep as u64;
        if self.topm {
            self.candidates_tm.merge_sorted(&[w0]);
            self.results_tm.merge_sorted(&[w0]);
        } else {
            self.candidates.push(w0);
            self.results.push(w0);
        }
        self.visited[ep] = self.gen;
        self.pops = 1;
    }

    /// ONE pop ROUND — VERBATIM the body of the serial 'walk loop at p=1;
    /// YP_P>1 = the FRONTIER-BATCH cell (pre-reg
    /// PREREG_FRONTIER_BATCH_20261107): pop up to p best candidates, the
    /// TERMINAL CHECK running per popped word (ascending key) BEFORE any of
    /// the round's expansions/inserts — the expansion set is the maximal
    /// terminal-passing prefix of the top-p. The p rows' edge lists chain
    /// into ONE staged batch sequence (seg ends per 32-block of EACH
    /// original row) for the UNCHANGED per-block kernel+admission pass;
    /// MESH 1 issues round r+1's lookahead prefetches after the pops.
    /// `done` latches on the terminal check or an empty heap.
    fn step(&mut self, bp: &gf_b_kernel::BQPrep) {
        if self.topm { self.step_topm(bp); } else { self.step_heap(bp); }
    }

    /// COG 2 — the SAME pop round with the sorted top-M pools (YP_TOPM=1).
    /// Bit-identical to step_heap BY CONSTRUCTION: words are unique, so the
    /// heaps pop in exact word order and the sorted arrays reproduce that
    /// order exactly; admissions are collected per round and merged once
    /// (the scalar per-candidate heap sift-up is the walk's insert bottleneck
    // — the frontier-batch cell's diagnosed killer — and is gone here).
    fn step_topm(&mut self, bp: &gf_b_kernel::BQPrep) {
        if self.done { return; }
        if self.candidates_tm.is_empty() { self.done = true; return; }
        let codes = self.codes;
        let lf = self.lf;
        self.edge_buf.clear();
        self.seg.clear();
        self.cand_batch.clear();
        let mut n_exp = 0usize;
        for _ in 0..self.p {
            let Some(cword) = self.candidates_tm.peek_min() else { break };
            let cku = (cword >> 32) as u32;
            let cidx = (cword & 0xFFFF_FFFF) as usize;
            // TERMINAL CHECK FIRST — verbatim the heap path's order/semantics
            // (per popped word, against the PRE-ROUND results pool).
            if self.results_tm.len() >= self.ef
                && cku > (self.results_tm.peek_max().unwrap() >> 32) as u32 {
                if self.trace {
                    eprintln!("[trace] TERMINATE at pop={} cku={cku:#x} worst={:#x} res_len={}",
                        self.pops + n_exp as u64, self.results_tm.peek_max().unwrap() >> 32, self.results_tm.len());
                }
                self.done = true;
                break;
            }
            let cword = self.candidates_tm.pop_min();
            debug_assert_eq!(cidx, (cword & 0xFFFF_FFFF) as usize);
            if self.trace && (self.pops + n_exp as u64) < 40 {
                eprintln!("[trace] pop#{} node={cidx} key={} res={}/{} worst={} queue={}",
                    self.pops + n_exp as u64,
                    ((cku ^ 0x8000_0000) as i32),
                    self.results_tm.len(), self.ef,
                    ((self.results_tm.peek_max().unwrap() >> 32) as u32 ^ 0x8000_0000) as i32,
                    self.candidates_tm.len());
            }
            let cedges: &[u32] = lf.edges(cidx);
            if !cedges.is_empty() {
                unsafe { prefetch(cedges.as_ptr()) };
            }
            for &to in cedges.iter().take(4) {
                unsafe { prefetch(codes.as_ptr().add(to as usize * B_ROW)) };
            }
            let deg = cedges.len();

            // ---- STAGE (verbatim: visited-mark at stage time, seg ends per
            // 32-block of the ORIGINAL row, appended to the round's batch).
            for (pos, &to) in cedges.iter().enumerate() {
                let t = to as usize;
                if self.visited[t] != self.gen {
                    self.visited[t] = self.gen;
                    self.edge_buf.push(to);
                }
                if pos % 32 == 31 || pos + 1 == deg {
                    self.seg.push(self.edge_buf.len());
                }
            }
            n_exp += 1;
        }
        if n_exp == 0 { return; } // terminal latched on the round's first pop
        let nstaged = self.edge_buf.len();
        self.evals += nstaged as u64;
        self.pops += n_exp as u64;

        // ---- MESH 1 (verbatim shape): the pool's next-best words — the
        // sorted window IS next-best-first, so take() is exact-order here.
        if self.p > 1 {
            let nl = self.candidates_tm.len().min(21);
            for w in self.candidates_tm.a[self.candidates_tm.head..].iter().take(nl) {
                unsafe { prefetch(codes.as_ptr().add((w & 0xFFFF_FFFF) as usize * B_ROW)) };
            }
            for w in self.candidates_tm.a[self.candidates_tm.head..].iter().take(nl.min(5)) {
                let e = lf.edges((w & 0xFFFF_FFFF) as usize);
                if !e.is_empty() { unsafe { prefetch(e.as_ptr()) }; }
            }
        }

        if self.po > 0 {
            for &id in self.edge_buf.iter().take(self.po) {
                unsafe { prefetch(codes.as_ptr().add(id as usize * B_ROW)) };
            }
        }

        let factors = self.factors;
        // ---- EVAL + ADMISSION per 32-block: IDENTICAL kernel pass; only the
        // pool inserts change — admissions land in the round batches (res is
        // one block's worth, already ascending = sorted by (ku, id); cand
        // accumulates across blocks and is sorted once after the last).
        let mut seg_start = 0usize;
        for si in 0..self.seg.len() {
            let seg_end = self.seg[si];
            if seg_end == seg_start {
                self.vskip += 1;
                continue;
            }
            let mut adm: [(u32, u32); 32] = [(0, 0); 32]; // (ku, node)
            let mut nad = 0usize;
            let mut ci = seg_start;
            while ci < seg_end {
                let cnt = (seg_end - ci).min(8);
                let ids8 = &self.edge_buf[ci..ci + cnt];
                unsafe {
                    #[cfg(target_arch = "aarch64")]
                    gf_b_kernel::dot_b_batch(&bp.preps, codes, ids8, B_ROW, B_PLANE, &mut self.out4);
                    #[cfg(target_arch = "x86_64")]
                    gf_b_kernel::dot_b_batch_x86(&bp.preps, &self.t_all, codes, ids8, B_ROW, B_PLANE, &mut self.out4);
                    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                    gf_b_kernel::dot_b_batch(&bp.preps, &self.t_all, codes, ids8, B_ROW, B_PLANE, &mut self.out4);
                }
                for j in 0..cnt {
                    let id = ids8[j];
                    let t = id as usize;
                    let sv = factors.sv(t);
                    let mut fused = 0f32;
                    for m in 0..B_M {
                        fused += (self.out4[j * 4 + m] - bp.sq[m]) as f32 * (self.cm_pre / sv[m]);
                    }
                    let k = factors.nr2(t) as i64
                        - (self.gamma * factors.c(t) as f64 * fused as f64).round() as i64;
                    adm[nad] = (ku_of(k), id);
                    nad += 1;
                }
                ci += cnt;
            }
            adm[..nad].sort_unstable_by(|x, y| x.0.cmp(&y.0));
            let len0 = self.results_tm.len();
            let w0ku = (self.results_tm.peek_max().unwrap() >> 32) as u32;
            let mut nres = 0usize;
            self.res_batch.clear();
            for &(ku, t) in adm.iter().take(nad) {
                let cur = len0 + nres;
                // tau = 0: res_ok == cand_ok verbatim (one condition, both)
                let ok = cur < self.ef || ku < w0ku;
                if !ok { break; }
                let w = (ku as u64) << 32 | t as u64;
                self.cand_batch.push(w);
                self.res_batch.push(w);
                nres += 1;
            }
            // res_batch is ascending already; the merge enforces the ef cap
            // from the max side == the heap path's eviction pops.
            self.results_tm.merge_sorted(&self.res_batch);
            seg_start = seg_end;
        }
        // ---- COG 2: ONE sorted merge per round for the candidate pool
        // (sort_unstable on the concatenated per-block ascending runs).
        self.cand_batch.sort_unstable();
        let batch = std::mem::take(&mut self.cand_batch);
        self.candidates_tm.merge_sorted(&batch);
        self.cand_batch = batch;
    }

    fn step_heap(&mut self, bp: &gf_b_kernel::BQPrep) {
        if self.done { return; }
        if self.candidates.is_empty() { self.done = true; return; }
        let codes = self.codes;
        let lf = self.lf;
        self.edge_buf.clear();
        self.seg.clear();
        let mut n_exp = 0usize;
        for _ in 0..self.p {
            let Some(cword) = self.candidates.peek() else { break };
            let cku = (cword >> 32) as u32;
            let cidx = (cword & 0xFFFF_FFFF) as usize;
            // TERMINAL CHECK FIRST (the champion's HOPS order) — evaluated
            // per popped word against the PRE-ROUND results pool (the round
            // commits to the top-p before seeing its own inserts — the
            // mechanism; the visit-order change is the guard's EXPECTED
            // effect, capped by the pre-reg's recall/pops bounds).
            if self.results.len() >= self.ef && cku > (self.results.peek().unwrap() >> 32) as u32 {
                if self.trace {
                    eprintln!("[trace] TERMINATE at pop={} cku={cku:#x} worst={:#x} res_len={}",
                        self.pops + n_exp as u64, self.results.peek().unwrap() >> 32, self.results.len());
                }
                self.done = true;
                break;
            }
            let cword = self.candidates.pop();
            debug_assert_eq!(cidx, (cword & 0xFFFF_FFFF) as usize);
            if self.trace && (self.pops + n_exp as u64) < 40 {
                eprintln!("[trace] pop#{} node={cidx} key={} res={}/{} worst={} queue={}",
                    self.pops + n_exp as u64,
                    ((cku ^ 0x8000_0000) as i32),
                    self.results.len(), self.ef,
                    ((self.results.peek().unwrap() >> 32) as u32 ^ 0x8000_0000) as i32,
                    self.candidates.len());
            }
            let cedges: &[u32] = lf.edges(cidx);
            if !cedges.is_empty() {
                unsafe { prefetch(cedges.as_ptr()) };
            }
            for &to in cedges.iter().take(4) {
                unsafe { prefetch(codes.as_ptr().add(to as usize * B_ROW)) };
            }
            let deg = cedges.len();

            // ---- STAGE (verbatim SC0/SC2-c): visited-mark at stage time,
            // seg ends per 32-block of the ORIGINAL row — APPENDED to the
            // round's shared edge_buf/seg, so the p rows form one batch
            // sequence for the per-block pass below.
            for (pos, &to) in cedges.iter().enumerate() {
                let t = to as usize;
                if self.visited[t] != self.gen {
                    self.visited[t] = self.gen;
                    self.edge_buf.push(to);
                }
                if pos % 32 == 31 || pos + 1 == deg {
                    self.seg.push(self.edge_buf.len());
                }
            }
            n_exp += 1;
        }
        if n_exp == 0 { return; } // terminal latched on the round's first pop
        let nstaged = self.edge_buf.len();
        self.evals += nstaged as u64;
        self.pops += n_exp as u64;

        // ---- MESH REQUIREMENT 1 — LOOKAHEAD ISSUE: round r+1's top
        // candidates are knowable NOW — the widened frontier (the candidate
        // heap after the p pops, next-best first; soon-to-be-inserted
        // children only improve on it). Prefetch their code rows + edge
        // rows BEFORE the round's own eval, in the po=32 ramp style. The
        // 4-ary heap's root neighbourhood (root + children + grandchildren)
        // approximates the top-p (hints only — a miss costs nothing but the
        // issue). p==1 keeps the serial prefetch shape (children-only po
        // ramp below) — the Phase-1 reference is untouched.
        if self.p > 1 {
            let nl = self.candidates.a.len().min(21);
            for w in self.candidates.a.iter().take(nl) {
                unsafe { prefetch(codes.as_ptr().add((w & 0xFFFF_FFFF) as usize * B_ROW)) };
            }
            for w in self.candidates.a.iter().take(nl.min(5)) {
                let e = lf.edges((w & 0xFFFF_FFFF) as usize);
                if !e.is_empty() { unsafe { prefetch(e.as_ptr()) }; }
            }
        }

        if self.po > 0 {
            for &id in self.edge_buf.iter().take(self.po) {
                unsafe { prefetch(codes.as_ptr().add(id as usize * B_ROW)) };
            }
        }

        let factors = self.factors;
        // ---- EVAL + ADMISSION per 32-block: the K1 kernel over batch-8
        // lanes (all 4 rotations), the M f32 FMA 1/s_v epilogue + f64 K
        // recon per lane, ascending sort, worst0-frozen sweep, lazy eviction.
        let mut seg_start = 0usize;
        for si in 0..self.seg.len() {
            let seg_end = self.seg[si];
            if seg_end == seg_start {
                self.vskip += 1;
                continue;
            }
            let mut adm: [(u32, u32); 32] = [(0, 0); 32]; // (ku, node)
            let mut nad = 0usize;
            let mut ci = seg_start;
            while ci < seg_end {
                let cnt = (seg_end - ci).min(8);
                let ids8 = &self.edge_buf[ci..ci + cnt];
                unsafe {
                    #[cfg(target_arch = "aarch64")]
                    gf_b_kernel::dot_b_batch(&bp.preps, codes, ids8, B_ROW, B_PLANE, &mut self.out4);
                    #[cfg(target_arch = "x86_64")]
                    gf_b_kernel::dot_b_batch_x86(&bp.preps, &self.t_all, codes, ids8, B_ROW, B_PLANE, &mut self.out4);
                    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                    gf_b_kernel::dot_b_batch(&bp.preps, &self.t_all, codes, ids8, B_ROW, B_PLANE, &mut self.out4);
                }
                for j in 0..cnt {
                    let id = ids8[j];
                    let t = id as usize;
                    let sv = factors.sv(t);
                    let mut fused = 0f32;
                    for m in 0..B_M {
                        fused += (self.out4[j * 4 + m] - bp.sq[m]) as f32 * (self.cm_pre / sv[m]);
                    }
                    let k = factors.nr2(t) as i64
                        - (self.gamma * factors.c(t) as f64 * fused as f64).round() as i64;
                    adm[nad] = (ku_of(k), id);
                    nad += 1;
                }
                ci += cnt;
            }
            adm[..nad].sort_unstable_by(|x, y| x.0.cmp(&y.0));
            let len0 = self.results.len();
            let w0ku = (self.results.peek().unwrap() >> 32) as u32;
            let mut nres = 0usize;
            for &(ku, t) in adm.iter().take(nad) {
                let cur = len0 + nres;
                let res_ok = cur < self.ef || ku < w0ku;
                let cand_ok = cur < self.ef || ku < w0ku; // tau = 0 (YP_TAU unset)
                if !res_ok && !cand_ok { break; }
                if cand_ok {
                    self.candidates.push((ku as u64) << 32 | t as u64);
                }
                if res_ok {
                    self.results.push((ku as u64) << 32 | t as u64);
                    nres += 1;
                }
            }
            while self.results.len() > self.ef {
                self.results.pop();
            }
            seg_start = seg_end;
        }
    }

    /// Drain the results pool (TopEf pops DESCENDING, worst first; the gate
    /// re-sorts by key). Also clears the candidate heap so the state can be
    /// pooled and re-entered (a terminal walk leaves candidates behind).
    fn finish(&mut self) -> WalkOut {
        let scale = (1i64 << E_REF) as f64;
        let mut res: Vec<(u64, f32)> = Vec::with_capacity(self.results.len());
        if self.topm {
            // drain max-first == TopEf's exact pop order (words unique — the
            // sorted window iterated in reverse IS the max-heap drain).
            for idx in (self.results_tm.head..self.results_tm.head + self.results_tm.len()).rev() {
                let w = self.results_tm.a[idx];
                let ku = (w >> 32) as u32;
                let k = (ku ^ 0x8000_0000) as i32;
                res.push((w & 0xFFFF_FFFF, (k as f64 / scale) as f32));
            }
            self.candidates_tm.clear();
            self.cand_batch.clear();
        } else {
            while !self.results.is_empty() {
                let w = self.results.pop();
                let ku = (w >> 32) as u32;
                let k = (ku ^ 0x8000_0000) as i32;
                res.push((w & 0xFFFF_FFFF, (k as f64 / scale) as f32));
            }
            self.candidates.a.clear();
        }
        WalkOut { res, pops: self.pops, evals: self.evals, vskip: self.vskip }
    }
}

/// The SERIAL single-query walk — gf-b-v1 semantics via the same BWalk
/// state machine driven to completion in one query's thread of control.
/// Kept as the GUARD's independent reference: the interleaved machinery
/// must reproduce its per-query counters and result sets bit-identically.
#[allow(clippy::too_many_arguments)]
fn b_walk(codes: &[u8], factors: &Factors, lf: &pams::rabitq::LfEdges,
          bp: &gf_b_kernel::BQPrep, gamma: f64, cm_pre: f32, ep: usize,
          ef: usize, po: usize, nr2_max: f64, nr_max: f64, nr_q: f32) -> WalkOut {
    let n = codes.len() / B_ROW;
    let mut w = BWalk::new(codes, factors, lf, po, 1, false, nr2_max, nr_max, n);
    w.enter(bp, gamma, cm_pre, ep, nr_q, ef);
    while !w.done { w.step(bp); }
    w.finish()
}

// ==================== the K-way interleaved driver (Phase 1) ===============

/// A chunk batch: (state, per-query prep, the raw f32 query, nr_q).
type QBatch<'a> = Vec<(BWalk<'a>, gf_b_kernel::BQPrep, Vec<f32>, f32)>;

/// Owns the pool of up to 8 walk states (each with its own visited buffer,
/// so no per-chunk n-sized zeroing) and builds per-chunk batches: parse q,
/// b_prep, enter the state. The timed path and the guard share this so the
/// guard covers the exact production sequencing.
struct Chunker<'a> {
    codes: &'a [u8],
    factors: &'a Factors,
    lf: &'a pams::rabitq::LfEdges,
    p_mat: &'a [f32],
    qbytes: &'a [u8],
    ep: usize,
    po: usize,
    p: usize,
    topm: bool,
    nr2_max: f64,
    nr_max: f64,
    d: usize,
    pool: Vec<Option<BWalk<'a>>>,
    // MESH 2: the batch's BQPrep buffers pool here across chunks (refilled
    // in place by b_prep_batch — no per-query allocs on the timed path).
    prep_sink: Vec<gf_b_kernel::BQPrep>,
}

impl<'a> Chunker<'a> {
    fn new(codes: &'a [u8], factors: &'a Factors, lf: &'a pams::rabitq::LfEdges,
           p_mat: &'a [f32], qbytes: &'a [u8], ep: usize, po: usize, p: usize,
           topm: bool, nr2_max: f64, nr_max: f64, d: usize) -> Self {
        Chunker { codes, factors, lf, p_mat, qbytes, ep, po, p, topm, nr2_max, nr_max, d,
                  pool: (0..8).map(|_| None).collect(),
                  prep_sink: Vec::with_capacity(8) }
    }

    fn next_batch(&mut self, qi0: usize, chunk: usize, ef: usize) -> QBatch<'a> {
        let n = self.codes.len() / B_ROW;
        let parse_q = |qi: usize| -> Vec<f32> {
            self.qbytes[qi * self.d * 4..(qi + 1) * self.d * 4]
                .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        if chunk == 1 {
            // the SERIAL K=1 reference path, verbatim: per-query b_prep.
            let q = parse_q(qi0);
            let (bp, nr_q) = gf_b_kernel::b_prep(&q, self.p_mat);
            let gamma = nr_q as f64 * 2f64.powi(E_REF - 10);
            let cm_pre = 1.0 / (B_M as f32 * (1i64 << bp.p_sel) as f32 * SQRT_D);
            let mut w = self.pool[0].take()
                .unwrap_or_else(|| BWalk::new(self.codes, self.factors, self.lf,
                                              self.po, self.p, self.topm, self.nr2_max, self.nr_max, n));
            w.enter(&bp, gamma, cm_pre, self.ep, nr_q, ef);
            return vec![(w, bp, q, nr_q)];
        }
        // MESH 2 — SHARED PREP: ONE b_prep_batch pass for the whole chunk.
        let qs: Vec<Vec<f32>> = (0..chunk).map(|j| parse_q(qi0 + j)).collect();
        let qrefs: Vec<&[f32]> = qs.iter().map(|q| q.as_slice()).collect();
        let nr_qs = gf_b_kernel::b_prep_batch(&qrefs, self.p_mat, &mut self.prep_sink);
        let mut bps: Vec<gf_b_kernel::BQPrep> = self.prep_sink.drain(..).collect();
        let mut batch: QBatch<'a> = Vec::with_capacity(chunk);
        for (j, q) in qs.into_iter().enumerate() {
            let bp = bps.remove(0);
            let nr_q = nr_qs[j];
            let gamma = nr_q as f64 * 2f64.powi(E_REF - 10);
            let cm_pre = 1.0 / (B_M as f32 * (1i64 << bp.p_sel) as f32 * SQRT_D);
            let mut w = self.pool[j].take()
                .unwrap_or_else(|| BWalk::new(self.codes, self.factors, self.lf,
                                              self.po, self.p, self.topm, self.nr2_max, self.nr_max, n));
            w.enter(&bp, gamma, cm_pre, self.ep, nr_q, ef);
            batch.push((w, bp, q, nr_q));
        }
        batch
    }

    fn return_batch(&mut self, batch: QBatch<'a>) {
        for (j, (w, bp, _q, _nrq)) in batch.into_iter().enumerate() {
            self.pool[j] = Some(w);
            self.prep_sink.push(bp); // the prep buffers return to the pool
        }
    }
}

/// STRICT ROUND-ROBIN: one pop step per live query per turn, query 0 first
/// (the pre-reg's deterministic order). Scheduling only — no walk decision
/// is ever shared across queries.
fn run_batch(batch: &mut QBatch) {
    while batch.iter().any(|b| !b.0.done) {
        for (w, bp, _q, _nrq) in batch.iter_mut() {
            if !w.done { w.step(bp); }
        }
    }
}

/// fnv over the result set (len + (id, key-bits) stream) — the guard's
/// per-query result identity (the RESDUMP mixing, factored out).
fn res_fnv(res: &[(u64, f32)]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |b: u8| { h ^= b as u64; h = h.wrapping_mul(0x0000_0100_0000_01b3); };
    for b in (res.len() as u64).to_le_bytes() { mix(b); }
    for &(id, k) in res {
        for b in id.to_le_bytes() { mix(b); }
        for b in k.to_bits().to_le_bytes() { mix(b); }
    }
    h
}

/// THE GUARD (YP_GUARD=1, mandatory before any timing is trusted): for every
/// ef cell, per query compare (pops, evals, vskip, result-set fnv) between
/// the serial b_walk reference and the K-interleaved machinery at
/// K = 1, 2, 4, 8. ANY drift = implementation bug = pre-reg kill rule; the
/// process exits 1 and timing is forbidden. Pass exits 0.
#[allow(clippy::too_many_arguments)]
fn run_guard(codes: &[u8], factors: &Factors, lf: &pams::rabitq::LfEdges,
             p_mat: &[f32], qbytes: &[u8], ep: usize, ef_ladder: &[usize],
             nq: usize, po: usize, nr2_max: f64, nr_max: f64, d: usize,
             topm: bool) {
    eprintln!("=== [gf_b] INTERLEAVE GUARD: serial (scalar heaps) vs K per-query (pops, evals, vskip, res-fnv) \
               BIT-IDENTICAL at K=1,2,4,8 — nq={nq} po={po} ep={ep} topm={topm} ===");
    let mut all_pass = true;
    for &ef in ef_ladder {
        // leg A: the serial reference, query by query
        let mut serial: Vec<(u64, u64, u64, u64)> = Vec::with_capacity(nq);
        for qi in 0..nq {
            let q: Vec<f32> = qbytes[qi * d * 4..(qi + 1) * d * 4]
                .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let (bp, nr_q) = gf_b_kernel::b_prep(&q, p_mat);
            let gamma = nr_q as f64 * 2f64.powi(E_REF - 10);
            let cm_pre = 1.0 / (B_M as f32 * (1i64 << bp.p_sel) as f32 * SQRT_D);
            let wo = b_walk(codes, factors, lf, &bp, gamma, cm_pre, ep, ef, po,
                            nr2_max, nr_max, nr_q);
            serial.push((wo.pops, wo.evals, wo.vskip, res_fnv(&wo.res)));
        }
        // leg B: the interleaved machinery at K
        for k in [1usize, 2, 4, 8] {
            // COG 2: with YP_TOPM=1 this leg runs the sorted top-M pools, so
            // the guard DIRECTLY proves top-M bit-identical to the scalar
            // heaps (leg A is always the heap reference).
            let mut chunker = Chunker::new(codes, factors, lf, p_mat, qbytes,
                                           ep, po, 1, topm, nr2_max, nr_max, d);
            let mut got: Vec<(u64, u64, u64, u64)> = Vec::with_capacity(nq);
            let mut qi = 0usize;
            while qi < nq {
                let chunk = (nq - qi).min(k);
                let mut batch = chunker.next_batch(qi, chunk, ef);
                run_batch(&mut batch);
                for j in 0..chunk {
                    let wo = batch[j].0.finish();
                    got.push((wo.pops, wo.evals, wo.vskip, res_fnv(&wo.res)));
                }
                chunker.return_batch(batch);
                qi += chunk;
            }
            let mut bad = 0usize;
            for qi in 0..nq {
                if serial[qi] != got[qi] {
                    bad += 1;
                    if bad <= 5 {
                        eprintln!("[guard] ef={ef} K={k} MISMATCH qi={qi}: \
                                   serial(pops,evals,vskip,fnv)={:?} K={:?}", serial[qi], got[qi]);
                    }
                }
            }
            eprintln!("[guard] ef={ef} K={k}: {} ({nq} queries compared, {bad} mismatches)",
                if bad == 0 { "PASS" } else { "FAIL" });
            if bad > 0 { all_pass = false; }
        }
    }
    eprintln!("[guard] VERDICT: {}", if all_pass {
        "PASS — interleaved machinery bit-identical to serial at K=1,2,4,8 \
         (per-query counters + result sets)"
    } else {
        "FAIL — counter/result drift = implementation bug; timing forbidden (pre-reg kill rule)"
    });
    std::process::exit(if all_pass { 0 } else { 1 });
}

// ==================== the FRONTIER parity guard (Phase 2) ================

/// THE FRONTIER GUARD (YP_FGUARD=1, pre-reg PREREG_FRONTIER_BATCH_20261107):
/// at each ef cell run the full timed composition (shared-prep + frontier
/// walk + band-verify — the gate's post, verbatim shape) at (K,p) in
/// {(1,1),(1,2),(1,4),(2,2)} and print recall / pops / evals / p50 / QPS
/// per config. PASS = recall within +/-0.001 AND pops/query within +10% of
/// the (K=1,p=1) serial leg at the SAME ef. Order changes from committing
/// to the top-p are the EXPECTED mechanism effect — this is NOT the
/// bit-identical YP_GUARD (which stays the K-machinery test at p=1). Any
/// violation = pre-reg kill rule = exit 1 (timing forbidden).
#[allow(clippy::too_many_arguments)]
fn run_fguard(codes: &[u8], factors: &Factors, lf: &pams::rabitq::LfEdges,
              p_mat: &[f32], qbytes: &[u8], ep: usize, ef_ladder: &[usize],
              nq: usize, po: usize, nr2_max: f64, nr_max: f64, d: usize,
              payload: &[f32], gt: &[Vec<i64>], nr: &[f32], champ_sv: &[f32],
              champ_rv: &[f32], band_m: f32, eps0: f32, cand: usize, rk: usize,
              band_anchor: usize, clean_on: bool, topm: bool) {
    eprintln!("=== [gf_b] FRONTIER GUARD: (K,p) in {{(1,1),(1,2),(1,4),(2,2)}} vs the (1,1) serial \
               leg — recall +/-0.001 AND pops/query +10% (order changes EXPECTED) \
               — nq={nq} po={po} ep={ep} ===");
    let n = codes.len() / B_ROW;
    let x2: Vec<f32> = (0..n).map(|i| {
        let mut s = 0f32;
        for j in 0..d { let v = payload[i * d + j]; s += v * v; }
        s
    }).collect();
    let exact_key = |i: usize, q: &[f32]| -> f32 {
        let mut s = 0f32;
        let row = &payload[i * d..i * d + d];
        for j in 0..d { s += row[j] * q[j]; }
        x2[i] - 2.0 * s
    };
    let mut all_pass = true;
    for &ef in ef_ladder {
        let mut base: Option<(f64, f64)> = None; // (recall_band, pops_per_q)
        for &(kw, pp) in &[(1usize, 1usize), (1, 2), (1, 3), (1, 4), (2, 2)] {
            let mut chunker = Chunker::new(codes, factors, lf, p_mat, qbytes,
                                           ep, po, pp, topm, nr2_max, nr_max, d);
            let mut hits_b = 0usize;
            let mut hits_c = 0usize;
            let (mut pops_t, mut evals_t) = (0u64, 0u64);
            let mut lat: Vec<f64> = Vec::with_capacity(nq);
            let t_cell = Instant::now();
            let mut qi = 0usize;
            while qi < nq {
                let chunk = (nq - qi).min(kw);
                let t0 = Instant::now();
                let mut batch = chunker.next_batch(qi, chunk, ef);
                run_batch(&mut batch);
                for j in 0..chunk {
                    let qi_ = qi + j;
                    let (w, bp, q, nr_q) = &mut batch[j];
                    let wo = w.finish();
                    let nr_q = *nr_q;
                    pops_t += wo.pops; evals_t += wo.evals;
                    let mut keyed: Vec<(f32, u64)> = wo.res.into_iter()
                        .map(|(id, k)| (k, id)).collect();
                    keyed.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
                    keyed.truncate(cand);
                    // the gate's band post (verbatim shape)
                    let mut band_res: Vec<i64> = Vec::new();
                    let mut clean_res: Vec<i64> = Vec::new();
                    let mut band: Vec<u64> = Vec::new();
                    if keyed.len() > 100 {
                        let a_idx = band_anchor.min(keyed.len()) - 1;
                        let (t_key, t_id) = keyed[a_idx];
                        let tid = t_id as usize;
                        let eps_t = band_m * eps0 * (champ_rv[tid] / champ_sv[tid])
                            * 2.0 * nr[tid] * nr_q;
                        for &(k, id) in &keyed {
                            let ii = id as usize;
                            let eps_i = band_m * eps0 * (champ_rv[ii] / champ_sv[ii])
                                * 2.0 * nr[ii] * nr_q;
                            if k - eps_i < t_key + eps_t || band.len() < 100 {
                                band.push(id);
                            }
                        }
                    } else {
                        band = keyed.iter().map(|&(_k, id)| id).collect();
                    }
                    let mut scored: Vec<(f32, u64)> = band.into_iter()
                        .map(|id| (exact_key(id as usize, q), id)).collect();
                    scored.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
                    band_res = scored.into_iter().take(rk).map(|(_s, id)| id as i64).collect();
                    if clean_on {
                        let mut scored: Vec<(f32, u64)> = keyed.iter()
                            .map(|&(_k, id)| (exact_key(id as usize, q), id)).collect();
                        scored.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
                        clean_res = scored.into_iter().take(rk).map(|(_s, id)| id as i64).collect();
                    }
                    let vb: std::collections::HashSet<i64> = band_res.iter().copied().collect();
                    hits_b += gt[qi_].iter().take(rk).filter(|g| vb.contains(g)).count();
                    if clean_on {
                        let vc: std::collections::HashSet<i64> = clean_res.iter().copied().collect();
                        hits_c += gt[qi_].iter().take(rk).filter(|g| vc.contains(g)).count();
                    }
                }
                chunker.return_batch(batch);
                let wall = t0.elapsed().as_secs_f64() * 1e6;
                for _ in 0..chunk { lat.push(wall / chunk as f64); }
                qi += chunk;
            }
            lat.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let med = lat[lat.len() / 2];
            let rec_b = hits_b as f64 / (nq * rk) as f64;
            let rec_c = hits_c as f64 / (nq * rk) as f64;
            let pops_q = pops_t as f64 / nq as f64;
            let evals_q = evals_t as f64 / nq as f64;
            let mut verdict = "BASELINE".to_string();
            if let Some((b_rec, b_pops)) = base {
                let rec_drift = (rec_b - b_rec).abs();
                let pops_growth = pops_q / b_pops - 1.0;
                let ok = rec_drift <= 0.001 && pops_growth <= 0.10;
                verdict = format!("recall_drift={:+.4} (bound 0.001) pops_growth={:+.1}% \
                                   (bound +10%) => {}", rec_drift, pops_growth * 100.0,
                                   if ok { "PASS" } else { "FAIL" });
                if !ok { all_pass = false; }
            } else {
                base = Some((rec_b, pops_q));
            }
            eprintln!("[fguard] ef={ef} K={kw} p={pp}: recall_band={rec_b:.4} \
                       recall_clean={rec_c:.4} pops/q={pops_q:.1} evals/q={evals_q:.1} \
                       p50={med:.0}us QPS={:.0} M3* (~{:.0} Xeon-equiv) wall={:.1}ms | {verdict}",
                      1e6 / med, 1e6 / med / 2.4, t_cell.elapsed().as_secs_f64() * 1e3);
        }
    }
    eprintln!("[fguard] VERDICT: {}", if all_pass {
        "PASS — frontier batching within recall +/-0.001 and pops +10% at p=2,4 and (K=2,p=2)"
    } else {
        "FAIL — guard bound violated = pre-reg kill rule; timing forbidden"
    });
    std::process::exit(if all_pass { 0 } else { 1 });
}

// ==================== the gate ====================

fn main() {
    eprintln!("[gate] PROTOCOL=gf-b-v1 (TRACK B B3 WALK KILL GATE) argv={:?}",
        std::env::args().collect::<Vec<_>>());
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 10 {
        eprintln!("usage: {} <codes_m4.u8> <sv_m4.f32> <norm.f32> <P_m4.f32> \
                   <lfed> <payload.f32> <gt.npy> <champ_sv.f32> <champ_rv.f32> [nq] [ep]", a[0]);
        std::process::exit(2);
    }
    let planes = std::fs::read(&a[1]).expect("codes");
    let sv_b = read_f32(&a[2]);
    let nr = read_f32(&a[3]);
    let p_mat = read_f32(&a[4]);
    let n = nr.len();
    let d = gf_b_kernel::B_D;
    assert!(planes.len() == B_M * n * B_PLANE, "codes must be [M,N,16] plane-major");
    assert!(sv_b.len() == n * B_M, "sv must be [N,M]");
    assert!(sv_b.iter().all(|&v| v > 0.0), "sv must be > 0 (load oath)");
    assert!(p_mat.len() == B_M * d * d, "P must be [M,D,D]");

    let lf = pams::rabitq::LfEdges::load(&a[5]).expect("lfed load (its own tripwire)");
    assert_eq!(lf.n, n, "lfed n != argv n");
    let payload = read_f32(&a[6]);
    assert!(payload.len() == n * d, "payload must be [N,D]");
    let gt = read_npy_i64(&a[7]);
    let champ_sv = read_f32(&a[8]);
    let champ_rv = read_f32(&a[9]);
    assert!(champ_sv.len() == n && champ_rv.len() == n, "champ sv/rv must be [N]");

    // ---- substrate build 1: interleaved [n][64B] code rows + T-load
    // tripwire (T3 class: 256 (row, plane) slices re-read from disk).
    let t_load = Instant::now();
    let mut codes = vec![0u8; n * B_ROW];
    for m in 0..B_M {
        for i in 0..n {
            codes[i * B_ROW + m * B_PLANE..i * B_ROW + (m + 1) * B_PLANE]
                .copy_from_slice(&planes[m * n * B_PLANE + i * B_PLANE..m * n * B_PLANE + (i + 1) * B_PLANE]);
        }
    }
    drop(planes);
    {
        let disk = std::fs::read(&a[1]).expect("codes re-read");
        let mut lcg = Lcg(0x9e3779b97f4a7c15);
        let mut bad = 0usize;
        for _ in 0..256 {
            let m = lcg.next_n(B_M);
            let i = lcg.next_n(n);
            if codes[i * B_ROW + m * B_PLANE..i * B_ROW + (m + 1) * B_PLANE]
                != disk[m * n * B_PLANE + i * B_PLANE..m * n * B_PLANE + (i + 1) * B_PLANE] {
                bad += 1;
            }
        }
        assert_eq!(bad, 0, "T-load tripwire: interleave corrupted ({bad} bad)");
        eprintln!("[gate] T-load: interleaved [n][64B] rows PASS (256-slice disk re-read, {:.0}ms)",
            t_load.elapsed().as_secs_f64() * 1e3);
    }

    // ---- substrate build 2: the factors row (NR2 = round(nr^2 * 2^E_REF);
    // C = max(1, round(2*nr * 2^10)) — the design-doc slotting with the 2*nr
    // coefficient folded offline; nr NOT resident hot) + T-factors tripwire.
    let scale = (1i64 << E_REF) as f64;
    let mut factors = Factors { buf: vec![0u8; n * FROW], n };
    let mut nr2_max = 0f64;
    let mut nr_max = 0f64;
    for i in 0..n {
        let v = nr[i] as f64;
        nr2_max = nr2_max.max(v * v);
        nr_max = nr_max.max(v.abs());
        factors.buf[i * FROW..i * FROW + 16].copy_from_slice(
            &sv_b[i * B_M..i * B_M + B_M].iter().flat_map(|&x| x.to_le_bytes()).collect::<Vec<u8>>());
        factors.buf[i * FROW + 16..i * FROW + 20]
            .copy_from_slice(&((v * v * scale).round() as i32).to_le_bytes());
        factors.buf[i * FROW + 20..i * FROW + 24]
            .copy_from_slice(&(((2.0 * v * 1024.0).round() as i64).max(1) as i32).to_le_bytes());
    }
    drop(sv_b);
    {
        let mut lcg = Lcg(0xdeadbeefcafef00d);
        let mut bad = 0usize;
        for _ in 0..256 {
            let i = lcg.next_n(n);
            let v = nr[i] as f64;
            let want_nr2 = (v * v * scale).round() as i32;
            let want_c = ((2.0 * v * 1024.0).round() as i64).max(1) as i32;
            if factors.nr2(i) != want_nr2 || factors.c(i) != want_c { bad += 1; }
        }
        assert_eq!(bad, 0, "T-factors tripwire: factors row corrupted ({bad} bad)");
        eprintln!("[gate] T-factors: NR2/C rows PASS (256-row recompute) | \
                   |NR2|max={} |C|max={} nr2_max={nr2_max:.0} nr_max={nr_max:.0}",
            (0..n).map(|i| factors.nr2(i) as i64).max().unwrap(),
            (0..n).map(|i| factors.c(i) as i64).max().unwrap());
    }

    // ---- queries / gt / env
    let nq_all = gt.len();
    let nq: usize = a.get(10).and_then(|s| s.parse().ok()).unwrap_or(nq_all).min(nq_all);
    let ep: usize = a.get(11).and_then(|s| s.parse().ok()).unwrap_or(142657);
    let qbytes = std::fs::read(a[7].replace(".npy", ".queries.f32")).expect("queries");
    assert!(qbytes.len() % (d * 4) == 0, "queries file not d-aligned");
    let ef_ladder: Vec<usize> = std::env::var("YP_EFS")
        .map(|v| v.split(',').filter_map(|t| t.trim().parse().ok()).collect())
        .unwrap_or_else(|_| vec![128, 64]);
    let reps: usize = std::env::var("YP_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    let cand: usize = std::env::var("YP_CAND").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
    let po: usize = std::env::var("YP_GF_PFPO").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    let band_on = std::env::var("YP_BAND").map(|v| v == "1").unwrap_or(true);
    let clean_on = std::env::var("GF_B_CLEAN").map(|v| v != "0").unwrap_or(true);
    let dump_res = std::env::var("YP_DUMP_RES").map(|v| v == "1").unwrap_or(false);
    let band_m: f32 = std::env::var("YP_BAND_M").ok().and_then(|v| v.parse().ok()).unwrap_or(0.22);
    let band_anchor: usize = std::env::var("YP_BAND_ANCHOR").ok().and_then(|v| v.parse().ok()).unwrap_or(110);
    let eps0: f32 = 0.25; // calibrated bound (rabitq2_recipe.json), NOT an env knob
    let rk: usize = 100;
    // the interleave cell knobs (Phase 1, pre-reg PREREG_INTERLEAVE_20261107)
    let kway: usize = std::env::var("YP_K").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    assert!(kway >= 1 && kway <= 8 && kway.is_power_of_two(),
        "YP_K must be a power of two in 1..=8 (got {kway})");
    let guard_on = std::env::var("YP_GUARD").map(|v| v == "1").unwrap_or(false);
    // the frontier-batch cell knobs (Phase 2, pre-reg PREREG_FRONTIER_BATCH_20261107)
    let pway: usize = std::env::var("YP_P").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    assert!(pway >= 1 && pway <= 8, "YP_P must be in 1..=8 (got {pway})");
    let fguard_on = std::env::var("YP_FGUARD").map(|v| v == "1").unwrap_or(false);
    // COG 2 knob (2026-11-08): sorted top-M pools (CAGRA arXiv:2308.15136),
    // bit-identical pop order; default OFF until the A/B table proves it.
    let topm_on = std::env::var("YP_TOPM").map(|v| v == "1").unwrap_or(false);
    eprintln!("[gate] env: YP_EFS={ef_ladder:?} YP_REPS={reps} YP_CAND={cand} YP_GF_PFPO={po} \
               YP_BAND={band_on} GF_B_CLEAN={clean_on} YP_DUMP_RES={dump_res} band_m={band_m} anchor={band_anchor} \
               YP_K={kway} YP_GUARD={guard_on} YP_P={pway} YP_FGUARD={fguard_on} YP_TOPM={topm_on}");
    eprintln!("[gate] entry ep={ep} (ypfl enter_point, single-layer graph) | \
               n={n} nq={nq} | SILICON: M3 Pro* SCOUT (Xeon=M3/2.4) on every timing");
    if band_on {
        eprintln!("=== [gf_b] BAND LEG = UNSOUND-CERT (the 2-bit-calibrated certificate applied \
                   to the Track-B estimator's keys — the gf-p2b protocol; the CLEAN leg is the arbiter) ===");
    }

    // exact keys (the verify oath): x2 - 2*<x,q>, f32 verbatim gate shape
    let x2: Vec<f32> = (0..n).map(|i| {
        let mut s = 0f32;
        for j in 0..d { let v = payload[i * d + j]; s += v * v; }
        s
    }).collect();
    let exact_key = |i: usize, q: &[f32]| -> f32 {
        let mut s = 0f32;
        let row = &payload[i * d..i * d + d];
        for j in 0..d { s += row[j] * q[j]; }
        x2[i] - 2.0 * s
    };

    let mut warm = 0i64;
    // the raw queries kept for the trace leg (dead unless GF_B_TRACE=2)
    let queries_f32: Vec<Vec<f32>> = (0..nq).map(|qi| {
        qbytes[qi * d * 4..(qi + 1) * d * 4]
            .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    }).collect();
    if kway > 1 || pway > 1 {
        eprintln!("=== [gf_b] INTERLEAVE K={kway} x FRONTIER p={pway} (round-robin pops x top-p batching; \
                   per-query semantics guard-checked — YP_GUARD=1 (bit-identical at p=1) and \
                   YP_FGUARD=1 (recall/pops parity at p>1) ===");
    }
    if guard_on {
        // the mandatory guard: serial vs K per-query counters + result sets;
        // exits 1 on any drift (timing is forbidden until this passes).
        run_guard(&codes, &factors, &lf, &p_mat, &qbytes, ep, &ef_ladder,
                  nq, po, nr2_max, nr_max, d, topm_on);
        return;
    }
    if fguard_on {
        // the frontier parity guard (pre-reg): recall +/-0.001 AND pops +10%
        // vs the (K=1,p=1) leg at (K,p) in {(1,2),(1,4),(2,2)}; exits 1 else.
        run_fguard(&codes, &factors, &lf, &p_mat, &qbytes, ep, &ef_ladder,
                   nq, po, nr2_max, nr_max, d, &payload, &gt, &nr, &champ_sv,
                   &champ_rv, band_m, eps0, cand, rk, band_anchor, clean_on, topm_on);
        return;
    }
    let mut chunker = Chunker::new(&codes, &factors, &lf, &p_mat, &qbytes, ep, po,
                                   pway, topm_on, nr2_max, nr_max, d);

    for &ef in &ef_ladder {
        assert!(ef == cand, "gf_b gate: the SC protocol arms ef == YP_CAND (ef={ef} cand={cand})");
        let t_cell = Instant::now();
        let mut recalls_band: Vec<f64> = Vec::new();
        let mut recalls10_band: Vec<f64> = Vec::new();
        let mut recalls_clean: Vec<f64> = Vec::new();
        let mut recalls10_clean: Vec<f64> = Vec::new();
        let mut walk_us: Vec<f64> = Vec::new();
        let mut verify_us: Vec<f64> = Vec::new();
        let mut band_sizes: Vec<usize> = Vec::new();
        let (mut pops_c, mut evals_c, mut vskip_c) = (0u64, 0u64, 0u64);
        for rep in 0..reps {
            let (mut hits_b, mut hits10_b, mut hits_c, mut hits10_c) = (0usize, 0usize, 0usize, 0usize);
            // K-way interleaved chunking (K=1 == the serial protocol): chunk =
            // min(K, nq-qi) queries walk CONCURRENTLY in one thread, strict
            // round-robin pops (run_batch); the per-query post (keyed band /
            // clean / recall) is serial AFTER the walk but INSIDE the batch
            // wall, so the clock composition (prep+walk+band-verify) is
            // identical to the serial gate. walk_us entry = batch_wall/chunk
            // = per-query latency; aggregate QPS = 1e6/median(those).
            let mut qi = 0usize;
            while qi < nq {
                let chunk = (nq - qi).min(kway);
                let t0 = Instant::now();
                let mut batch = chunker.next_batch(qi, chunk, ef);
                run_batch(&mut batch);
                for j in 0..chunk {
                    let qi_ = qi + j;
                    let (w, bp, q, nr_q) = &mut batch[j];
                    let wo = w.finish();
                    let nr_q = *nr_q;
                    let gamma = nr_q as f64 * 2f64.powi(E_REF - 10);
                    let cm_pre = 1.0 / (B_M as f32 * (1i64 << bp.p_sel) as f32 * SQRT_D);
                    if std::env::var("GF_B_TRACE").map(|v| v == "2").unwrap_or(false) && qi_ == 0 && rep == 0 {
                        // the TRUE cos of the final results (via exact payload) —
                        // distinguishes estimator-false-good from graph-locality
                        let qf = &queries_f32[qi_];
                        let nq_ = (nr_q as f64 * nr_q as f64).sqrt();
                        let mut truth: Vec<(f64, u64)> = wo.res.iter().map(|&(id, _k)| {
                            let t = id as usize;
                            let mut s = 0f64;
                            for j in 0..d { s += payload[t * d + j] as f64 * qf[j] as f64; }
                            let xn = (x2[t] as f64).sqrt();
                            (s / (xn * nq_), id)
                        }).collect();
                        truth.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                        eprintln!("[trace] results-128 TRUE cos (best 16): {:?}",
                            truth.iter().take(16).map(|&(c, id)| (c, id)).collect::<Vec<_>>());
                    }
                    if std::env::var("GF_B_TRACE").map(|v| v == "1").unwrap_or(false) && qi_ == 0 && rep == 0 {
                        let mut gts = gt[qi_][..8].to_vec();
                        gts.sort_unstable();
                        let inres: std::collections::HashSet<u64> = wo.res.iter().map(|&(id, _)| id).collect();
                        for &g in &gts {
                            let t = g as usize;
                            let mut di4 = [0i32; B_M];
                            for m in 0..B_M {
                                let mut one = [0i32; 1];
                                gf_b_kernel::dot_b_rows_scalar(&codes, &[t as u32], B_ROW, m * B_PLANE,
                                                               B_PLANE, &bp.thi[m], &bp.tlo[m], &mut one);
                                di4[m] = one[0];
                            }
                            let mut fused = 0f32;
                            for m in 0..B_M {
                                fused += (di4[m] - bp.sq[m]) as f32 * (cm_pre / factors.sv(t)[m]);
                            }
                            let k = factors.nr2(t) as i64
                                - (gamma * factors.c(t) as f64 * fused as f64).round() as i64;
                            eprintln!("[trace] gt node {g}: in_res={} K={k} cos_est={fused:.4} nr={} nr2i={}",
                                inres.contains(&(g as u64)), nr[t], factors.nr2(t));
                        }
                    }
                    pops_c += wo.pops; evals_c += wo.evals; vskip_c += wo.vskip;
                    if dump_res && rep == 0 {
                        let mut h = 0xcbf2_9ce4_8422_2325u64;
                        let mut mix = |b: u8| { h ^= b as u64; h = h.wrapping_mul(0x0000_0100_0000_01b3); };
                        for b in (wo.res.len() as u64).to_le_bytes() { mix(b); }
                        for &(id, k) in &wo.res {
                            for b in id.to_le_bytes() { mix(b); }
                            for b in k.to_bits().to_le_bytes() { mix(b); }
                        }
                        eprintln!("[gate] RESDUMP qi={} len={} fnv={:016x}", qi_, wo.res.len(), h);
                    }
                    // truncate to cand (the gate's search() shape; ef == cand here)
                    let mut keyed: Vec<(f32, u64)> = wo.res.into_iter()
                        .map(|(id, k)| (k, id)).collect();
                    keyed.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
                    keyed.truncate(cand);
                    let t1 = Instant::now();
                    let mut band_res: Vec<i64> = Vec::new();
                    let mut clean_res: Vec<i64> = Vec::new();
                    if band_on {
                        // the 2-bit-calibrated certificate (UNSOUND-CERT labeled):
                        // eps_i = band_m * eps0 * (rv_i/sv_i) * 2 * nr_i * nr_q
                        let mut band: Vec<u64> = Vec::new();
                        if keyed.len() > 100 {
                            let a_idx = band_anchor.min(keyed.len()) - 1;
                            let (t_key, t_id) = keyed[a_idx];
                            let tid = t_id as usize;
                            let eps_t = band_m * eps0 * (champ_rv[tid] / champ_sv[tid])
                                * 2.0 * nr[tid] * nr_q;
                            for &(k, id) in &keyed {
                                let ii = id as usize;
                                let eps_i = band_m * eps0 * (champ_rv[ii] / champ_sv[ii])
                                    * 2.0 * nr[ii] * nr_q;
                                if k - eps_i < t_key + eps_t || band.len() < 100 {
                                    band.push(id);
                                }
                            }
                        } else {
                            band = keyed.iter().map(|&(_k, id)| id).collect();
                        }
                        band_sizes.push(band.len());
                        let mut scored: Vec<(f32, u64)> = band.into_iter()
                            .map(|id| (exact_key(id as usize, &q), id)).collect();
                        scored.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
                        band_res = scored.into_iter().take(rk).map(|(_s, id)| id as i64).collect();
                    }
                    verify_us.push(t1.elapsed().as_secs_f64() * 1e6);
                    // the batch wall (prep + walks + band-verify, the
                    // champion-comparable composition) closes after the chunk's
                    // post loop; the CLEAN leg stays AFTER the clock (excluded,
                    // labeled) — the honest codec-quality arbiter.
                    if clean_on {
                        let mut scored: Vec<(f32, u64)> = keyed.iter()
                            .map(|&(_k, id)| (exact_key(id as usize, &q), id)).collect();
                        scored.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
                        clean_res = scored.into_iter().take(rk).map(|(_s, id)| id as i64).collect();
                    }
                    if band_on {
                        let vb: std::collections::HashSet<i64> = band_res.iter().copied().collect();
                        let vb10: std::collections::HashSet<i64> = band_res.iter().take(10).copied().collect();
                        hits_b += gt[qi_].iter().take(rk).filter(|g| vb.contains(g)).count();
                        hits10_b += gt[qi_].iter().take(10).filter(|g| vb10.contains(g)).count();
                    }
                    if clean_on {
                        let vc: std::collections::HashSet<i64> = clean_res.iter().copied().collect();
                        let vc10: std::collections::HashSet<i64> = clean_res.iter().take(10).copied().collect();
                        hits_c += gt[qi_].iter().take(rk).filter(|g| vc.contains(g)).count();
                        hits10_c += gt[qi_].iter().take(10).filter(|g| vc10.contains(g)).count();
                    }
                    warm = warm.wrapping_add(wo.pops as i64 + wo.evals as i64);
                }
                chunker.return_batch(batch);
                // the timed region closes HERE (per chunk): per-query latency
                // = wall/chunk; the CLEAN leg below runs after, as in serial.
                let wall = t0.elapsed().as_secs_f64() * 1e6;
                for _ in 0..chunk { walk_us.push(wall / chunk as f64); }
                qi += chunk;
            }
            if band_on {
                recalls_band.push(hits_b as f64 / (nq * rk) as f64);
                recalls10_band.push(hits10_b as f64 / (nq * 10) as f64);
            }
            if clean_on {
                recalls_clean.push(hits_c as f64 / (nq * rk) as f64);
                recalls10_clean.push(hits_c as f64 / (nq * 10) as f64);
            }
        }
        walk_us.sort_by(|x, y| x.partial_cmp(y).unwrap());
        verify_us.sort_by(|x, y| x.partial_cmp(y).unwrap());
        band_sizes.sort_unstable();
        let med = walk_us[walk_us.len() / 2];
        let qps = 1e6 / med;
        eprintln!("[gate] ef={} counters: pops={} edge_evals={} vskip_blocks={} (per rep: pops={} evals={})",
            ef, pops_c, evals_c, vskip_c, pops_c / reps as u64, evals_c / reps as u64);
        if band_on {
            eprintln!("[gate] ef={} K={} p={} UNSOUND-CERT band: recall={:.4} (reps {:?}) recall@10(dual)={:.4} (reps {:?}) per-query walk_p50={:.0}us -> {:.0} QPS aggregate M3* (~{:.0} Xeon-equiv) verify_p50={:.0}us band_size p50={}",
                ef, kway, pway, recalls_band[0], recalls_band, recalls10_band[0], recalls10_band,
                med, qps, qps / 2.4,
                verify_us[verify_us.len() / 2],
                band_sizes[band_sizes.len() / 2]);
        }
        if clean_on {
            eprintln!("[gate] ef={} CLEAN: recall={:.4} (reps {:?}) recall@10(dual)={:.4} (reps {:?})",
                ef, recalls_clean[0], recalls_clean, recalls10_clean[0], recalls10_clean);
        }
        let e2e_qps = (nq * reps) as f64 / t_cell.elapsed().as_secs_f64();
        eprintln!("[gate] ef={} END2END: qps={:.0} wall_s={:.2} (prep+walk+band-verify, nq*reps={})",
            ef, e2e_qps, t_cell.elapsed().as_secs_f64(), nq * reps);
    }
    eprintln!("[gate] checksum={}", warm);
}
