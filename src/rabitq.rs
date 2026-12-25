// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Marc John Sawyer

//! rabitq.rs — STEP 4 true-RaBitQ 48B navigation engine (2026-10-16).
//! Council build list v2 §6 (COUNCIL6_KERNEL_DESIGN_20261015.md). Fork of the
//! bit_hnsw.rs signed-walk skeleton (P29 epoch visited / P32 carried greedy /
//! P34 CSR / P36 prefetch / P39 hop counters) with the estimator swapped:
//!
//!   est_L2 key(i) = nr[i]^2 - 2*nr[i]*nr_q * est_cos(i)
//!   est_cos(i)    = (xbar(i) · q') / sv[i]          (paper Eq.13 ratio form)
//!   xbar · q'     = sum_j (2*b_j - 1) * q'_j / sqrt(D)
//!
//! Basis (VERIFIED 2026-10-16): campaign gt = RAW L2 of payload256
//! (yahoo-minilm.cfg.json normalize:false). NO centering — centering breaks
//! the <o_raw,q_raw> = |o||q|cos identity (norms vary 0.925..1.056, so a pure
//! IP estimator caps at 0.8896 vs gt). Raw norms stored at pack time
//! (pack_rabitq.py rabitq_norm_m1.f32); sv = <xbar,o_unit> closed-form.
//!
//! Scalar-first: per-candidate scoring = 48-byte read + ~192 set-bit adds
//! (scout class). The NEON/x86 batch kernels (hamming_u64x6 class,
//! binary_hnsw_384.rs:47) and b_q=4 dithered query SQ are Day-2/3 kernel-side
//! fidelity work; the walk consumes full-precision q' until then.
//! Bit convention (pack_rabitq.py, tripwire-verified 300 rows 0 mismatches):
//! dim d lives at byte d/8, bit 7-(d%8); bit=1 <=> rotated coord >= 0.

use std::cell::RefCell;
use std::sync::OnceLock;

pub const RQ_WORDS: usize = 6;   // 384 bits = 48 B
pub const RQ_BITS: usize = 384;
/// NATIVEd (b27, 2026-10-21): the LEGACY full-width dimension — 384 for every
/// existing pack. The engine itself is now dimension-native: the Rabitq struct
/// carries a runtime `d` resolved from the INPUT FILES (P.f32 = m x d x d),
/// so ONE binary serves any d (384 yahoo champion, 128 SIFT native, ...).
/// RQ_DIM remains only as the legacy-default label for bins/tests that pin
/// the 384 fixture.
pub const RQ_DIM: usize = 384;

/// Infer (m, d) from a rotation file of m*d*d f32 (NATIVEd). Largest d with
/// d*d dividing plen wins (d=384 m=1 for the champion; d=128 m=1 for SIFT).
pub fn infer_m_d(plen: usize) -> (usize, usize) {
    let isq = (plen as f64).sqrt() as usize + 1;
    for d in (1..=isq).rev() {
        let dd = d * d;
        if dd <= plen && plen % dd == 0 {
            return (plen / dd, d);
        }
    }
    (0, 0)
}

/// P36: software prefetch (same shape as float_hnsw::prefetch).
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

/// GF_PF lever 2 (THP deployment, 2026-10-24 fetch-lever program): apply
/// MADV_HUGEPAGE to one big walk array. Linux only — macOS has no user THP
/// control (documented no-op, loud log). Side-effect-free by construction
/// (page size changes timing only, never contents) — the paired RESDUMP FNV
/// gate is the arbiter. Returns true iff the madvise was actually issued.
pub fn thp_hugepage(name: &str, ptr: *const u8, len: usize) -> bool {
    if len < 2 * 1024 * 1024 {
        eprintln!("[gf_pf/thp] {name}: {len}B < 2MB — below THP granularity, skipped");
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: ptr/len describe a live anonymous allocation owned by the
        // engine; madvise with MADV_HUGEPAGE only sets a VMA flag.
        let rc = unsafe { libc::madvise(ptr as *mut libc::c_void, len, libc::MADV_HUGEPAGE) };
        eprintln!("[gf_pf/thp] {name}: madvise(MADV_HUGEPAGE, {}MB) -> rc={rc}",
            len >> 20);
        rc == 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        eprintln!("[gf_pf/thp] {name}: {}MB — MADV_HUGEPAGE unavailable on this platform (documented no-op)",
            len >> 20);
        false
    }
}

thread_local! {
    /// P29: epoch-stamped visited scratch (same design as float_hnsw).
    static VISITED_SCRATCH: RefCell<(Vec<u32>, u32)> = const { RefCell::new((Vec::new(), 0)) };
}

// SUNBIRD-CORE (Track A SC0): the staged batch eval loop lives in its own
// file (src/sc_core.rs) but is a CHILD module of rabitq so it can reuse the
// private pools/pack_key/kernel machinery without widening their visibility.
#[path = "sc_core.rs"]
pub mod sc_core;

// SUNBIRD-CORE SC2-c: the int SIMD batch dot (NEON / AVX2 / VNNI garnish),
// child of rabitq on the same #[path] discipline as sc_core.
#[path = "sc2_kernel.rs"]
pub mod sc2_kernel;

// GF_A3 (Track A A3, 2026-10-25): the LANDMARK OVERLAY entry — a tiny coarse
// graph over L=⌈√N⌉ real dataset nodes; greedy descent at query start lands
// the layer-0 beam seed in the query's own basin (env YP_A3=1, default OFF).
// Child of rabitq on the same #[path] discipline as sc_core. Built offline by
// src/bin/gf_a3_build.rs (own minimal RobustVamana, labeled in the ledger).
#[path = "gf_a3.rs"]
pub mod gf_a3;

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

/// COS gate: YP_COS=1 cosine walk key (exact-debug walk only). Hoisted
/// 2026-11-11 (hot-path seat P2): was a raw getenv PER key() eval.
fn cos_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("YP_COS").map(|v| v == "1").unwrap_or(false))
}

/// SEEDS gate: YP_SEEDS>1 multi-seed scout count. Hoisted 2026-11-11
/// (hot-path seat P2): was a raw getenv PER QUERY inside search().
fn seeds_count() -> usize {
    static ON: OnceLock<usize> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("YP_SEEDS").ok().and_then(|v| v.parse().ok())
        .unwrap_or(1usize).max(1))
}

static HOPS_ON: OnceLock<bool> = OnceLock::new();
#[inline(always)]
fn hops_enabled() -> bool {
    *HOPS_ON.get_or_init(|| std::env::var("YP_COUNT_HOPS").map(|v| v == "1").unwrap_or(false))
}

// 2026-11-11 instrumentation fix (post-reboot diagnosis): the per-pop
// stderr trace was coupled to YP_COUNT_HOPS, whose 40 eprintln/query cost
// ~400us/query (3-9x walk slowdown) and poisoned every 2026-11-10
// h_stage3 measurement ("timing-sick Mac" episode = this trace, not the
// machine). Counters stay under YP_COUNT_HOPS (2 relaxed atomics/pop,
// measured negligible); the trace gets its own flag, default OFF.
static POPTRACE_ON: OnceLock<bool> = OnceLock::new();

#[inline(always)]
fn poptrace_enabled() -> bool {
    *POPTRACE_ON.get_or_init(|| std::env::var("YP_POPTRACE").map(|v| v == "1").unwrap_or(false))
}

/// GLASSFOOT X1 (gf_x1): multi-entry basin routing, config read ONCE per
/// process (env is static for a run's lifetime; zero per-query cost when
/// OFF — the whole block below compiles to a single predictable branch).
/// YP_GF_ENTRIES=K (default 1 = OFF = bit-identical champion): the layer-0
/// walk is seeded with the ep PLUS K-1 extra entry nodes, ALL in the SAME
/// candidates/results pools (one walk, K basins — this is NOT the YP_SEEDS
/// merged-walks scout). Motivation: the X0 autopsy (2026-10-22) found
/// 99.9% of misses are 'never_seen' — the beam never enters the target's
/// basin — so global routing is the highest-EV arm (I9; entry-points paper
/// Oguri & Matsui arXiv 2402.04713, 1.2-2.3x; campaign b6 multi-entry was a
/// recall-shifter at the old graph, hence the b6-replay kill check).
/// Extra entries come from YP_GF_ENTRIES_FILE=<path> (one graph-local node
/// index per line, u32 text; first K-1 valid ids used) — offline k-means
/// medoids via src/bin/gf_landmarks.rs — or, if unset, the CHEAP variant:
/// ep's top-(K-1) layer-0 neighbor ring (no clustering). Each extra entry
/// enters with its est key + rank key EXACTLY like the ep (its key eval is
/// uncounted, same accounting as the ep's d0), visited-guarded against
/// ep/landmark collisions, and its admit noted with the estop certificate.
struct GfX1Entries { k: usize, ids: Option<Vec<u32>> }
static GF_X1: OnceLock<GfX1Entries> = OnceLock::new();

fn gf_x1_entries() -> &'static GfX1Entries {
    GF_X1.get_or_init(|| {
        let k = std::env::var("YP_GF_ENTRIES").ok()
            .and_then(|v| v.parse().ok()).unwrap_or(1usize).max(1);
        let ids = std::env::var("YP_GF_ENTRIES_FILE").ok()
            .filter(|p| !p.is_empty()).map(|p| {
                let txt = std::fs::read_to_string(&p).unwrap_or_else(|e| {
                    eprintln!("=== GF_X1 HARD FAIL: YP_GF_ENTRIES_FILE {p} unreadable: {e} ===");
                    std::process::exit(2);
                });
                txt.lines().filter_map(|l| l.trim().parse::<u32>().ok()).collect::<Vec<u32>>()
            });
        GfX1Entries { k, ids }
    })
}

static DEBUG_BATCH_ON: OnceLock<bool> = OnceLock::new();

#[inline(always)]
fn debug_batch_enabled() -> bool {
    *DEBUG_BATCH_ON.get_or_init(|| std::env::var("YP_DEBUG_BATCH").is_ok())
}

/// YP_PROF walk-phase profiler (kill-criterion re-diagnosis, 2026-10-17).
/// Accumulates per-phase ns across ALL queries; the gate prints the report
/// at the end when YP_PROF=1. Off by default (OnceLock flag; when off,
/// `timed` skips both Instant calls — zero measurement overhead).
pub mod prof {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;

    static ON: OnceLock<bool> = OnceLock::new();
    #[inline(always)]
    pub fn enabled() -> bool {
        *ON.get_or_init(|| std::env::var("YP_PROF").map(|v| v == "1").unwrap_or(false))
    }

    pub static POP_NS: AtomicU64 = AtomicU64::new(0);      // candidates.pop + break check
    pub static PREAMBLE_NS: AtomicU64 = AtomicU64::new(0); // per-pop: CSR read + prefetch + flags
    pub static VISIT_NS: AtomicU64 = AtomicU64::new(0);    // pass 1: visited + rank + collect
    pub static EVAL_NS: AtomicU64 = AtomicU64::new(0);     // NEON batch32 kernel
    pub static SORT_NS: AtomicU64 = AtomicU64::new(0);     // per-block ascending sort
    pub static ADMIT_NS: AtomicU64 = AtomicU64::new(0);    // admit sweep + lazy eviction
    pub static SCALAR_NS: AtomicU64 = AtomicU64::new(0);   // scalar per-edge path (unused at op point)
    pub static DRAIN_NS: AtomicU64 = AtomicU64::new(0);    // final results drain
    pub static WALK_NS: AtomicU64 = AtomicU64::new(0);     // whole search_layer
    pub static POPS: AtomicU64 = AtomicU64::new(0);
    pub static BLOCKS: AtomicU64 = AtomicU64::new(0);
    pub static QUERIES: AtomicU64 = AtomicU64::new(0);

    /// Run `f`, charging its wall time to `counter` (only when enabled).
    #[inline(always)]
    pub fn timed<T>(counter: &AtomicU64, f: impl FnOnce() -> T) -> T {
        if !enabled() {
            return f();
        }
        let t = std::time::Instant::now();
        let r = f();
        counter.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        r
    }

    /// Clock read only when profiling (None otherwise — zero-cost scaffolding).
    #[inline(always)]
    pub fn now() -> Option<std::time::Instant> {
        if enabled() { Some(std::time::Instant::now()) } else { None }
    }

    #[inline(always)]
    pub fn add(counter: &AtomicU64, t: Option<std::time::Instant>) {
        if let Some(t) = t {
            counter.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    #[inline(always)]
    pub fn bump(counter: &AtomicU64, by: u64) {
        if enabled() {
            counter.fetch_add(by, Ordering::Relaxed);
        }
    }

    pub fn report() -> String {
        let g = |c: &AtomicU64| c.load(Ordering::Relaxed);
        let q = g(&QUERIES).max(1);
        let f = |ns: u64| format!("{:.1}us/q ({:.1}%)", ns as f64 / q as f64 / 1000.0,
            100.0 * ns as f64 / g(&WALK_NS).max(1) as f64);
        format!(
            "[prof] queries={} pops={} ({:.0}/q) blocks={} ({:.0}/q)\n\
             [prof] walk={} | pop={} preamble={} visit={} eval={} sort={} admit={} scalar={} drain={}",
            g(&QUERIES), g(&POPS), g(&POPS) as f64 / q as f64,
            g(&BLOCKS), g(&BLOCKS) as f64 / q as f64,
            f(g(&WALK_NS)), f(g(&POP_NS)), f(g(&PREAMBLE_NS)), f(g(&VISIT_NS)), f(g(&EVAL_NS)),
            f(g(&SORT_NS)), f(g(&ADMIT_NS)), f(g(&SCALAR_NS)), f(g(&DRAIN_NS)))
    }
}

/// BUILDER BLOCK 13 (SWEEPER, 2026-10-17): per-pop (node, tcoloc block byte-
/// range, pop latency) CSV logging for the page-warmth-vs-latency correlation
/// measurement that decides the Burn Architecture's fate. STRICTLY compile-
/// gated behind `prof` (production builds do not contain this module) and
/// runtime-gated on YP_SWEEP_LOG=<path> (OnceLock, read once). One
/// search_layer call = one query: rows buffer per-thread, flush (append) at
/// walk end. CSV columns: q,pop_in_query,node,block_off0,block_off1,lat_ns,
/// fetched_bytes (block 15: bytes actually read from tcoloc blocks this pop —
/// 3072 per non-skipped block, 0 for visited-skipped blocks with YP_VSKIP=1).
/// block_off* are u64::MAX when the pop has no tcoloc block (non-level-0 or
/// tcoloc unset) — analysis must filter those rows.
#[cfg(feature = "prof")]
pub mod sweep {
    use std::cell::RefCell;
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;

    // (pop_in_query, node, block_off0, block_off1, latency_ns, fetched_bytes, burn_seq)
    type Row = (u64, u64, u64, u64, u64, u64, u64);
    thread_local! {
        static BUF: RefCell<Vec<Row>> = const { RefCell::new(Vec::new()) };
    }
    static PATH: OnceLock<Option<String>> = OnceLock::new();
    static QIDX: AtomicU64 = AtomicU64::new(0);

    #[inline(always)]
    fn path() -> Option<&'static str> {
        PATH.get_or_init(|| std::env::var("YP_SWEEP_LOG").ok()
            .filter(|s| !s.is_empty())).as_deref()
    }

    /// MOAT M2: true when the sweeper is armed (YP_SWEEP_LOG set). The walk
    /// uses this to take its own per-pop timestamp instead of depending on
    /// the YP_PROF profiler clock (which drags the whole phase-timer
    /// apparatus into every sweep-logged gate run).
    #[inline(always)]
    pub fn on() -> bool {
        path().is_some()
    }

    #[inline(always)]
    pub fn log(pop: usize, node: u32, o0: u64, o1: u64, t0: Option<std::time::Instant>,
               fetched: u64, seq: u64) {
        if path().is_none() {
            return;
        }
        if let Some(t0) = t0 {
            BUF.with(|b| b.borrow_mut().push(
                (pop as u64, node as u64, o0, o1, t0.elapsed().as_nanos() as u64, fetched,
                 seq)));
        }
    }

    /// Append the buffered rows with the current query index, then bump it.
    /// BLOCK 26: rows carry the burn pop-seq as an 8th column when (and only
    /// when) the `yp_burn` feature is compiled in — the burner-coverage join
    /// key for b26_class_coverage.py. prof-only builds without yp_burn keep
    /// the exact 7-column schema of blocks 13/15.
    pub fn flush() {
        let p = match path() {
            None => return,
            Some(p) => p,
        };
        if !super::poplog::recording() {
            return;
        }
        let q = QIDX.fetch_add(1, Ordering::Relaxed);
        BUF.with(|b| {
            let mut v = b.borrow_mut();
            if v.is_empty() {
                return;
            }
            let mut f = OpenOptions::new().create(true).append(true)
                .open(p).expect("YP_SWEEP_LOG open");
            let mut s = String::with_capacity(v.len() * 60);
            for (pop, node, o0, o1, lat, fetched, seq) in v.iter() {
                #[cfg(feature = "yp_burn")]
                s.push_str(&format!("{q},{pop},{node},{o0},{o1},{lat},{fetched},{seq}\n"));
                #[cfg(not(feature = "yp_burn"))]
                s.push_str(&format!("{q},{pop},{node},{o0},{o1},{lat},{fetched}\n"));
            }
            f.write_all(s.as_bytes()).expect("YP_SWEEP_LOG write");
            v.clear();
        });
    }
}

/// gf_mr1 S1 (2026-10-23): PER-POP FULL-COST RECORD — the attribution
/// instrument for the Match-Rivals S1 question (median pop ~1.8us vs mean
/// ~22us: where does the tail time go?). STRICTLY compile-gated behind
/// `prof` (the b5 lesson: zero runtime-gated prof in default builds — every
/// call site lives inside an existing cfg(prof) block) and runtime-gated on
/// YP_POPLOG=<path> (house convention: NEW file, the banked b13 7-col
/// sweeper schema and its tools stay untouched; this record carries the b13
/// join keys node/blk0/blk1/fetched so the two CSVs join per pop).
/// One row per pop; the terminal break pop is EXCLUDED (same contract as the
/// block-13 sweeper). Observation-only: the walk's counters, heap evolution,
/// admits and results are untouched; every value is read, nothing is pushed
/// or skipped.
/// SCHEMA poplog-v1:
///   q,serial,pop_in_query,node,blk0,blk1,total_ns,pre_ns,passa_ns,kernel_ns,
///   visit_ns,sort_ns,admit_ns,scalar_ns,popheap_ns,cand_admits,res_admits,
///   blocks,cand_len,res_len,fetched_bytes,t_start_ns
///   pre_ns   = edge-read preamble (pop start -> per-pop block loop entry)
///   passa_ns = block-loop time NOT in kernel/visit/sort/admit (the pass-A
///              demand sweep + block management) — derived at pop end as
///              EVLOOP - kernel - visit - sort - admit (saturating)
///   kernel_ns = NEON batch32 eval;  visit_ns = pass-B lane ranking;
///   sort_ns = per-block ascending sort; admit_ns = admission sweep + lazy
///   eviction (heap PUSHES ride inside this bucket — they are not separable
///   without per-push timers); popheap_ns = candidates.pop at step
///   collection; scalar_ns = the scalar per-edge path (0 at the op point);
///   t_start_ns = ns since the first pop of the RUN (thread epoch) — the
///   window-noise correlation column: scheduler-noise tails are contiguous
///   in t_start, structural tails are scattered across it.
/// Sidecar <path>.q: q,walk_ns,drain_ns,pops,out_len (per query).
#[cfg(feature = "prof")]
pub mod poplog {
    use std::cell::RefCell;
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;

    pub const PRE: usize = 0;     // edge-read preamble
    pub const KEVAL: usize = 1;   // NEON batch32 kernel
    pub const VISIT: usize = 2;   // pass-B lane ranking
    pub const SORT: usize = 3;    // per-block ascending sort
    pub const ADMIT: usize = 4;   // admission sweep + lazy eviction
    pub const EVLOOP: usize = 5;  // whole per-pop block loop (passa derived)
    pub const SCALAR: usize = 6;  // scalar per-edge path
    pub const POP: usize = 7;     // candidates.pop heap op
    pub const NPH: usize = 8;

    #[derive(Clone, Copy, Default)]
    pub struct Rec { pub ph: [u64; NPH], pub cand: u64, pub res: u64, pub blk: u64 }

    // (serial, pop_in_query, node, blk0, blk1, total, ph, cand, res, blk, cand_len, res_len, fetched, t_start)
    type Row = (u64, u64, u64, u64, u64, u64, [u64; NPH], u64, u64, u64, u64, u64, u64, u64);
    thread_local! {
        static REC: RefCell<Rec> = const { RefCell::new(Rec { ph: [0; NPH], cand: 0, res: 0, blk: 0 }) };
        static BUF: RefCell<Vec<Row>> = const { RefCell::new(Vec::new()) };
        static EPOCH: RefCell<Option<std::time::Instant>> = const { RefCell::new(None) };
        static DRAIN_NS: RefCell<u64> = const { RefCell::new(0) };
        // gf_p1 P1: the pop wall-clock is captured for EVERY armed pop (the
        // always-on histogram), even when the full per-phase row is not
        // sampled. POP_T0 = (start clock, t_start offset).
        static POP_T0: RefCell<Option<(std::time::Instant, u64)>> =
            const { RefCell::new(None) };
    }
    static PATH: OnceLock<Option<String>> = OnceLock::new();
    static QIDX: AtomicU64 = AtomicU64::new(0);
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    /// gf_p1 P1: full-row sampling fraction (YP_POPLOG_SAMPLE, default 1.0 =
    /// every pop carries the full per-phase record — the gf_mr1 behavior).
    /// Below 1.0, a serial-hash decides per pop: 5% => ~5% of pops carry
    /// full rows, ALL pops still charge the cheap always-on histograms
    /// (pop-time buckets + admits-per-pop buckets + vskip count).
    static SAMPLE: OnceLock<f64> = OnceLock::new();

    /// HIST: 40 log2 pop-time buckets [0..40) + 8 cand-admits buckets
    /// [40..48) + 8 res-admits buckets [48..56) + vskip pops [56] +
    /// pops total [57] + sum pop ns [58..60) (saturating). Flushed to
    /// <path>.hist as running totals (last line = final) per query.
    pub const HIST_N: usize = 60;
    static HIST: [AtomicU64; HIST_N] = [const { AtomicU64::new(0) }; HIST_N];
    const ADM_BUCKETS: [u64; 8] = [0, 1, 2, 3, 4, 8, 16, 32];

    fn frac() -> f64 {
        *SAMPLE.get_or_init(|| std::env::var("YP_POPLOG_SAMPLE")
            .ok().and_then(|v| v.parse().ok()).unwrap_or(1.0))
    }

    /// Deterministic serial hash: the sampled-stream decision for pop N is
    /// a pure function of N (uniform in [0,1), decorrelated from any
    /// walk-periodic cost structure).
    #[inline(always)]
    fn sampled() -> bool {
        let f = frac();
        if f >= 1.0 { return true; }
        if f <= 0.0 { return false; }
        let h = SERIAL.load(Ordering::Relaxed)
            .wrapping_mul(0x9E3779B97F4A7C15) >> 50; // 14-bit hash
        (h as f64) * (1.0 / 16384.0) < f
    }
    /// gf_mr1 S1: recording starts only when the gate's MAIN loop begins —
    /// the gf load-time AUTOTUNE (glass Optimize() pattern, runs before the
    /// ef loop when YP_GF_PFPO is unset) executes 24 full warmup walks that
    /// are excluded from every gate counter by construction; the poplog CSV
    /// must exclude them too, else rows = 25x the counted pops.
    static REC_ON: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    /// Called by the gate at the top of the timed ef loop (after autotune).
    pub fn begin_recording() {
        REC_ON.store(true, Ordering::Relaxed);
    }

    /// true once the gate's MAIN ef loop has begun (the load-time autotune
    /// walks are excluded from every gate counter by construction; the
    /// gf_p1 probe and histograms must honor the same contract).
    pub fn recording() -> bool {
        REC_ON.load(Ordering::Relaxed)
    }

    #[inline(always)]
    fn armed() -> bool {
        on() && REC_ON.load(Ordering::Relaxed)
    }

    #[inline(always)]
    fn path() -> Option<&'static str> {
        PATH.get_or_init(|| std::env::var("YP_POPLOG").ok()
            .filter(|s| !s.is_empty())).as_deref()
    }

    /// true when the per-pop recorder is armed (YP_POPLOG set).
    #[inline(always)]
    pub fn on() -> bool {
        path().is_some()
    }

    /// Clock read only when armed AND this pop is in the sampled stream
    /// (gf_p1: unsampled armed pops skip every phase timer; their only
    /// cost is begin_pop/end_pop's pair of clock reads for the histogram).
    #[inline(always)]
    pub fn now() -> Option<std::time::Instant> {
        if on() && sampled() { Some(std::time::Instant::now()) } else { None }
    }

    /// Charge `t`'s elapsed to phase `ph` of the CURRENT pop's record.
    #[inline(always)]
    pub fn acct(ph: usize, t: Option<std::time::Instant>) {
        if let Some(t) = t {
            REC.with(|r| r.borrow_mut().ph[ph] += t.elapsed().as_nanos() as u64);
        }
    }

    /// Count a candidates-heap admission this pop (the B15 cascade column).
    /// Guarded on armed: disarmed prof builds pay one branch, nothing more.
    #[inline(always)]
    pub fn cand() {
        if !on() { return; }
        REC.with(|r| r.borrow_mut().cand += 1);
    }

    /// Count a results-heap admission this pop.
    #[inline(always)]
    pub fn res() {
        if !on() { return; }
        REC.with(|r| r.borrow_mut().res += 1);
    }

    /// Count a scanned tcoloc/record block this pop.
    #[inline(always)]
    pub fn nblk() {
        if !on() { return; }
        REC.with(|r| r.borrow_mut().blk += 1);
    }

    /// Reset the per-pop record, ALWAYS capture the pop wall-clock into
    /// POP_T0 (the always-on histogram charges it at end_pop), and return
    /// the full-record marker only when this pop is in the sampled stream.
    #[inline(always)]
    pub fn begin_pop() -> Option<(std::time::Instant, u64)> {
        if !armed() {
            return None;
        }
        REC.with(|r| *r.borrow_mut() = Rec::default());
        let t0 = std::time::Instant::now();
        let start = EPOCH.with(|e| {
            let mut e = e.borrow_mut();
            if e.is_none() {
                *e = Some(t0);
            }
            t0.duration_since(e.unwrap()).as_nanos() as u64
        });
        let samp = sampled();
        POP_T0.with(|s| *s.borrow_mut() = Some((t0, start)));
        if samp { Some((t0, start)) } else { None }
    }

    /// Charge the always-on histograms for EVERY armed pop, then buffer
    /// the full row only when this pop was in the sampled stream (`t0` is
    /// begin_pop's full-record marker; the wall clock rides POP_T0).
    #[inline(always)]
    pub fn end_pop(pop: usize, node: u32, o0: u64, o1: u64, fetched: u64,
                   cand_len: usize, res_len: usize,
                   t0: Option<(std::time::Instant, u64)>) {
        if path().is_none() {
            return;
        }
        let Some((t0h, start)) = POP_T0.with(|s| s.borrow_mut().take()) else {
            return;
        };
        let total = t0h.elapsed().as_nanos() as u64;
        let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
        REC.with(|r| {
            let rec = *r.borrow();
            // always-on histogram charge
            let tb = if total == 0 { 0 } else { 63 - total.leading_zeros() };
            let tb = tb.min(39) as usize;
            HIST[tb].fetch_add(1, Ordering::Relaxed);
            let adm_b = |v: u64| -> usize {
                let i = ADM_BUCKETS.partition_point(|&b| b <= v);
                (i.saturating_sub(1)).min(7)
            };
            HIST[40 + adm_b(rec.cand)].fetch_add(1, Ordering::Relaxed);
            HIST[48 + adm_b(rec.res)].fetch_add(1, Ordering::Relaxed);
            if fetched == 0 {
                HIST[56].fetch_add(1, Ordering::Relaxed);
            }
            HIST[57].fetch_add(1, Ordering::Relaxed);
            HIST[58].fetch_add(total, Ordering::Relaxed);
            // full row for the sampled stream only
            if let Some((_, _)) = t0 {
                BUF.with(|b| b.borrow_mut().push((serial, pop as u64, node as u64,
                    o0, o1, total, rec.ph, rec.cand, rec.res, rec.blk,
                    cand_len as u64, res_len as u64, fetched, start)));
            }
        });
    }

    /// Charge the per-query results drain (called at the drain site).
    #[inline(always)]
    pub fn set_drain(t: Option<std::time::Instant>) {
        if let Some(t) = t {
            DRAIN_NS.with(|d| *d.borrow_mut() = t.elapsed().as_nanos() as u64);
        }
    }

    /// Append this query's pop rows + the per-query sidecar; bump q.
    /// Called from search_layer next to sweep::flush().
    pub fn flush_q(walk_ns: u64, out_len: usize) {
        let p = match path() {
            None => return,
            Some(p) => p,
        };
        let q = QIDX.fetch_add(1, Ordering::Relaxed);
        let drain = DRAIN_NS.with(|d| d.replace(0));
        BUF.with(|b| {
            let mut v = b.borrow_mut();
            if v.is_empty() {
                return;
            }
            let mut f = OpenOptions::new().create(true).append(true)
                .open(p).expect("YP_POPLOG open");
            let mut s = String::with_capacity(v.len() * 96);
            for (serial, pop, node, o0, o1, total, ph, cand, res, blk,
                 clen, rlen, fetched, start) in v.iter() {
                // passa = block-loop time not in kernel/visit/sort/admit
                let passa = ph[EVLOOP]
                    .saturating_sub(ph[KEVAL]).saturating_sub(ph[VISIT])
                    .saturating_sub(ph[SORT]).saturating_sub(ph[ADMIT]);
                s.push_str(&format!(
                    "{q},{serial},{pop},{node},{o0},{o1},{total},{pre},{passa},{keval},{vis},{sort},{adm},{scal},{popheap},{cand},{res},{blk},{clen},{rlen},{fetched},{start}\n",
                    pre = ph[PRE], keval = ph[KEVAL], vis = ph[VISIT],
                    sort = ph[SORT], adm = ph[ADMIT], scal = ph[SCALAR],
                    popheap = ph[POP]));
            }
            f.write_all(s.as_bytes()).expect("YP_POPLOG write");
            let pops = v.len();
            v.clear();
            let mut g = OpenOptions::new().create(true).append(true)
                .open(format!("{p}.q")).expect("YP_POPLOG.q open");
            g.write_all(format!("{q},{walk_ns},{drain},{pops},{out_len}\n").as_bytes())
                .expect("YP_POPLOG.q write");
        });
        // gf_p1 P1: running histogram totals (last line = final) — one cheap
        // line per MAIN-loop query (autotune walks excluded, same contract
        // as the pop rows) so no atexit hook is needed.
        if !REC_ON.load(Ordering::Relaxed) {
            return;
        }
        let mut h = OpenOptions::new().create(true).append(true)
            .open(format!("{p}.hist")).expect("YP_POPLOG.hist open");
        let line: String = (0..HIST_N).map(|i|
            HIST[i].load(Ordering::Relaxed).to_string())
            .collect::<Vec<_>>().join(",");
        h.write_all(format!("{q},{line}\n").as_bytes())
            .expect("YP_POPLOG.hist write");
    }
}

/// GF_P1 (2026-10-24, PER-STEP COST program P3): bound-certified lane
/// SCREEN retest at the NEW top-ef semantics. The B15 screen was killed at
/// the OLD broken semantics (the results pool never filled -> 99.7%
/// admit-all -> any screen skipped admitted lanes, 371k wrong-skips). At
/// YP_MR_TOPK=1 the pool FILLS and the pass-3 thresholds are real, so
/// certify-then-skip gets an honest retest. Certified bound, DOT units,
/// against the exact pass-3 cand gate (block-entry worst0):
///   dthr_c(t) = (nr2[t] - (worst0 + tau)) / (k_inv[t] * nr_q)
///   MAX-UCB (sound):  ub = pre_G + sum_{g>=G} max(0,scales[g])*8700 + sum_mn
///     pre_G = sum_{g<G} scales[g]*(u01+u23) over the lane's first G 2-bit
///     code bytes; per-group contribution <= scales[g]*8700 (u01+u23 <=
///     2*((255<<4)|255)), f64 accumulation. ub >= dot ALWAYS (modulo ~1e-7
///     f32 rounding, labeled) -> wrong-skip ~0 BY CONSTRUCTION.
///   STAT (statistical, the B15-probe band shape): ub = pre_G + 2*mn_G +
///     z*sig_G, sig_G = std over 1024 sampled code rows of the suffix raw
///     dot under the FIRST query's tables (once per process, labeled; the
///     offline exact replay gf_p1_screen.py recomputes per-run sigmas).
///     NOT sound — wrong-skips counted by the offline replay + by live
///     recall regression.
/// Soundness of the pop-entry worst0: results' worst key is non-increasing
/// over the walk (eviction removes the worst; admissions must beat it), so
/// certifying against the POP-ENTRY worst0 is conservative for every later
/// block of the pop. Screening fires only when results.len() >= ef (the
/// pool is full — the admit-all early walk is left untouched).
/// Arms (runtime env, default OFF = zero behavioral change, guard-verified):
///   YP_GF_SCREEN=G    (>0): screen armed, prefix G groups (max-UCB band)
///   YP_GF_SCREEN_STAT=z(>0): statistical band at z sigma (same G)
///   YP_GF_SCREEN_SHADOW=1  : decide + count only, walk untouched
/// ACT skips drop the lane BEFORE the visited-mark/kernel (no visited mark —
/// re-reachable via another neighbor, the conservative B15 semantic) and
/// count as PRUNED for the EDGE_HOPS "evals that fed the walk" convention.
/// lf2b + prep2 only (the champion scoring path); any other arm disables
/// the screen with one loud warning. Summary line: [gf_p1] (atexit).
pub mod gf_p1 {
    use super::RqPrep;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;

    /// per-group contribution ceiling: u01+u23 <= 2*((255u8<<4)|255).
    const UMAX: f64 = 8700.0;

    static G: OnceLock<u32> = OnceLock::new();
    static Z: OnceLock<f32> = OnceLock::new();
    static SHADOW: OnceLock<bool> = OnceLock::new();
    static SIG: OnceLock<(f64, f64)> = OnceLock::new(); // (mean, std) of suf_part
    static REG: std::sync::Once = std::sync::Once::new();
    static WARN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static DISARM: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    pub static CONSIDERED: AtomicU64 = AtomicU64::new(0); // unvisited lanes screened
    pub static CERT_SKIP: AtomicU64 = AtomicU64::new(0);  // skip decisions (shadow+act)
    pub static ACT_SKIP: AtomicU64 = AtomicU64::new(0);   // lanes actually dropped

    fn g() -> u32 {
        *G.get_or_init(|| std::env::var("YP_GF_SCREEN").ok()
            .and_then(|v| v.parse().ok()).unwrap_or(0))
    }
    pub fn z() -> f32 {
        *Z.get_or_init(|| std::env::var("YP_GF_SCREEN_STAT").ok()
            .and_then(|v| v.parse().ok()).unwrap_or(0.0))
    }
    pub fn shadow() -> bool {
        *SHADOW.get_or_init(|| std::env::var("YP_GF_SCREEN_SHADOW")
            .map(|v| v == "1").unwrap_or(false))
    }
    pub fn armed() -> bool {
        if g() > 0 {
            register_report();
            true
        } else {
            false
        }
    }
    /// Loud once: armed but the current arm can't screen (not lf2b/prep2).
    pub fn disarm_warn(msg: &str) {
        if !DISARM.swap(true, Ordering::Relaxed) {
            eprintln!("[gf_p1] WARNING: {msg} — screen DISABLED this run");
        }
    }

    fn register_report() {
        REG.call_once(|| unsafe {
            libc::atexit(report);
        });
    }

    extern "C" fn report() {
        if !armed() {
            return;
        }
        let considered = CONSIDERED.load(Ordering::Relaxed);
        let act = ACT_SKIP.load(Ordering::Relaxed);
        eprintln!("[gf_p1] screen report: G={} z={:.2} shadow={} considered={} cert_skip={} act_skip={} evals_saved_frac={:.4}",
            g(), z(), shadow(), considered,
            CERT_SKIP.load(Ordering::Relaxed), act,
            if considered == 0 { 0.0 } else { act as f64 / considered as f64 });
    }

    /// suffix max-UCB over groups [G, gg) plus sum_mn (f64, query-constant;
    /// hoisted once per pop).
    pub fn suffix_ub(pre: &RqPrep, gg: usize) -> f64 {
        let g0 = g() as usize;
        let mut ub = pre.sum_mn as f64;
        for j in g0..gg {
            ub += (pre.scales[j] as f64).max(0.0) * UMAX;
        }
        ub
    }

    /// 2 * sum of the per-group table minima over [0, G) — the stat band's
    /// prefix offset (query-constant; hoisted once per pop).
    pub fn mn_prefix(pre: &RqPrep) -> f64 {
        let g0 = g() as usize;
        let mut m = 0f64;
        for j in 0..g0 {
            m += pre.mn[j] as f64;
        }
        2.0 * m
    }

    /// raw prefix dot sum_{g<G} scales[g]*(u01+u23) of lane t (f64).
    #[inline]
    pub fn prefix(pre: &RqPrep, carr: &[u8], cstride: usize, t: usize) -> f64 {
        let g0 = g() as usize;
        let base = t * cstride;
        let mut acc = 0f64;
        for j in 0..g0 {
            let c = carr[base + j];
            let tb = &pre.tables[j * 64..j * 64 + 64];
            let i01 = (c >> 4) as usize;
            let i23 = (c & 15) as usize;
            let u01 = (((tb[i01] as u16) << 4) | tb[16 + i01] as u16) as f64;
            let u23 = (((tb[32 + i23] as u16) << 4) | tb[48 + i23] as u16) as f64;
            acc += pre.scales[j] as f64 * (u01 + u23);
        }
        acc
    }

    /// calibrated (mean, sigma) of the suffix part suf_part = dot - p_G =
    /// suf_raw + 2*mn(suffix) over 1024 stride-spaced code rows, under the
    /// FIRST query's tables (once per process — labeled approximation; the
    /// offline exact replay gf_p1_screen.py recomputes per-run moments).
    /// THE MEAN IS NOT OPTIONAL: at G=4 the suffix mean is ~8 sigma — the
    /// mean-less band (the B15-probe formula) certifies ~95% of lanes with
    /// ~16% wrong-skips (the B15 killer-2 mechanism identified).
    pub fn calib_sig(pre: &RqPrep, carr: &[u8], cstride: usize, n: usize, gg: usize) -> (f64, f64) {
        register_report();
        if let Some(v) = SIG.get() {
            return *v;
        }
        let g0 = g() as usize;
        let k = 1024usize.min(n);
        let mn_suf: f64 = pre.mn[g0..gg].iter().map(|m| *m as f64).sum::<f64>() * 2.0;
        let mut suf = Vec::with_capacity(k);
        for i in 0..k {
            let t = (i * n / k).min(n - 1);
            suf.push(suffix_raw(pre, carr, cstride, t, g0, gg) + mn_suf);
        }
        let mean = suf.iter().sum::<f64>() / suf.len() as f64;
        let var = suf.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>()
            / suf.len() as f64;
        let out = (mean, var.sqrt());
        let _ = SIG.set(out);
        out
    }

    #[inline]
    fn suffix_raw(pre: &RqPrep, carr: &[u8], cstride: usize, t: usize,
                  g0: usize, gg: usize) -> f64 {
        let base = t * cstride;
        let mut acc = 0f64;
        for j in g0..gg {
            let c = carr[base + j];
            let tb = &pre.tables[j * 64..j * 64 + 64];
            let i01 = (c >> 4) as usize;
            let i23 = (c & 15) as usize;
            let u01 = (((tb[i01] as u16) << 4) | tb[16 + i01] as u16) as f64;
            let u23 = (((tb[32 + i23] as u16) << 4) | tb[48 + i23] as u16) as f64;
            acc += pre.scales[j] as f64 * (u01 + u23);
        }
        acc
    }
}

/// GF_P1 (P3): per-lane prefix-dot PROBE for the offline exact screen
/// replay (gf_p1_screen.py). STRICTLY cfg(prof), runtime-gated on
/// YP_GFP1_PROBE=<path> (new file; the banked b15 hdrprobe schema and its
/// tools stay untouched). lf2b arm ONLY — prefixes are read from the flat
/// code array (carr[t*cstride + g], the gather's own layout; hdrprobe's
/// block-major layout does not exist in this arm). One row per BLOCK:
///   32 lane slots x 7 f32 (dot, p4, p8, p16, p24, dthr_c, dthr_r) +
///   8 f32 trailer (worst0, tau, nr_q, len0, nvalid, pop, deg, blk) — the
///   b15_screen.py trailer convention verbatim (replay-compatible).
///   pK = raw prefix dot over the first K groups + 2*mn_prefix(K) (the
///   hdrprobe/B15 prefix convention, dot-comparable).
/// Sidecar <path>.meta: one line per query flush (q, groups, sum_mn,
/// scales[0..groups], mn[0..groups]) — the max-UCB band's query constants.
/// Observation-only: every value is read, nothing is pushed or skipped.
#[cfg(feature = "prof")]
pub mod gf_p1probe {
    use std::cell::RefCell;
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;

    pub const LANES: usize = 32;
    pub const NF: usize = 8; // dot, p4, p8, p16, p24, dthr_c, dthr_r, lane
    pub const ROW_F32: usize = LANES * NF + 8;
    type Row = [f32; ROW_F32];

    thread_local! {
        static BUF: RefCell<Vec<Row>> = const { RefCell::new(Vec::new()) };
        static META: RefCell<Option<(u32, usize, f32, Vec<f32>, Vec<f32>)>> =
            const { RefCell::new(None) };
    }
    static PATH: OnceLock<Option<String>> = OnceLock::new();
    static QIDX: AtomicU64 = AtomicU64::new(0);

    #[inline(always)]
    fn path() -> Option<&'static str> {
        PATH.get_or_init(|| std::env::var("YP_GFP1_PROBE").ok()
            .filter(|s| !s.is_empty())).as_deref()
    }

    #[inline(always)]
    pub fn enabled() -> bool {
        path().is_some()
    }

    /// open a NaN-filled row with the trailer (same contract as
    /// hdrprobe::begin_block — replay-compatible).
    #[inline(always)]
    pub fn begin_block(worst0: f32, tau: f32, nr_q: f32, len0: f32,
                       nvalid: f32, pop: f32, deg: f32, blk: f32) {
        // gate only on the MAIN ef loop (the gf autotune's 24 warmup walks
        // are excluded from every gate counter; the probe must not record
        // them either — the gf_mr1 25x lesson).
        if path().is_none() || !super::poplog::recording() {
            return;
        }
        BUF.with(|b| {
            let mut v = b.borrow_mut();
            let mut row: Row = [f32::NAN; ROW_F32];
            let t = LANES * NF;
            row[t] = worst0;
            row[t + 1] = tau;
            row[t + 2] = nr_q;
            row[t + 3] = len0;
            row[t + 4] = nvalid;
            row[t + 5] = pop;
            row[t + 6] = deg;
            row[t + 7] = blk;
            v.push(row);
        });
    }

    /// fill one lane slot of the current (last-opened) row.
    #[inline(always)]
    pub fn lane(dot: f32, p4: f32, p8: f32, p16: f32, p24: f32,
                dthr_c: f32, dthr_r: f32, lane: f32) {
        if path().is_none() || !super::poplog::recording() {
            return;
        }
        BUF.with(|b| {
            let mut v = b.borrow_mut();
            if let Some(row) = v.last_mut() {
                let o = lane as usize * NF;
                row[o] = dot;
                row[o + 1] = p4;
                row[o + 2] = p8;
                row[o + 3] = p16;
                row[o + 4] = p24;
                row[o + 5] = dthr_c;
                row[o + 6] = dthr_r;
                row[o + 7] = lane; // unused slot keeps the 8-stride
            }
        });
    }

    /// stash this query's band constants for the .meta sidecar.
    #[inline(always)]
    pub fn note_meta(groups: usize, sum_mn: f32, scales: &[f32], mn: &[f32]) {
        if path().is_none() || !super::poplog::recording() {
            return;
        }
        META.with(|m| {
            *m.borrow_mut() = Some((0, groups, sum_mn,
                scales[..groups].to_vec(), mn[..groups].to_vec()));
        });
    }

    pub fn flush() {
        let p = match path() {
            None => return,
            Some(p) => p,
        };
        let q = QIDX.fetch_add(1, Ordering::Relaxed);
        BUF.with(|b| {
            let mut v = b.borrow_mut();
            if v.is_empty() {
                return;
            }
            let mut f = OpenOptions::new().create(true).append(true)
                .open(p).expect("YP_GFP1_PROBE open");
            let mut bytes = Vec::with_capacity(v.len() * ROW_F32 * 4);
            for row in v.iter() {
                bytes.extend_from_slice(bytemuck_cast(row));
            }
            f.write_all(&bytes).expect("YP_GFP1_PROBE write");
            v.clear();
        });
        META.with(|m| {
            let meta = m.borrow_mut().take();
            if let Some((_, groups, sum_mn, scales, mn)) = meta {
                let mut f = OpenOptions::new().create(true).append(true)
                    .open(format!("{p}.meta")).expect("YP_GFP1_PROBE.meta open");
                let mut s = format!("{q},{groups},{sum_mn:e}");
                for v in scales.iter().chain(mn.iter()) {
                    s.push_str(&format!(",{v:e}"));
                }
                s.push('\n');
                f.write_all(s.as_bytes()).expect("YP_GFP1_PROBE.meta write");
            }
        });
    }

    #[inline]
    fn bytemuck_cast(row: &Row) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(row.as_ptr() as *const u8, ROW_F32 * 4)
        }
    }
}

/// GLASSFOOT G3 (gf_c): per-CHUNK covered/uncovered scoring-time probe —
/// the MECHANISM half of the G3 gate (PASS needs covered >= 1.3x cheaper
/// than uncovered, same-session medians; DESIGN_GLASSFOOT_20261021 G3).
/// STRICTLY compile-gated behind `prof` (the 2026-10-17 lesson: no
/// runtime timers in the default build — the paired timing gate runs this
/// same binary with the probe disarmed, zero timer cost) and runtime-gated
/// on YP_GF_PFLOG=<path> (separate file from the block-13 sweeper so the
/// banked 7-col schema and its tools stay untouched).
/// SCHEMA (gf-pf-chunk-v1): q,pop,blk,chunk,covered,lat_ns,nlive
///   covered = the chunk's head STAGED index >= po — its code lines had a
///   prefetch issued earlier in THIS pop (chunk 0 at any po > 0 is always
///   uncovered: the within-run contrast stratum; a chunk whose head is
///   < po but whose tail crosses po is conservatively counted uncovered).
///   lat_ns = the chunk body only (docs8 build + issue + gather + dots
///   writeback) — the mechanism issue cost lands in the issuing chunk, so
///   both strata carry their own issue overhead symmetrically.
/// One search_layer call = one query; rows buffered per-thread, flushed
/// (append, q-prefixed) at walk end next to sweep::flush().
#[cfg(feature = "prof")]
pub mod gfsw {
    use std::cell::RefCell;
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;

    // (pop, blk, chunk, covered, lat_ns, nlive)
    type Row = (u64, u64, u64, u8, u64, u64);
    thread_local! {
        static BUF: RefCell<Vec<Row>> = const { RefCell::new(Vec::new()) };
    }
    static PATH: OnceLock<Option<String>> = OnceLock::new();
    static QIDX: AtomicU64 = AtomicU64::new(0);

    #[inline(always)]
    fn path() -> Option<&'static str> {
        PATH.get_or_init(|| std::env::var("YP_GF_PFLOG").ok()
            .filter(|s| !s.is_empty())).as_deref()
    }

    #[inline(always)]
    pub fn on() -> bool {
        path().is_some()
    }

    #[inline(always)]
    pub fn log(pop: usize, blk: u64, chunk: u64, covered: u8,
               t0: Option<std::time::Instant>, nlive: u64) {
        if path().is_none() {
            return;
        }
        if let Some(t0) = t0 {
            BUF.with(|b| b.borrow_mut().push(
                (pop as u64, blk, chunk, covered,
                 t0.elapsed().as_nanos() as u64, nlive)));
        }
    }

    pub fn flush() {
        let p = match path() {
            None => return,
            Some(p) => p,
        };
        let q = QIDX.fetch_add(1, Ordering::Relaxed);
        BUF.with(|b| {
            let mut v = b.borrow_mut();
            if v.is_empty() {
                return;
            }
            let mut f = OpenOptions::new().create(true).append(true)
                .open(p).expect("YP_GF_PFLOG open");
            let mut s = String::with_capacity(v.len() * 48);
            for (pop, blk, chunk, covered, lat, nlive) in v.iter() {
                s.push_str(&format!("{q},{pop},{blk},{chunk},{covered},{lat},{nlive}\n"));
            }
            f.write_all(s.as_bytes()).expect("YP_GF_PFLOG write");
            v.clear();
        });
    }
}

/// GLASSFOOT G3 (gf_c): NON-prof stub so the walk code can reference
/// gfsw::on()/log() unconditionally-ish sites without cfg noise in the hot
/// loop; the timer only exists in prof builds. (The lf2b chunk body keeps
/// its probe calls behind #[cfg(feature = "prof")] explicitly; this stub
/// exists only so `use` sites compile in both configurations.)
#[cfg(not(feature = "prof"))]
pub mod gfsw {
    #[inline(always)]
    pub fn on() -> bool { false }
}

/// BUILDER BLOCK 27 (MX1 EVT, 2026-10-20): certified-early-stop TRACE
/// apparatus for MOAT MX1 phase 1 (offline certificate analysis; the walk
/// itself is untouched). STRICTLY compile-gated behind `prof` and runtime-
/// gated on YP_EVT_LOG=<path> (separate file from the block-13 sweeper so the
/// banked 7-col YP_SWEEP_LOG schema and its analysis tools stay untouched).
/// One row per POP INCLUDING the terminal break pop (the block-13 sweeper
/// excludes it; MX1 needs it — it is the actual walk end per query).
/// SCHEMA (mx1-evt-trace-v1, pre-registered in
/// ~/yp_ann/REGISTRY_MX1_20261020.md):
///   q,pop,node,cd_bits,fm_bits,bw_bits,ma_bits,rlen
///   cd_bits = popped node's key (f32::to_bits) — NONDECREASING across pops
///     (min-heap pop order).
///   fm_bits = FRONTIER MIN = candidates.peek() AFTER this pop, BEFORE edge
///     expansion = the best est key any future pop can have (heap-order
///     sound; a popped node's downhill neighbor can still decode smaller —
///     that is the labeled heuristic gap the offline simulation checks).
///     u32::MAX-bits sentinel when the heap is empty.
///   bw_bits = BAND WORST = results.peek() at the same pre-expansion moment
///     = ef-th (2048th) best rank key = the band admission threshold = the
///     walk's own break threshold (rabitq.rs `cd > worst`). Context column.
///   ma_bits = min rank key ADMITTED TO results during this pop's edge
///     expansion (u32::MAX sentinel if none) — the bit-identity simulation
///     input: a post-stop admission with key < K100_final (+margin) would
///     change the est-top-100.
///   rlen    = results.len() at the same pre-expansion moment (the band must
///     hold >= 100 entries for a top-100 to exist at stop time).
/// Per-query sidecar (<path>.q): q,pops,k100_bits,out_len where k100_bits =
/// f32::to_bits of out[99] (100th-smallest rank key of the final band == the
/// gate's band anchor) and pops = rows written this query (includes the break
/// pop). Keys may be negative — BITS ARE NOT ORDER-ISOMORPHIC for f32; the
/// analysis must decode via f32::from_bits before comparing.
#[cfg(feature = "prof")]
pub mod evt {
    use std::cell::RefCell;
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::OnceLock;

    /// Per-pop capture, created at the post-pop / pre-expansion moment.
    pub struct Pop {
        pub cd_bits: u32,
        pub fm_bits: u32,
        pub bw_bits: u32,
        pub ma: f32,       // running min admitted rank key this pop (f32 compare)
        pub ma_set: bool,
        pub rlen: u64,
    }

    thread_local! {
        static BUF: RefCell<Vec<(u64, u64, u32, u32, u32, u32, u64)>> =
            const { RefCell::new(Vec::new()) };
    }
    static PATH: OnceLock<Option<String>> = OnceLock::new();
    static QIDX: AtomicU64 = AtomicU64::new(0);
    static BANNER: AtomicBool = AtomicBool::new(false);

    #[inline(always)]
    fn path() -> Option<&'static str> {
        PATH.get_or_init(|| std::env::var("YP_EVT_LOG").ok()
            .filter(|s| !s.is_empty())).as_deref()
    }

    #[inline(always)]
    pub fn on() -> bool {
        path().is_some()
    }

    fn banner() {
        if !BANNER.swap(true, Ordering::Relaxed) {
            eprintln!("[yp-evt] ARMED: MX1 per-pop key columns (cd,fm,bw,ma,rlen) + \
per-query K100 sidecar active (mx1-evt-trace-v1) — walk logic untouched");
        }
    }

    /// Capture the post-pop / pre-expansion moment. `fm` is the candidates
    /// heap min AFTER the pop (None = empty); `bw` is the results heap worst.
    #[inline(always)]
    pub fn begin_pop(cd: f32, fm: Option<f32>, bw: f32, rlen: usize) -> Option<Pop> {
        if !on() {
            return None;
        }
        banner();
        Some(Pop {
            cd_bits: cd.to_bits(),
            fm_bits: fm.map(|f| f.to_bits()).unwrap_or(u32::MAX),
            bw_bits: bw.to_bits(),
            ma: f32::MAX,
            ma_set: false,
            rlen: rlen as u64,
        })
    }

    /// Track the minimum rank key admitted to `results` this pop.
    #[inline(always)]
    pub fn note_admit(p: &mut Option<Pop>, rk: f32) {
        if let Some(p) = p {
            if !p.ma_set || rk < p.ma {
                p.ma = rk;
                p.ma_set = true;
            }
        }
    }

    /// Buffer the row for this pop (ma = MAX sentinel when nothing admitted).
    #[inline(always)]
    pub fn log(p: Option<Pop>, pop: usize, node: u32) {
        let Some(p) = p else { return; };
        if !on() {
            return;
        }
        let ma_bits = if p.ma_set { p.ma.to_bits() } else { u32::MAX };
        BUF.with(|b| b.borrow_mut().push(
            (pop as u64, node as u64, p.cd_bits, p.fm_bits, p.bw_bits, ma_bits, p.rlen)));
    }

    /// Flush per-pop rows + the per-query sidecar line; bump the query index.
    /// Called from search_layer next to sweep::flush().
    pub fn flush_q(out_len: usize, k100_bits: u32) {
        let p = match path() {
            None => return,
            Some(p) => p,
        };
        let q = QIDX.fetch_add(1, Ordering::Relaxed);
        BUF.with(|b| {
            let mut v = b.borrow_mut();
            let mut f = OpenOptions::new().create(true).append(true)
                .open(p).expect("YP_EVT_LOG open");
            let mut s = String::with_capacity(v.len() * 70 + 64);
            for (pop, node, cd, fm, bw, ma, rlen) in v.iter() {
                s.push_str(&format!("{q},{pop},{node},{cd:#x},{fm:#x},{bw:#x},{ma:#x},{rlen}\n"));
            }
            f.write_all(s.as_bytes()).expect("YP_EVT_LOG write");
            let pops = v.len();
            v.clear();
            let mut g = OpenOptions::new().create(true).append(true)
                .open(format!("{p}.q")).expect("YP_EVT_LOG.q open");
            g.write_all(format!("{q},{pops},{k100_bits:#x},{out_len}\n").as_bytes())
                .expect("YP_EVT_LOG.q write");
        });
    }
}

/// BUILDER BLOCK 15 (2026-10-18): YPT4 SCREEN PROBE — per-lane block-15
/// screen-quality instrumentation, STRICTLY compile-gated behind `prof`
/// (production builds do not contain this module) and runtime-gated on
/// YP_HDRPROBE_LOG=<path>. One row per (pop, block): 32 lane slots x 8 f32
/// (dot, prefix@G=1,4,16,32 groups, dthr_cand, dthr_res, lane_idx; NaN =
/// lane not visited this block) + 8 f32 trailer (worst0, tau, nr_q, len0,
/// nvalid, pop, deg, blk). The probe answers OFFLINE whether a prefix-header
/// certified screen can cut fetched volume: per-lane keep rates at band
/// multipliers, block-cull rates, projected bytes/pop. Walk semantics
/// untouched (records only what the unmodified walk computed).
#[cfg(feature = "prof")]
pub mod hdrprobe {
    use std::cell::RefCell;
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;

    pub const LANES: usize = 32;
    pub const NF: usize = 8; // f32 per lane slot / trailer
    pub const ROW_F32: usize = LANES * NF + NF;
    type Row = [f32; ROW_F32];

    thread_local! {
        static BUF: RefCell<Vec<Row>> = const { RefCell::new(Vec::new()) };
    }
    static PATH: OnceLock<Option<String>> = OnceLock::new();
    static QIDX: AtomicU64 = AtomicU64::new(0);

    #[inline(always)]
    fn path() -> Option<&'static str> {
        PATH.get_or_init(|| std::env::var("YP_HDRPROBE_LOG").ok()
            .filter(|s| !s.is_empty())).as_deref()
    }

    /// MOAT M2: true when the probe is armed (YP_HDRPROBE_LOG set). The pass-B
    /// caller block uses this to skip its acc computation entirely when the
    /// probe is off — the computation feeds only hdrprobe rows.
    #[inline(always)]
    pub fn enabled() -> bool {
        path().is_some()
    }

    /// Open a fresh row: all lane slots NaN (unvisited marker), trailer filled.
    #[inline(always)]
    pub fn begin_block(worst0: f32, tau: f32, nr_q: f32, len0: f32,
                       nvalid: f32, pop: f32, deg: f32, blk: f32) {
        if path().is_none() {
            return;
        }
        BUF.with(|b| {
            let mut v = b.borrow_mut();
            let mut row: Row = [f32::NAN; ROW_F32];
            let t = LANES * NF;
            row[t] = worst0;
            row[t + 1] = tau;
            row[t + 2] = nr_q;
            row[t + 3] = len0;
            row[t + 4] = nvalid;
            row[t + 5] = pop;
            row[t + 6] = deg;
            row[t + 7] = blk;
            v.push(row);
        });
    }

    /// Fill one lane slot of the current (last-opened) row.
    #[inline(always)]
    pub fn lane(dot: f32, p1: f32, p4: f32, p16: f32, p32: f32,
                dthr_c: f32, dthr_r: f32, lane: f32) {
        if path().is_none() {
            return;
        }
        BUF.with(|b| {
            let mut v = b.borrow_mut();
            if let Some(row) = v.last_mut() {
                let o = lane as usize * NF;
                row[o] = dot;
                row[o + 1] = p1;
                row[o + 2] = p4;
                row[o + 3] = p16;
                row[o + 4] = p32;
                row[o + 5] = dthr_c;
                row[o + 6] = dthr_r;
                row[o + 7] = lane;
            }
        });
    }

    /// Append buffered rows with the current query index, then bump it.
    pub fn flush() {
        let p = match path() {
            None => return,
            Some(p) => p,
        };
        let q = QIDX.fetch_add(1, Ordering::Relaxed);
        BUF.with(|b| {
            let mut v = b.borrow_mut();
            if v.is_empty() {
                return;
            }
            let mut f = OpenOptions::new().create(true).append(true)
                .open(p).expect("YP_HDRPROBE_LOG open");
            let mut hdr = Vec::with_capacity(v.len() * (8 + ROW_F32 * 4));
            for row in v.iter() {
                hdr.extend_from_slice(&q.to_le_bytes());
                let bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(row.as_ptr() as *const u8, ROW_F32 * 4)
                };
                hdr.extend_from_slice(bytes);
            }
            f.write_all(&hdr).expect("YP_HDRPROBE_LOG write");
            v.clear();
        });
    }
}

/// Track A step 4: monotone f32→u32 rank map (transcribed from
/// pq_hnsw::sort_key) packed with the node id into ONE u64 heap word:
///   word = (rq_sort_key(rank) as u64) << 32 | node as u64
/// u64 order == (rank, node) lexicographic order — clean integer compare, no
/// NaN fallback path, deterministic node-id tie-break.
#[inline(always)]
fn rq_sort_key(d: f32) -> u32 {
    let bits = d.to_bits();
    bits ^ (((bits as i32) >> 31) as u32 | 0x8000_0000)
}

#[inline(always)]
fn rq_unsort_key(k: u32) -> f32 {
    // NOTE: explicit parens — the pq_hnsw transcription `k ^ (((!k) as i32) >>
    // 31) as u32 | 0x8000_0000` parses as `(k ^ (...)) | 0x8000_0000` (`as`
    // binds tighter than `^`/`|`), which is a WRONG inverse for inputs whose
    // sort_key has the high bit set (positive ranks). Latent in pq_hnsw
    // because its ADC scores are >= 0 (only the high-bit-clear branch is
    // ever taken); STEP-4 ranks are negative for all good candidates, so the
    // bug fires immediately (recall 0.0226, b5_s4_heap.log).
    f32::from_bits(k ^ ((((!k) as i32) >> 31) as u32 | 0x8000_0000))
}

#[inline(always)]
fn pack_key(rank: f32, node: u32) -> u64 {
    (rq_sort_key(rank) as u64) << 32 | node as u64
}

#[inline(always)]
fn unpack_key(w: u64) -> f32 {
    rq_unsort_key((w >> 32) as u32)
}

#[inline(always)]
fn unpack_node(w: u64) -> u32 {
    w as u32
}

/// 4-ary min-heap over packed-u64 words (replaces both BinaryHeaps).
/// Council spec Q1: halves the dependent sift-chain depth vs binary
/// (~log4(n) levels, each level one L1 parent load → ~20 cycles/push saved),
/// and the packed key removes the reversed-partial_cmp f32 compare. Pop
/// yields ASCENDING keys (best first), same as the old Fk heap.
struct MinHeap4 {
    a: Vec<u64>,
}

impl MinHeap4 {
    #[inline]
    fn with_capacity(c: usize) -> Self {
        MinHeap4 { a: Vec::with_capacity(c) }
    }
    #[inline]
    fn len(&self) -> usize {
        self.a.len()
    }
    #[inline]
    fn is_empty(&self) -> bool {
        self.a.is_empty()
    }
    #[inline]
    fn peek(&self) -> Option<u64> {
        self.a.first().copied()
    }
    fn push(&mut self, v: u64) {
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
    fn pop(&mut self) -> u64 {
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
    /// GLASSFOOT X0 autopsy: the n-th best (smallest) key in the heap —
    /// pop-ascending order on a scratch copy. Used once per query at walk
    /// end for the TRUE band cutoff (results-set 500th-best est key); the
    /// raw peek is the BEST key, not the frontier bound (popdump-verified).
    #[cfg(feature = "autopsy")]
    fn nth_best(&self, n: usize) -> Option<f32> {
        let mut scratch = self.a.clone();
        let mut out = None;
        for _ in 0..n {
            if scratch.is_empty() { return None; }
            let top = scratch[0];
            let last = scratch.pop().unwrap();
            if !scratch.is_empty() {
                let mut i = 0usize;
                loop {
                    let c0 = 4 * i + 1;
                    if c0 >= scratch.len() { break; }
                    let mut mc = c0;
                    let mut mv = scratch[c0];
                    for c in (c0 + 1)..(c0 + 4).min(scratch.len()) {
                        if scratch[c] < mv { mv = scratch[c]; mc = c; }
                    }
                    if mv >= last { break; }
                    scratch[i] = mv;
                    i = mc;
                }
                scratch[i] = last;
            }
            out = Some(unpack_key(top));
        }
        out
    }
}

/// MATCH-RIVALS ARM 0 (gf_mr0, 2026-10-23): textbook top-ef RESULTS-set
/// semantics — the council Seat-A verdict surgery (MEASUREMENT_LEDGER ~13:5x,
/// REGISTRY_MATCHRIVALS_20261023 Arm 0, pre-registered since X0 §4.3).
/// THE BANKED PATHOLOGY (MinHeap4 as results pool): peek() exposed the
/// BEST-found key (a min-heap's root), eviction pop() removed the BEST, and
/// the terminal break fired when the popped frontier key exceeded the
/// BEST-found — at small ef the results set froze at the first ~ef admits of
/// the entry bubble (ef512: 20 pops quit-instant; ef64: 53,034 pops
/// churn-forever; X0 popdump-verified). TEXTBOOK TOP-EF (glass/HNSW ef =
/// capacity semantics): the set holds the ef BEST keys; peek() exposes the
/// WORST of them; eviction removes the WORST; termination fires when the
/// candidates' best key exceeds the results' WORST. TopEf is the exact
/// mirror-image of MinHeap4 (4-ary, same packed-u64 total order, inverted
/// comparisons): push is a sift-up with `parent >= v` break; pop moves the
/// LARGEST child up while it exceeds `last`. peek/pop therefore expose the
/// WORST (largest) key; a full drain pops DESCENDING (worst first) — the
/// drain consumer (search) re-sorts ascending, so result order is unaffected.
/// ENV-GATED via ResPool (YP_MR_TOPK=1; default OFF = MinHeap4, bit-identical
/// by construction — ResPool::Heap delegates to the untouched MinHeap4 and
/// the lazy-eviction loop's textual change is pop-for-pop identical on the
/// OFF arm; the banked anchor numbers are the guard).
struct TopEf {
    /// 4-ary MAX-heap over packed-u64 words: a[0] = the WORST key of the set.
    a: Vec<u64>,
}

impl TopEf {
    #[inline]
    fn with_capacity(c: usize) -> Self {
        TopEf { a: Vec::with_capacity(c) }
    }
    #[inline]
    fn len(&self) -> usize {
        self.a.len()
    }
    #[inline]
    fn is_empty(&self) -> bool {
        self.a.is_empty()
    }
    /// The WORST (largest) key of the set — the ef-th-best band bound.
    #[inline]
    fn peek(&self) -> Option<u64> {
        self.a.first().copied()
    }
    fn push(&mut self, v: u64) {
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
    /// Removes and returns the WORST (largest) key — the textbook eviction.
    fn pop(&mut self) -> u64 {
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

/// MR0 (gf_mr0) results-pool selector: TopEf (textbook worst-key semantics,
/// DEFAULT since 2026-11-11, or YP_MR_TOPK=1) / MrPool flat variant
/// (YP_MR_POOL=1) / legacy MinHeap4 (YP_MR_TOPK=0, degenerate — explicit
/// opt-in + banner). Per-op match dispatch; the results pool is the cold
/// structure of the walk (admission ~18:1 vs pops), so the branch cost is
/// negligible next to the candidate pool.
/// MR3 (gf_mr3) adds the third variant ON THE TOP PATH: MrPool (YP_MR_POOL=1,
/// YP_MR_TOPK=1 — the pyglass-faithful flat sorted array, structure-equivalent
/// to TopEf by the streaming-top-k argument in its module note; OFF = TopEf).
enum ResPool {
    Heap(MinHeap4),
    Top(TopEf),
    Flat(MrPool),
}

impl ResPool {
    fn with_capacity(c: usize) -> Self {
        if mr_topk_on() {
            if mr_pool_on() {
                ResPool::Flat(MrPool::with_capacity(c))
            } else {
                ResPool::Top(TopEf::with_capacity(c))
            }
        } else {
            // 2026-11-11: legacy arm is explicit-only now (YP_MR_TOPK=0).
            static LEGACY_WARN: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !LEGACY_WARN.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("[mr0] WARNING: YP_MR_TOPK=0 selects the LEGACY MinHeap4 results pool — degenerate top-ef semantics under the block-eviction walk (recall collapse + pop explosion; cf. 2026-11-10 mrk0). Control/diagnostic arm only, never a timing arm.");
            }
            ResPool::Heap(MinHeap4::with_capacity(c))
        }
    }
    #[inline]
    fn len(&self) -> usize {
        match self {
            ResPool::Heap(h) => h.len(),
            ResPool::Top(t) => t.len(),
            ResPool::Flat(f) => f.len(),
        }
    }
    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            ResPool::Heap(h) => h.is_empty(),
            ResPool::Top(t) => t.is_empty(),
            ResPool::Flat(f) => f.is_empty(),
        }
    }
    /// MinHeap4 arm: BEST key (banked). TopEf arm: WORST key (textbook top-ef).
    /// MrPool arm: WORST key (last of the ascending array — the SAME value the
    /// TopEf root holds; the bit-identity duel vs the heap arm is the gate).
    /// This one-word meaning change is the entire semantic surgery: the
    /// terminal break, the res_ok/cand_ok admission predicates, and the P40
    /// band bound all read peek() textually unchanged.
    #[inline]
    fn peek(&self) -> Option<u64> {
        match self {
            ResPool::Heap(h) => h.peek(),
            ResPool::Top(t) => t.peek(),
            ResPool::Flat(f) => f.peek(),
        }
    }
    #[inline]
    fn push(&mut self, v: u64) {
        match self {
            ResPool::Heap(h) => h.push(v),
            ResPool::Top(t) => t.push(v),
            ResPool::Flat(f) => f.push(v),
        }
    }
    #[inline]
    fn pop(&mut self) -> u64 {
        match self {
            ResPool::Heap(h) => h.pop(),
            ResPool::Top(t) => t.pop(),
            ResPool::Flat(f) => f.pop(),
        }
    }
    /// GLASSFOOT X0 autopsy twin of MinHeap4::nth_best (autopsy builds only).
    /// Heap: n-th best via pop-ascending. Top: full ascending sort of the
    /// max-heap array (autopsy-only path; not in any timed gate).
    /// Flat: the live region IS sorted ascending — direct index (autopsy
    /// builds never arm MrPool; kept for a total match).
    #[cfg(feature = "autopsy")]
    fn nth_best(&self, n: usize) -> Option<f32> {
        match self {
            ResPool::Heap(h) => h.nth_best(n),
            ResPool::Top(t) => {
                let mut v = t.a.clone();
                v.sort_unstable();
                if v.len() >= n {
                    Some(unpack_key(v[n - 1]))
                } else {
                    None
                }
            }
            ResPool::Flat(f) => f.nth_best(n),
        }
    }
}

// RULING F SLICE 2 (2026-11-10, user ruling F-5): allocation-only reuse
// support. TWO new methods below; NO existing line of rabitq.rs modified.
// Each restores its type to the EXACT post-with_capacity(ef) state
// (council condition C2 — every cursor reset). MinHeap4: backing Vec len
// -> 0, capacity retained. ResPool: per-arm; the Flat(MrPool) arm resets
// size AND cur (the checked-prefix cursor — dead to the walk but MUST be
// zeroed) and leaves `data` untouched (live region is data[..size]; the
// beyond-size contents are dead by construction, and MrPool's
// with_capacity invariant keeps data.len() == cap at all times). No walk
// decision reads capacity or the dead region — heap trajectory is a pure
// function of pushed words + op sequence (council order-equivalence
// statement, Sheriff seat, F-3).
impl MinHeap4 {
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.a.clear();
    }
}

impl ResPool {
    /// Restore to the post-with_capacity(ef) state for reuse from the
    /// thread_local pool (C3: called unconditionally at checkout).
    pub(crate) fn clear(&mut self) {
        match self {
            ResPool::Heap(h) => h.clear(),
            ResPool::Top(t) => t.a.clear(),
            ResPool::Flat(m) => { m.size = 0; m.cur = 0; }
        }
    }
}

/// MR0 env gate: YP_MR_TOPK selects the results-pool semantics.
/// 2026-11-11 COUNCIL FIX (results-integrity seat P1): the default is FLIPPED
/// to textbook top-ef (TopEf). The legacy MinHeap4 arm is degenerate under
/// the current block-eviction walk (recall 0.0087 + 63.8M pops — the
/// 2026-11-10 mrk0 incident) and is now explicit-only: YP_MR_TOPK=0, with a
/// one-shot loud banner at selection. Champion configs set YP_MR_TOPK=1
/// explicitly and are bit-identical before/after this flip.
fn mr_topk_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("YP_MR_TOPK").map(|v| v != "0").unwrap_or(true))
}

// ---------------------------------------------------------------------------
// MATCH-RIVALS STAGE 3 (gf_mr3, 2026-10-23): small-width sorted RESULTS pool.
//
// STRUCTURE AFTER pyglass LinearPool (glass/neighbor.hpp, zilliztech/pyglass,
// MIT license) — studied at the invariant level, REIMPLEMENTED FRESH in this
// Rust codebase (no verbatim copy; attribution recorded here for the paper's
// NOTICE per the program's legal rule). The pyglass design: a FLAT ARRAY kept
// sorted ASCENDING, insert = binary search + memmove, full-pool reject tested
// against the LAST element (the worst) BEFORE the search, and a CHECKED flag
// in the TOP BIT of the stored id implementing the peek/advance pop (pop =
// read the front, mark it checked, advance the cursor over checked entries —
// popped entries stay in the array behind the cursor, glass's checked-bit
// role).
//
// ROLE in our walk: a drop-in STRUCTURE swap for the MR0 TopEf results pool
// (YP_MR_TOPK=1 path), gated by YP_MR_POOL=1 (default OFF = TopEf, the
// banked heap arm — bit-identical by construction; the anchor counters are
// the guard). Same contract (capacity = ef; peek = WORST key; the walk's
// textual push / lazy-evict / terminal-break / DRAIN code untouched).
//
// DRAIN-ORDER CONTRACT (load-bearing for answer bit-identity): the walk
// drains the results pool word-by-word at walk end and the consumer
// stable-sorts by the f32 key ONLY — equal f32 rank keys (frequent: the
// estimator's rank keys collide) keep their DRAIN relative order. TopEf is a
// max-heap, so its drain emits the packed words in STRICTLY DESCENDING
// order (a correct max-heap pops distinct words in decreasing total order,
// tie-history-free). MrPool therefore MUST drain worst-first too: pop()
// takes the LAST element (descending), NOT pyglass's front-advance. The
// pyglass peek/advance pattern IS implemented — as pop_front() — and is
// property-tested (checked-bit invariants); the RESULTS-pool role never
// pops mid-walk (the pool never exceeds cap == ef, so the textual eviction
// loops never fire), so pop_front is the structure-fidelity API, not the
// drain.
//
// WHY THE ANSWERS ARE BIT-IDENTICAL TO THE TopEf ARM (the load-bearing
// argument, verified again by the 1M-op differential property tests): the
// packed u64 total order (rank-key bits high, node id tiebreak low) is the
// same order both structures maximize. TopEf GROWS past ef inside a
// sweep block and lazily evicts the max at block end; MrPool evicts
// INCREMENTALLY (a full-pool insert shifts right and drops the old last
// element; an insert >= current worst is rejected outright). Both maintain
// the streaming-top-k invariant — after EVERY push prefix the pool holds
// EXACTLY the min(pushes, ef) smallest words of the prefix — so the live
// multiset, the worst key (peek), and the length agree at every point the
// default-build walk reads them (pop-start terminal break / P40 bound /
// block-start worst0 freeze / scalar-path per-edge worst). The checked-bit
// cursor only moves during the end-of-walk drain (ascending, order-free
// consumer — search() re-sorts), never mid-walk.
//
// DEVIATIONS from pyglass LinearPool, both documented:
//  (1) The REJECT test compares the full packed word (key AND id tiebreak),
//      not the bare distance — our incumbent structures all order by the
//      packed-u64 total order, so structure-equivalence demands the packed
//      comparison (ties on key with different ids are ordered, not rejected
//      ambiguously).
//  (2) CHECKED BIT vs CURSOR: pyglass stores ids as int with the top bit as
//      the checked flag — reproduced here FAITHFULLY per the Stage-3 spec
//      (Neighbor { id: i32, key: u32 }, top bit of id = checked). The node
//      space must fit 31 bits (asserted; sift-scale n = 1M « 2^31).
//  (3) Under feature=autopsy the gate is FORCED OFF (loud note): the autopsy
//      eviction-word consumers (res_dec per evicted word) expect textual
//      eviction pops, which the self-evicting insert does not produce.
//      Autopsy traces therefore always run the TopEf/MinHeap4 structures.
// ---------------------------------------------------------------------------

/// The pyglass-faithful element: node id (top bit = checked flag) + rank-key
/// bits. Ascending (key, id & MASK) order == the walk's packed-u64 order.
#[derive(Clone, Copy)]
struct MrNbr {
    id: i32,  // top bit = checked flag (pyglass set_checked); node < 2^31
    key: u32, // rq_sort_key(rank) bits (high half of the packed word)
}

const MR_CHECKED: i32 = 1 << 31;
const MR_ID_MASK: i32 = 0x7fff_ffff;

#[inline(always)]
fn mr_pack(n: MrNbr) -> u64 {
    (n.key as u64) << 32 | (n.id as u32 & MR_ID_MASK as u32) as u64
}

struct MrPool {
    /// Fixed-capacity sorted array; data[..size] logically live, ascending.
    /// data[..cur] is the checked (drained) prefix — still ascending, dead
    /// to the walk (glass's checked-bit + cursor; inserts never land there
    /// mid-walk because the walk never pops the results pool mid-walk).
    data: Vec<MrNbr>,
    size: usize,
    cur: usize,
    cap: usize,
}

impl MrPool {
    fn with_capacity(c: usize) -> Self {
        MrPool { data: vec![MrNbr { id: 0, key: 0 }; c], size: 0, cur: 0, cap: c }
    }
    /// LIVE entry count (checked prefix excluded) — == TopEf's a.len() at
    /// every walk boundary (cur stays 0 until the drain).
    #[inline]
    fn len(&self) -> usize {
        self.size - self.cur
    }
    #[inline]
    fn is_empty(&self) -> bool {
        self.cur >= self.size
    }
    /// The WORST (largest) packed word of the live set = the LAST element of
    /// the ascending array — O(1), no sift (the heap arm pays a root read
    /// too, but the flat pool's worst is additionally the eviction target).
    #[inline]
    fn peek(&self) -> Option<u64> {
        if self.size > self.cur { Some(mr_pack(self.data[self.size - 1])) } else { None }
    }
    /// pyglass LinearPool::insert — full-pool reject BEFORE the search, then
    /// bsearch + memmove over the LIVE region only (the checked prefix is
    /// dead; a global search would be unsorted-input garbage — the R1
    /// smoke-gate lesson). At capacity the shift-right overwrite drops the
    /// old WORST; the pool never exceeds `cap` (== ef) — the walk's textual
    /// `while len > ef` eviction loops therefore never fire on this arm
    /// (they stay, bit-identical no-ops).
    fn push(&mut self, v: u64) {
        let n = MrNbr { id: (v as u32) as i32, key: (v >> 32) as u32 };
        debug_assert!(n.id & MR_CHECKED == 0, "gf_mr3: node id must fit 31 bits (checked-bit role)");
        // The capacity bound applies to the LIVE set (size - cur), not the
        // physical array: cursor-dead slots behind `cur` are reusable.
        if self.size - self.cur == self.cap {
            // Live-full reject against the WORST (last) BEFORE the search —
            // the incoming word cannot belong to the top-ef set. (live-full
            // implies the physical array is full too: size == cap, cur == 0.)
            if v >= mr_pack(self.data[self.size - 1]) {
                return;
            }
            // Genuinely full: shift-right overwrite drops the old WORST (the
            // incremental eviction — the textual lazy-evict loops in the walk
            // stay bit-identical no-ops on this arm).
            debug_assert!(self.cur == 0, "live-full implies cur == 0 (size <= cap)");
            let pos = self.data[..self.size].partition_point(|&x| mr_pack(x) <= v);
            self.data.copy_within(pos..self.size - 1, pos + 1);
            self.data[pos] = n;
            return;
        }
        if self.size == self.cap {
            // Physical buffer full but the live set is not: compact the live
            // region over the cursor-dead prefix (drains never happen mid-
            // walk — `cur` stays 0 throughout the walk phase — so this is the
            // defensive-reuse path; pyglass instead reserves capacity+1 slots,
            // the same accounting by another layout).
            self.data.copy_within(self.cur..self.size, 0);
            self.size -= self.cur;
            self.cur = 0;
        }
        // Grow-insert, bsearch + memmove over the LIVE region only (the
        // checked prefix is dead; a global search would be unsorted-input
        // garbage — the R1 smoke-gate lesson).
        let live = &self.data[self.cur..self.size];
        let pos = live.partition_point(|&x| mr_pack(x) <= v);
        let at = self.cur + pos;
        self.data.copy_within(at..self.size, at + 1);
        self.data[at] = n;
        self.size += 1;
    }
    /// Peek the FRONT (best), mark it CHECKED (top id bit), and jump the
    /// cursor to the first unchecked slot. Popped entries stay in the array
    /// (no removal, no sift). NOT the walk's drain op — see the module's
    /// DRAIN-ORDER CONTRACT (the results role drains worst-first to mirror
    /// the TopEf max-heap's descending pop sequence bit-for-bit; the consumer
    /// stable-sorts by f32 key only, so equal-key order is drain-relative).
    /// Rewritten 2026-12-24 (legal hardening): the prior cursor-advance loop
    /// structurally tracked pyglass LinearPool::pop; this version expresses
    /// the same contract as a slice search over the remaining region. The
    /// "structure-after pyglass LinearPool" attribution for the MrPool DESIGN
    /// remains at the struct definition above.
    #[allow(dead_code)] // results-role drain uses pop() (descending) — see module doc
    fn pop_front(&mut self) -> u64 {
        let w = mr_pack(self.data[self.cur]);
        self.data[self.cur].id |= MR_CHECKED;
        // First unchecked slot strictly after the cursor, as a slice search
        // (not a stepwise skip): advance = distance from the marked slot to
        // that slot, or to the end of the live region when none is unchecked.
        let rest = &self.data[self.cur + 1..self.size];
        let advance = 1 + rest
            .iter()
            .position(|n| (n.id & MR_CHECKED) == 0)
            .unwrap_or(rest.len());
        self.cur += advance;
        if self.cur == self.size {
            // Fully drained: every slot is dead behind the cursor — reset to
            // the empty pool (no compacting needed; the walk allocates a
            // fresh pool per query, so this is a defensive-reuse path).
            self.cur = 0;
            self.size = 0;
        }
        w
    }
    /// The DRAIN op (the walk's `results.pop()` at walk end): take the LAST
    /// element — the WORST — yielding the packed words in STRICTLY DESCENDING
    /// order, exactly the sequence the TopEf max-heap drain emits for the
    /// same multiset (max-heap pops are total-order regardless of internal
    /// tie history). This is what makes the downstream stable-sort
    /// (f32-key-only) land on bit-identical band tie order — verified by the
    /// gate's per-query RESDUMP FNV duel. Mid-walk pops never occur on this
    /// arm (the pool never exceeds cap, so the textual eviction loops are
    /// no-ops), hence no cursor involvement here.
    fn pop(&mut self) -> u64 {
        debug_assert!(self.cur == 0, "results-role drain: cursor must be 0 (no mid-walk pops)");
        debug_assert!(self.size > self.cur, "pop on an empty pool");
        let w = mr_pack(self.data[self.size - 1]);
        self.size -= 1;
        w
    }
    /// GLASSFOOT X0 autopsy twin (autopsy builds never arm MrPool — see the
    /// module note — implemented only to keep the ResPool match total).
    #[cfg(feature = "autopsy")]
    fn nth_best(&self, n: usize) -> Option<f32> {
        if self.len() >= n {
            Some(rq_unsort_key(self.data[self.cur + n - 1].key))
        } else {
            None
        }
    }
}

/// MR3 (gf_mr3) env gate: YP_MR_POOL=1 selects the flat sorted results pool
/// (MrPool) ON THE MR0 TOP-EF PATH (YP_MR_TOPK=1). Default OFF = TopEf, the
/// banked heap arm. Under feature=autopsy the gate is forced OFF (loud note).
fn mr_pool_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("YP_MR_POOL").map(|v| v == "1").unwrap_or(false));
    #[cfg(feature = "autopsy")]
    {
        if on {
            static NOTED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !NOTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("[gf_mr3] YP_MR_POOL ignored: feature=autopsy forces the heap results pool (eviction-word consumers)");
            }
        }
        false
    }
    #[cfg(not(feature = "autopsy"))]
    {
        on
    }
}

/// LEADERS-REPLICA R1 (M2): glass-style FLAT SORTED POOL (glass neighbor.hpp
/// LinearPool :320-433), a bit-identical drop-in for MinHeap4 in the
/// candidates-queue role. Same packed-u64 order (rank key asc, node-id
/// tiebreak — u64 total order, so the pop SEQUENCE is identical to the heap's
/// for every push/pop interleaving; the bit-identity FNV guard is the
/// arbiter). Structure per glass: ascending sorted array, binary-search
/// insert + memmove, pop = ADVANCE CURSOR (no removal, no sift), popped
/// entries kept behind the cursor (glass's checked-flag role — our cursor
/// makes it a range, so no sign-bit mask is needed; net behavior identical).
///
/// DEVIATIONS from glass LinearPool, both documented:
///  (1) CAPACITY: glass rejects inserts at capacity (their ef IS the pop
///      budget, has_next = cur < ef). Our ef is the RESULTS-BAND size, not
///      the pop budget — the walk terminates on the distance-based break /
///      queue starvation (kept EXACTLY as before; positional ef stop NOT
///      adopted, per the registry's "keep ours if semantics differ" clause).
///      The queue can exceed ef+64 under tau exploration, so the pool GROWS
///      (Vec) instead of rejecting. ef+64 is the initial reservation only.
///  (2) RESULTS POOL stays MinHeap4: it never iterates the queue structure
///      (peek-min + rare front removal), and a flat pool would pay an O(n)
///      memmove per admission near the frozen ef band for zero structural
///      benefit. The glass "queue" maps to our CANDIDATES heap only.
struct FlatPool {
    /// ascending packed words; data[..cur] logically popped (glass checked)
    data: Vec<u64>,
    cur: usize,
    /// M1 admission-prefetch state (inert when po == 0 / no YPT3)
    pf: CandPf,
}

/// R1 M1: admission-triggered prefetch context (glass graph_searcher.hpp:189-
/// 191 — prefetch the admitted candidate's record, long lead = the
/// admission->pop dwell). SAME-THREAD issue, one row per admission — NOT the
/// CLASS burner threads (9 graves: that class is closed; this is the last
/// untested same-thread cell). Raw pointers: valid for the engine lifetime,
/// only dereferenced-as-prefetch (no reads of the pointee) inside the walk.
struct PfCtx {
    map: *const u8,
    off: *const u64,
    po: usize,
    pl: usize,
}

struct CandPf {
    ctx: Option<PfCtx>,
    /// admission FIFO: pending prefetch targets, po deep (glass po = how many
    /// admissions ahead of demand the prefetch stays). Inline ring via shift;
    /// depth <= 60 (po clamp) so [u32; 64] can never overflow.
    fifo: [u32; 64],
    n: usize,
}

impl CandPf {
    fn arm(y3: Option<&RqYpt3>) -> Self {
        let ctx = if replica_on() && pf_po() > 0 {
            match y3 {
                Some(y) => {
                    static BANNER: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !BANNER.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        eprintln!("[yp-replica] R1 M1 ARMED: admission-triggered v2-record \
                            prefetch po={} pl={} (same-thread; M4 deviation: off[] indirection)",
                            pf_po(), pf_pl());
                    }
                    Some(PfCtx { map: y.map.as_ptr(), off: y.off.as_ptr(),
                        po: pf_po(), pl: pf_pl() })
                }
                None => {
                    static WARN: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !WARN.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        eprintln!("[yp-replica] YP_PF_PO>0 but no YPT3 records attached — \
                            prefetch INERT (pool swap still active)");
                    }
                    None
                }
            }
        } else {
            None
        };
        CandPf { ctx, fifo: [0; 64], n: 0 }
    }

    #[inline(always)]
    fn on_admit(&mut self, node: u32) {
        let Some(ctx) = self.ctx.as_ref() else { return };
        self.fifo[self.n] = node;
        self.n += 1;
        if self.n > ctx.po {
            let h = self.fifo[0];
            self.fifo.copy_within(1..self.n, 0);
            self.n -= 1;
            // SAFETY: map/off outlive the walk; off[node] is the v2 record
            // base the pop itself will demand-read; prefetch only.
            unsafe {
                let base = ctx.map.add(*ctx.off.add(h as usize) as usize);
                for l in 0..ctx.pl {
                    prefetch(base.add(l * 64) as *const u8);
                }
            }
            PF_RECORDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            PF_LINES.fetch_add(ctx.pl as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Common queue contract for the walk's candidates pool (MinHeap4 = R1 OFF,
/// FlatPool = R1 ON). Monomorphized at the two call sites in search_layer —
/// zero per-op dispatch cost.
trait CandPool {
    fn with_capacity(c: usize, y3: Option<&RqYpt3>) -> Self;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool;
    fn peek(&self) -> Option<u64>;
    fn push(&mut self, v: u64);
    fn pop(&mut self) -> u64;
    /// live entries (heap array order for MinHeap4, sorted tail for FlatPool).
    /// Consumed only by the MX1b frontier scan (a set-min — order-free) and
    /// its is_empty check.
    fn live(&self) -> &[u64];
}

impl CandPool for MinHeap4 {
    #[inline]
    fn with_capacity(c: usize, _y3: Option<&RqYpt3>) -> Self {
        MinHeap4::with_capacity(c)
    }
    #[inline] fn len(&self) -> usize { self.a.len() }
    #[inline] fn is_empty(&self) -> bool { self.a.is_empty() }
    #[inline] fn peek(&self) -> Option<u64> { self.peek() }
    #[inline] fn push(&mut self, v: u64) { self.push(v) }
    #[inline] fn pop(&mut self) -> u64 { self.pop() }
    #[inline] fn live(&self) -> &[u64] { &self.a }
}

impl CandPool for FlatPool {
    #[inline]
    fn with_capacity(c: usize, y3: Option<&RqYpt3>) -> Self {
        FlatPool { data: Vec::with_capacity(c + 64), cur: 0, pf: CandPf::arm(y3) }
    }
    /// live count == MinHeap4's a.len() (popped entries are dead to the walk)
    #[inline] fn len(&self) -> usize { self.data.len() - self.cur }
    #[inline] fn is_empty(&self) -> bool { self.cur >= self.data.len() }
    #[inline] fn peek(&self) -> Option<u64> { self.data.get(self.cur).copied() }
    fn push(&mut self, v: u64) {
        // glass find_bsearch + memmove over the LIVE region ONLY: data[..cur]
        // (popped) is ascending and data[cur..] is ascending, but the WHOLE
        // array is NOT (a late push may be smaller than popped entries), so a
        // global partition_point would be unsorted-input garbage (smoke-gate
        // caught exactly this: walk divergence, 2026-10-20). The live region
        // is always sorted — search it, then offset by cur.
        let pos = self.data[self.cur..].partition_point(|&x| x <= v);
        self.data.insert(self.cur + pos, v);
        self.pf.on_admit(unpack_node(v));
    }
    #[inline]
    fn pop(&mut self) -> u64 {
        // glass LinearPool::pop — advance the cursor, no removal, no sift
        let w = self.data[self.cur];
        self.cur += 1;
        w
    }
    #[inline] fn live(&self) -> &[u64] { &self.data[self.cur..] }
}

struct LayerCsr {
    edges: Vec<u32>,
    off: Vec<u32>,
}

pub struct RqNode {
    pub id: u64,
}

/// Per-query precomputed constants (the "query prep" the gate times inside
/// the loop, council item: O(D^2) P matvec must be INSIDE the measurement).
/// Multi-P (SymphonyQG mechanism, council build list v2 §6): one rotated query
/// per independent rotation; the key averages est_cos over m rotations (noise /sqrt(m)).
pub struct RqQuery {
    /// rotated unit queries, rotation-major: q'[j*384..(j+1)*384] = P_j @ q_unit
    pub qp: Vec<f32>,
    /// ||q_raw||
    pub nr_q: f32,
    /// per-rotation sum_j q'_j (for the (2b-1) expansion). Pub since D2
    /// (rq1_fidelity bin consumes it; same exposure class as qp/nr_q).
    pub sum_qp: Vec<f32>,
    /// raw query copy (exact-f32 debug walk mode only)
    q_raw: Vec<f32>,
    /// Layer-1 YPT2 batch-kernel prep (spec §1.5): pair-sum u8 tables + per-
    /// group scales + sum_mn. Built only in 2-bit mode (levels len 4).
    prep2: Option<RqPrep>,
    /// CODEC DUEL 1.5b: PQ per-query ADC LUT (96*16 f32). Some only in PQ
    /// mode (built by prep from the rotated unit query or the raw query per
    /// RqPq.raw — see RqPq::build_lut).
    pq_lut: Option<Vec<f32>>,
}

impl RqQuery {
    /// LIGHTFOOT accessor: the 2-bit batch/gather prep (None outside 2-bit
    /// mode). Same exposure class as qp/nr_q (the fidelity gate consumes it).
    #[inline(always)]
    pub fn prep2(&self) -> Option<&RqPrep> {
        self.prep2.as_ref()
    }

    /// CODEC DUEL 1.5b: the PQ ADC LUT (None outside PQ mode). Same exposure
    /// class as prep2 (the fidelity gate consumes it).
    #[inline(always)]
    pub fn pq_lut(&self) -> Option<&[f32]> {
        self.pq_lut.as_deref()
    }
}

/// Layer-1 YPT2 per-query prep (pair-sum vqtbl kernel, spec §1.5).
/// tables: 96 groups x 64B — per group 4 x 16B: [g*64..+16] = hi01 (dims01
/// pair-sum >> 4), [+16..+32] = lo01 (& 15), [+32..+48] = hi23, [+48..+64] =
/// lo23. Pair sums quantized to 12 bits with s_g = (PSmax-PSmin)/4095 over
/// each table's own 16 values (u8 pair tables alone cost recall 0.935->0.82 —
/// the walk amplifies estimator noise over ~7k evals; 12-bit restores it).
pub struct RqPrep {
    pub tables: [u8; 96 * 64],
    pub scales: [f32; 96],
    pub sum_mn: f32,
    /// per-group table minimum (the offset folded into sum_mn as 2*mn per
    /// group). Retained so partial-prefix dots over the first G groups are
    /// recoverable (block-15 YPT4 screen probe; zero kernel cost).
    pub mn: [f32; 96],
    /// SIZE-DIAL: active group count = code row bytes (96 classic, 64 dial).
    /// Arrays stay max-sized; only the first `groups` entries are meaningful.
    pub groups: usize,
}

pub fn build_rq_prep(qp: &[f32], levels: &[f32], groups: usize) -> RqPrep {
    let mut p = RqPrep { tables: [0u8; 96 * 64], scales: [0f32; 96], sum_mn: 0.0,
        mn: [0f32; 96], groups };
    let mut sum_mn = 0f32;
    for g in 0..groups {
        let mut ml = [[0f32; 4]; 4]; // [j][c]
        let mut ps01 = [0f32; 16];
        let mut ps23 = [0f32; 16];
        for j in 0..4 {
            for c in 0..4 {
                ml[j][c] = levels[c] * qp[g * 4 + j];
            }
        }
        for ci in 0..4 {
            for cj in 0..4 {
                ps01[(ci << 2) + cj] = ml[0][ci] + ml[1][cj];
                ps23[(ci << 2) + cj] = ml[2][ci] + ml[3][cj];
            }
        }
        // common per-group 12-bit scale spanning BOTH pair tables (the kernel
        // applies one FMA scale per group); offsets folded into sum_mn.
        let mut mn = f32::MAX;
        let mut mx = f32::MIN;
        for &v in ps01.iter().chain(ps23.iter()) {
            mn = mn.min(v);
            mx = mx.max(v);
        }
        let s = if mx > mn { (mx - mn) / 4095.0 } else { 1.0 };
        p.scales[g] = s;
        p.mn[g] = mn;
        sum_mn += 2.0 * mn; // one mn offset per pair table, two tables per group
        for k in 0..16 {
            let u01 = ((ps01[k] - mn) / s).round().clamp(0.0, 4095.0) as u16;
            let u23 = ((ps23[k] - mn) / s).round().clamp(0.0, 4095.0) as u16;
            p.tables[g * 64 + k] = (u01 >> 4) as u8;
            p.tables[g * 64 + 16 + k] = (u01 & 15) as u8;
            p.tables[g * 64 + 32 + k] = (u23 >> 4) as u8;
            p.tables[g * 64 + 48 + k] = (u23 & 15) as u8;
        }
    }
    p.sum_mn = sum_mn;
    p
}

/// CODEC DUEL 1.5b (b27, 2026-10-20): PQ4-ADC engine state
/// (REGISTRY_CODEC_20261020). 96 subquantizers x 4 dims x 4 bits = 48B/row,
/// trained by bin b27_codec_pq_train.rs on the yahoo payload. `cb` is the
/// codebook, 96*16*4 f32, row-major [subq][centroid][dim]. `raw` selects the
/// TRAINING SPACE (pre-registered both-trained gate, flat-QA pearson decides):
///   * raw=false (rotated, the RaBitQ basis): codes quantize o = P @ (x/|x|);
///     dot = est_cos, rank = nr2 - 2*nr*nr_q*dot  (sv := 1)
///   * raw=true (Entry 790's raw-SIFT precedent): codes quantize raw x;
///     dot = est_(x·q), rank = nr2 - 2*dot        (sv := 1, k_inv := 2)
/// Either way the walk admit formula `nr2[t] - k_inv[t]*nr_q*dots[lane]` is
/// UNCHANGED from the 1-bit/2-bit arms — only k_inv and the LUT differ.
/// NO eps CERTIFICATE exists for PQ (the registry's band protocol: fixed
/// uncertified band_m sweep {0.22, 0.30} + band-off row; the gate synthesizes
/// it by sv := rv := 1, i.e. the band's rv/sv factor is pinned to 1.0).
pub struct RqPq {
    pub cb: Vec<f32>,
    pub raw: bool,
}

impl RqPq {
    /// Per-query ADC LUT: lut[s*16+c] = <q_sub(s), cb[s,c]> over the 4 dims
    /// of subquantizer s. ROTATED space: q comes from the rotated unit query
    /// qp (P @ q_hat — the same vector the 1-bit estimator dots against);
    /// RAW space: q comes from q_raw. Built inside prep() (timed, same class
    /// as the P matvec it rides with).
    /// `scale` pre-normalizes the query side: rotated space passes 1.0 (qp is
    /// already the rotated UNIT query); raw space passes 1/nr_q so that
    /// dot = est_(x·q)/nr_q and the admit formula `k_inv*nr_q*dot` with
    /// k_inv = 2.0 reproduces rank = nr2 - 2*est_dot EXACTLY.
    fn build_lut(&self, q_src: &[f32], scale: f32) -> Vec<f32> {
        let mut lut = vec![0f32; 96 * 16];
        for s in 0..96usize {
            let qb = &q_src[s * 4..s * 4 + 4];
            let cbs = &self.cb[s * 64..s * 64 + 64];
            for c in 0..16usize {
                lut[s * 16 + c] = scale
                    * (qb[0] * cbs[c * 4] + qb[1] * cbs[c * 4 + 1]
                     + qb[2] * cbs[c * 4 + 2] + qb[3] * cbs[c * 4 + 3]);
            }
        }
        lut
    }
}

/// NEON batch-32 on one YPT2 3072B block (group-major, 32 lanes/group).
/// Layer-1 kernel (spec §1.2-1.4). aarch64 implementation; the x86_64 AVX2
/// port is rq2_batch32_avx2 below (cross-arch law: both compiled AND run on
/// their target archs). Call sites go through the rq2_batch32 dispatcher.
/// SIZE-DIAL (b27, 2026-10-20): const-generic group count — G = code row
/// bytes = 96 (2-bit x 384 dims) or 64 (2-bit x 256 dims, the 64B dial row).
/// Slice params (len asserts at entry); the fixed-array 96B signatures below
/// are thin compat wrappers. The float op sequence is IDENTICAL for any G,
/// so G=96 output is bit-identical to the pre-dial fixed-96 kernel (the 96B
/// v2-vs-v3 paired gate is the enforcement).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn rq2_batch32_neon_g<const G: usize>(
    tables: &[u8],
    scales: &[f32],
    sum_mn: f32,
    block: &[u8],
    out: &mut [f32; 32],
) {
    assert_eq!(tables.len(), G * 64);
    assert_eq!(scales.len(), G);
    assert_eq!(block.len(), G * 32);
    use std::arch::aarch64::*;
    let mut acc = [vdupq_n_f32(0.0); 8]; // 8 x f32x4 = 32 lanes
    for g in 0..G {
        let thi01 = vld1q_u8(tables.as_ptr().add(g * 64)); // dims01 pair bits [11:4]
        let tlo01 = vld1q_u8(tables.as_ptr().add(g * 64 + 16)); // bits [3:0]
        let thi23 = vld1q_u8(tables.as_ptr().add(g * 64 + 32));
        let tlo23 = vld1q_u8(tables.as_ptr().add(g * 64 + 48));
        let c0 = vld1q_u8(block.as_ptr().add(g * 32));
        let c1 = vld1q_u8(block.as_ptr().add(g * 32 + 16));
        let hi0 = vshrq_n_u8(c0, 4); // dims01 index, lanes 0-15
        let hi1 = vshrq_n_u8(c1, 4); // dims01 index, lanes 16-31
        let msk = vdupq_n_u8(0x0f);
        let lo0 = vandq_u8(c0, msk); // dims23 index (TBL1Q does NOT mask —
        let lo1 = vandq_u8(c1, msk); // an out-of-range index yields 0)
        let scale = vdupq_n_f32(*scales.get_unchecked(g));
        // 12-bit pair value per table: (vqtbl(thi) << 4) | vqtbl(tlo), recombined
        // in u16; the two tables sum in u16 (<= 8190) then widen + FMA.
        // macro: one 8-lane u16x8 of (table01 + table23) pair sums for one half.
        macro_rules! pairsum_u16x8 {
            ($idx01:expr, $idx23:expr, $get:ident) => {{
                let a01 = vqtbl1q_u8(thi01, $idx01);
                let b01 = vqtbl1q_u8(tlo01, $idx01);
                let u01 = vaddw_u8(vshlq_n_u16::<4>(vmovl_u8($get(a01))), $get(b01));
                let a23 = vqtbl1q_u8(thi23, $idx23);
                let b23 = vqtbl1q_u8(tlo23, $idx23);
                let u23 = vaddw_u8(vshlq_n_u16::<4>(vmovl_u8($get(a23))), $get(b23));
                vaddq_u16(u01, u23)
            }};
        }
        // 4 x u16x8 = 32 lanes
        let s0 = pairsum_u16x8!(hi0, lo0, vget_low_u8);
        let s1 = pairsum_u16x8!(hi0, lo0, vget_high_u8);
        let s2 = pairsum_u16x8!(hi1, lo1, vget_low_u8);
        let s3 = pairsum_u16x8!(hi1, lo1, vget_high_u8);
        let ss = [s0, s1, s2, s3];
        for i in 0..4 {
            let lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(ss[i])));
            let hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(ss[i])));
            acc[i * 2] = vfmaq_f32(acc[i * 2], lo, scale);
            acc[i * 2 + 1] = vfmaq_f32(acc[i * 2 + 1], hi, scale);
        }
    }
    let off = vdupq_n_f32(sum_mn);
    for i in 0..8 {
        vst1q_f32(out.as_mut_ptr().add(i * 4), vaddq_f32(acc[i], off));
    }
}

/// Scalar reference for the YPT2 batch-32 kernel — bit-exact mirror of the
/// NEON math (same tables/scales/sum_mn, same u16 pair sums). Used as the
/// runtime fallback on any arch without the vector kernel, and as the
/// fidelity ground truth in rq2_x86_check / rq2_micro.
/// Scalar reference — const-generic twin of the NEON kernel (same tables/
/// scales/sum_mn, same u16 pair sums, any group count G).
pub fn rq2_batch32_scalar_g<const G: usize>(
    tables: &[u8],
    scales: &[f32],
    sum_mn: f32,
    block: &[u8],
    out: &mut [f32; 32],
) {
    assert_eq!(tables.len(), G * 64);
    assert_eq!(scales.len(), G);
    assert_eq!(block.len(), G * 32);
    for lane in 0..32 {
        let mut dot = 0f32;
        for g in 0..G {
            let c = block[g * 32 + lane];
            let i01 = (c >> 4) as usize; // dims01 index
            let i23 = (c & 15) as usize; // dims23 index
            let tb = &tables[g * 64..g * 64 + 64];
            let u01 = ((tb[i01] as u16) << 4) | tb[16 + i01] as u16;
            let u23 = ((tb[32 + i23] as u16) << 4) | tb[48 + i23] as u16;
            dot += scales[g] * (u01 + u23) as f32;
        }
        out[lane] = dot + sum_mn;
    }
}

/// Fixed-96B compat wrappers (pre-dial signatures; rq2_micro/rq2_x86_check and
/// the 96B tcoloc walk arm call these).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn rq2_batch32_neon(
    tables: &[u8; 96 * 64],
    scales: &[f32; 96],
    sum_mn: f32,
    block: &[u8; 96 * 32],
    out: &mut [f32; 32],
) {
    rq2_batch32_neon_g::<96>(tables, scales, sum_mn, block, out)
}

pub fn rq2_batch32_scalar(
    tables: &[u8; 96 * 64],
    scales: &[f32; 96],
    sum_mn: f32,
    block: &[u8; 96 * 32],
    out: &mut [f32; 32],
) {
    rq2_batch32_scalar_g::<96>(tables, scales, sum_mn, block, out)
}

/// SIZE-DIAL width dispatcher: routes a batch-32 dot over `groups`-byte code
/// rows (64 = the 64B dial row, 96 = classic) to the right kernel. aarch64:
/// const-generic NEON for both widths. x86_64: 96 keeps the banked AVX-512BW/
/// AVX2 arms; 64 falls back to the scalar reference — COMPILES on x86_64 but
/// RUNS-UNTESTED there (cross-arch law label; M3 gates use NEON, x86 64B
/// silicon run is a phase-2 item).
pub unsafe fn rq2_batch32_disp(
    groups: usize,
    tables: &[u8],
    scales: &[f32],
    sum_mn: f32,
    block: &[u8],
    out: &mut [f32; 32],
) {
    match groups {
        96 => {
            #[cfg(target_arch = "aarch64")]
            unsafe { rq2_batch32_neon_g::<96>(tables, scales, sum_mn, block, out) }
            #[cfg(target_arch = "x86_64")]
            unsafe {
                let t: &[u8; 96 * 64] = tables.try_into().expect("disp tables 96");
                let s: &[f32; 96] = scales.try_into().expect("disp scales 96");
                let b: &[u8; 96 * 32] = block.try_into().expect("disp block 96");
                if std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512f") {
                    rq2_batch32_avx512(t, s, sum_mn, b, out)
                } else if std::arch::is_x86_feature_detected!("avx2") {
                    rq2_batch32_avx2(t, s, sum_mn, b, out)
                } else {
                    rq2_batch32_scalar_g::<96>(t, s, sum_mn, b, out)
                }
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            rq2_batch32_scalar_g::<96>(tables, scales, sum_mn, block, out)
        }
        64 => {
            #[cfg(target_arch = "aarch64")]
            unsafe { rq2_batch32_neon_g::<64>(tables, scales, sum_mn, block, out) }
            #[cfg(not(target_arch = "aarch64"))]
            {
                static WARNED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    eprintln!("[rq2-dial] x86 64B arm: scalar reference (RUNS-UNTESTED on x86 silicon)");
                }
                rq2_batch32_scalar_g::<64>(tables, scales, sum_mn, block, out)
            }
        }
        g => panic!("rq2_batch32_disp: unsupported group count {g} (want 64 or 96)"),
    }
}

/// LIGHTFOOT (b27, 2026-10-20): the two-gather ADC pattern of crown.rs's
/// adc8_neon / adc8_avx2_packed4 deployed on the rq2 pair-sum estimator for
/// the FIRST time — per-candidate code GATHER instead of the batch kernels'
/// per-node transposed blocks. 8 docs per call; each doc's 96B code row is
/// read from the flat [N,96] `codes` array at codes[doc*96..].
///
/// ESTIMATOR CONTRACT: the per-lane math is the rq2_batch32 pair-sum
/// estimator — per group g, u16 pair sums from the 12-bit tables, one FMA
/// against scales[g], sum_mn epilogue — in the SAME op order as
/// rq2_batch32_neon_g::<96>, so on aarch64 the outputs are BIT-IDENTICAL to
/// the batch kernel's lanes (fidelity-gate enforced, pearson >= 0.9999 on
/// >=10k lanes before any timing). The batch kernel's pad-lane dots are
/// discarded by the walk, so scoring live lanes only is unobservable.
///
/// SAFETY: `codes` must hold >= (max(docs)+1)*96 bytes; `tables` >= 96*64,
/// `scales` >= 96. Docs may repeat (chunk padding duplicates a live lane;
/// the duplicate's dot is discarded, exactly the batch kernel's pad class).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn rq2_gather8_neon(
    tables: &[u8],
    scales: &[f32],
    sum_mn: f32,
    codes: &[u8],
    docs: &[u32; 8],
    out: &mut [f32; 8],
    g: usize,
) {
    use std::arch::aarch64::*;
    assert!(tables.len() >= g * 64 && scales.len() >= g && g > 0);
    let row = g; // code row stride in bytes = group count (2-bit: 4 dims/byte)
    let mut acc0 = vdupq_n_f32(0.0); // docs 0..3
    let mut acc1 = vdupq_n_f32(0.0); // docs 4..7
    for g in 0..row {
        let tb = tables.as_ptr().add(g * 64);
        let s = vdupq_n_f32(*scales.get_unchecked(g));
        // NEON has no byte gather (same trade adc8_neon documents for the
        // crown pack): 8 scalar code-byte loads + 8x2 scalar table lookups
        // per group, vectorized only in the FMA accumulate. The table
        // lookups are L1-resident (64B per group, streamed sequentially).
        let mut u_lo = [0f32; 4];
        let mut u_hi = [0f32; 4];
        for (j, uj) in u_lo.iter_mut().chain(u_hi.iter_mut()).enumerate() {
            let base = *docs.get_unchecked(j) as usize * row + g;
            let c = *codes.get_unchecked(base);
            let i01 = (c >> 4) as usize;
            let i23 = (c & 15) as usize;
            let u01 = ((*tb.add(i01) as u16) << 4) | *tb.add(16 + i01) as u16;
            let u23 = ((*tb.add(32 + i23) as u16) << 4) | *tb.add(48 + i23) as u16;
            *uj = (u01 + u23) as f32;
        }
        acc0 = vfmaq_f32(acc0, vld1q_f32(u_lo.as_ptr()), s);
        acc1 = vfmaq_f32(acc1, vld1q_f32(u_hi.as_ptr()), s);
    }
    let off = vdupq_n_f32(sum_mn);
    vst1q_f32(out.as_mut_ptr(), vaddq_f32(acc0, off));
    vst1q_f32(out.as_mut_ptr().add(4), vaddq_f32(acc1, off));
}

/// LIGHTFOOT scalar reference — the rq2_gather8 fallback on any arch without
/// the vector kernel (same class as rq2_batch32_scalar_g). NOTE: mul+add
/// rounding, NOT the NEON kernel's FMA — last-bit deltas vs the batch kernel
/// are possible (the fidelity gate's pearson bar absorbs them; the aarch64
/// walk always takes the bit-identical NEON arm).
pub fn rq2_gather8_scalar(
    tables: &[u8],
    scales: &[f32],
    sum_mn: f32,
    codes: &[u8],
    docs: &[u32; 8],
    out: &mut [f32; 8],
    g: usize,
) {
    assert!(tables.len() >= g * 64 && scales.len() >= g && g > 0);
    for j in 0..8 {
        let base = docs[j] as usize * g;
        let mut dot = 0f32;
        for g in 0..g {
            let c = codes[base + g];
            let tb = &tables[g * 64..g * 64 + 64];
            let i01 = (c >> 4) as usize;
            let i23 = (c & 15) as usize;
            let u01 = ((tb[i01] as u16) << 4) | tb[16 + i01] as u16;
            let u23 = ((tb[32 + i23] as u16) << 4) | tb[48 + i23] as u16;
            dot += scales[g] * (u01 + u23) as f32;
        }
        out[j] = dot + sum_mn;
    }
}

/// LIGHTFOOT x86_64 AVX2+FMA arm — adc8_avx2_packed4's two-gather structure
/// on the rq2 pair-sum estimator: per group, ONE i32gather pulls the code
/// byte for all 8 docs (aligned-u32 gather + variable shift, exact — 96 is a
/// multiple of 4 so the 4-byte read never crosses a row end), then FOUR u8
/// table gathers recombine the 12-bit pair values. CROSS-ARCH LAW: this arm
/// COMPILES on x86_64 (cargo check --target x86_64-apple-darwin) but is
/// RUNS-UNTESTED on x86 silicon — the M3/NEON gates are primary; the x86
/// landing is phase 2 per the registry. Table gathers may read <=3 bytes
/// past a group's 64B table (scale-1 i32gather reads 4B at idx<=15): for
/// g<95 that lands in the next group's table; for g=95 it lands inside the
/// caller's RqPrep allocation (tables is a fixed array field, scales
/// follows) — defined in practice, same pragmatic class as adc8_avx2_packed4.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn rq2_gather8_avx2(
    tables: &[u8],
    scales: &[f32],
    sum_mn: f32,
    codes: &[u8],
    docs: &[u32; 8],
    out: &mut [f32; 8],
    g: usize,
) {
    use std::arch::x86_64::*;
    assert!(tables.len() >= g * 64 && scales.len() >= g && g > 0);
    let cp = codes.as_ptr();
    let mut base = [0i32; 8];
    for j in 0..8 {
        base[j] = (docs[j] as usize * g) as i32;
    }
    let vbase = _mm256_loadu_si256(base.as_ptr() as *const __m256i);
    let m_ff = _mm256_set1_epi32(0xFF);
    let m_15 = _mm256_set1_epi32(15);
    let mut acc = _mm256_setzero_ps();
    for g in 0..g {
        // code byte per doc: offset doc*g+g (all multiples of 4 + g)
        let voff = _mm256_add_epi32(vbase, _mm256_set1_epi32(g as i32));
        let raw = _mm256_i32gather_epi32(cp as *const i32, _mm256_srli_epi32(voff, 2), 4);
        let byte = _mm256_and_si256(_mm256_srlv_epi32(raw,
            _mm256_slli_epi32(_mm256_and_si256(voff, _mm256_set1_epi32(3)), 3)), m_ff);
        let i01 = _mm256_srli_epi32(byte, 4);
        let i23 = _mm256_and_si256(byte, m_15);
        let tb = tables.as_ptr().add(g * 64);
        let gth = |off: isize, idx: __m256i| -> __m256i {
            _mm256_and_si256(
                _mm256_i32gather_epi32(tb.offset(off) as *const i32, idx, 1), m_ff)
        };
        let u01 = _mm256_or_si256(_mm256_slli_epi32(gth(0, i01), 4), gth(16, i01));
        let u23 = _mm256_or_si256(_mm256_slli_epi32(gth(32, i23), 4), gth(48, i23));
        let uf = _mm256_cvtepi32_ps(_mm256_add_epi32(u01, u23));
        acc = _mm256_fmadd_ps(uf, _mm256_set1_ps(*scales.get_unchecked(g)), acc);
    }
    acc = _mm256_add_ps(acc, _mm256_set1_ps(sum_mn));
    _mm256_storeu_ps(out.as_mut_ptr(), acc);
}

/// LIGHTFOOT gather-ADC dispatcher (mirrors rq2_batch32's dispatch shape).
/// aarch64: bit-identical NEON arm. x86_64: AVX2+FMA when detected (loud
/// one-time RUNS-UNTESTED banner per the cross-arch law), scalar reference
/// otherwise. Other archs: scalar reference.
pub unsafe fn rq2_gather8(
    tables: &[u8],
    scales: &[f32],
    sum_mn: f32,
    codes: &[u8],
    docs: &[u32; 8],
    out: &mut [f32; 8],
    g: usize,
) {
    assert!(g > 0, "rq2_gather8: group count must be > 0");
    #[cfg(target_arch = "aarch64")]
    unsafe { rq2_gather8_neon(tables, scales, sum_mn, codes, docs, out, g) }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        static WARNED: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma") {
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("[lightfoot] x86_64 gather arm: AVX2+FMA DETECTED \
                           -> AVX2 arm ACTIVE (cross-arch law: RUNS on x86 silicon)");
            }
            rq2_gather8_avx2(tables, scales, sum_mn, codes, docs, out, g)
        } else {
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("[lightfoot] x86_64 gather arm: AVX2/FMA NOT DETECTED \
                           -> SCALAR FALLBACK (cross-arch law: x86 arm did NOT run)");
            }
            rq2_gather8_scalar(tables, scales, sum_mn, codes, docs, out, g)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    rq2_gather8_scalar(tables, scales, sum_mn, codes, docs, out, g)
}

/// GLASSFOOT G1 (gf_a, 2026-10-21): the M4-stride gather twin of
/// rq2_gather8 — IDENTICAL per-lane math (the rq2 pair-sum estimator, same
/// op order, bit-identical to rq2_gather8_neon when stride == g), but the
/// code-row STRIDE is a separate parameter: the flat 64B-stride layout
/// (32B 2-bit payload + 32B zero pad, REGISTRY_GLASSFOOT_20261021 L1/M4)
/// pads every record to one whole cache line. Only the row addressing
/// differs (doc*stride + g instead of doc*g + g); tables/scales/sum_mn
/// semantics are unchanged. CROSS-ARCH LAW: the x86_64 AVX2 arm is
/// COMPILE-UNTESTED on this host toolchain (same label class as
/// rq2_gather8_avx2); M3/NEON gates are primary.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn rq2_gather8s_neon(
    tables: &[u8],
    scales: &[f32],
    sum_mn: f32,
    codes: &[u8],
    docs: &[u32; 8],
    out: &mut [f32; 8],
    g: usize,
    stride: usize,
) {
    use std::arch::aarch64::*;
    assert!(tables.len() >= g * 64 && scales.len() >= g && g > 0 && stride >= g);
    let mut acc0 = vdupq_n_f32(0.0); // docs 0..3
    let mut acc1 = vdupq_n_f32(0.0); // docs 4..7
    for g in 0..g {
        let tb = tables.as_ptr().add(g * 64);
        let s = vdupq_n_f32(*scales.get_unchecked(g));
        // identical scalar-load trade as rq2_gather8_neon (NEON has no byte
        // gather): 8 code-byte loads per group, FMA-vectorized accumulate.
        let mut u_lo = [0f32; 4];
        let mut u_hi = [0f32; 4];
        for (j, uj) in u_lo.iter_mut().chain(u_hi.iter_mut()).enumerate() {
            let base = *docs.get_unchecked(j) as usize * stride + g;
            let c = *codes.get_unchecked(base);
            let i01 = (c >> 4) as usize;
            let i23 = (c & 15) as usize;
            let u01 = ((*tb.add(i01) as u16) << 4) | *tb.add(16 + i01) as u16;
            let u23 = ((*tb.add(32 + i23) as u16) << 4) | *tb.add(48 + i23) as u16;
            *uj = (u01 + u23) as f32;
        }
        acc0 = vfmaq_f32(acc0, vld1q_f32(u_lo.as_ptr()), s);
        acc1 = vfmaq_f32(acc1, vld1q_f32(u_hi.as_ptr()), s);
    }
    let off = vdupq_n_f32(sum_mn);
    vst1q_f32(out.as_mut_ptr(), vaddq_f32(acc0, off));
    vst1q_f32(out.as_mut_ptr().add(4), vaddq_f32(acc1, off));
}

/// GLASSFOOT G1 scalar reference for the M4-stride gather (mirrors
/// rq2_gather8_scalar with a separate row stride).
pub fn rq2_gather8s_scalar(
    tables: &[u8],
    scales: &[f32],
    sum_mn: f32,
    codes: &[u8],
    docs: &[u32; 8],
    out: &mut [f32; 8],
    g: usize,
    stride: usize,
) {
    assert!(tables.len() >= g * 64 && scales.len() >= g && g > 0 && stride >= g);
    for j in 0..8 {
        let base = docs[j] as usize * stride;
        let mut dot = 0f32;
        for g in 0..g {
            let c = codes[base + g];
            let tb = &tables[g * 64..g * 64 + 64];
            let i01 = (c >> 4) as usize;
            let i23 = (c & 15) as usize;
            let u01 = ((tb[i01] as u16) << 4) | tb[16 + i01] as u16;
            let u23 = ((tb[32 + i23] as u16) << 4) | tb[48 + i23] as u16;
            dot += scales[g] * (u01 + u23) as f32;
        }
        out[j] = dot + sum_mn;
    }
}

/// GLASSFOOT G1 x86_64 AVX2+FMA arm of the M4-stride gather (stride-aware
/// addressing on rq2_gather8_avx2's structure; note the code-byte u32
/// gather reads 4B at (doc*stride+g) & ~3 — with stride a multiple of 4 and the
/// payload in the FIRST stride bytes, the 4-byte window never crosses into
/// the pad region beyond the payload's last 4-byte word).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn rq2_gather8s_avx2(
    tables: &[u8],
    scales: &[f32],
    sum_mn: f32,
    codes: &[u8],
    docs: &[u32; 8],
    out: &mut [f32; 8],
    g: usize,
    stride: usize,
) {
    use std::arch::x86_64::*;
    assert!(tables.len() >= g * 64 && scales.len() >= g && g > 0 && stride >= g);
    let cp = codes.as_ptr();
    let mut base = [0i32; 8];
    for j in 0..8 {
        base[j] = (docs[j] as usize * stride) as i32;
    }
    let vbase = _mm256_loadu_si256(base.as_ptr() as *const __m256i);
    let m_ff = _mm256_set1_epi32(0xFF);
    let m_15 = _mm256_set1_epi32(15);
    let mut acc = _mm256_setzero_ps();
    for g in 0..g {
        let voff = _mm256_add_epi32(vbase, _mm256_set1_epi32(g as i32));
        let raw = _mm256_i32gather_epi32(cp as *const i32, _mm256_srli_epi32(voff, 2), 4);
        let byte = _mm256_and_si256(_mm256_srlv_epi32(raw,
            _mm256_slli_epi32(_mm256_and_si256(voff, _mm256_set1_epi32(3)), 3)), m_ff);
        let i01 = _mm256_srli_epi32(byte, 4);
        let i23 = _mm256_and_si256(byte, m_15);
        let tb = tables.as_ptr().add(g * 64);
        let gth = |off: isize, idx: __m256i| -> __m256i {
            _mm256_and_si256(
                _mm256_i32gather_epi32(tb.offset(off) as *const i32, idx, 1), m_ff)
        };
        let u01 = _mm256_or_si256(_mm256_slli_epi32(gth(0, i01), 4), gth(16, i01));
        let u23 = _mm256_or_si256(_mm256_slli_epi32(gth(32, i23), 4), gth(48, i23));
        let uf = _mm256_cvtepi32_ps(_mm256_add_epi32(u01, u23));
        acc = _mm256_fmadd_ps(uf, _mm256_set1_ps(*scales.get_unchecked(g)), acc);
    }
    acc = _mm256_add_ps(acc, _mm256_set1_ps(sum_mn));
    _mm256_storeu_ps(out.as_mut_ptr(), acc);
}

/// GLASSFOOT G1 M4-stride gather dispatcher (mirrors rq2_gather8's shape).
pub unsafe fn rq2_gather8s(
    tables: &[u8],
    scales: &[f32],
    sum_mn: f32,
    codes: &[u8],
    docs: &[u32; 8],
    out: &mut [f32; 8],
    g: usize,
    stride: usize,
) {
    assert!(g > 0, "rq2_gather8s: group count must be > 0");
    assert!(stride >= g, "rq2_gather8s: stride {stride} < payload {g}");
    #[cfg(target_arch = "aarch64")]
    unsafe { rq2_gather8s_neon(tables, scales, sum_mn, codes, docs, out, g, stride) }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        static WARNED_GF: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma") {
            if !WARNED_GF.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("[gf] x86_64 M4-stride gather arm: AVX2+FMA DETECTED \
                           -> AVX2 arm ACTIVE (cross-arch law: RUNS on x86 silicon)");
            }
            rq2_gather8s_avx2(tables, scales, sum_mn, codes, docs, out, g, stride)
        } else {
            if !WARNED_GF.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("[gf] x86_64 M4-stride gather arm: AVX2/FMA NOT DETECTED \
                           -> SCALAR FALLBACK (cross-arch law: x86 arm did NOT run)");
            }
            rq2_gather8s_scalar(tables, scales, sum_mn, codes, docs, out, g, stride)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    rq2_gather8s_scalar(tables, scales, sum_mn, codes, docs, out, g, stride)
}

/// GLASSFOOT G1: the effective walk-code array + row stride. Default arm:
/// the packed `codes` at the payload row width (bit-identical). GF arm:
/// the flat 64B-stride array (M4). Every walk site that addresses code
/// rows by node id MUST use this pair so both layouts score identically.
impl Rabitq {
    #[inline(always)]
    fn code_array(&self) -> (&[u8], usize) {
        // GF_P2: the colocated code view (stride = the 320B row; the gather's
        // byte offset lands on the inline 32B payload). Only the row ADDRESSING
        // differs from gf_flat — the payload bytes are tripwire-identical.
        if let Some(c) = &self.gf_p2_coloc {
            return (c.codes_view(), crate::gf_p2::ROW_BYTES);
        }
        match &self.gf_flat {
            Some(g) => (g.codes.as_slice(), g.stride),
            None => (self.codes.as_slice(), self.row_bytes()),
        }
    }
}

/// CODEC DUEL 1.5b (b27, 2026-10-20): 1-bit LIGHTFOOT gather twin of
/// rq1_batch32_scalar_g::<48> — REGISTRY_CODEC_20261020 arm A (RaBitQ-48B in
/// the flat layout). 8 docs per call; each doc's 48B 1-bit row is read from
/// the flat [N,48] `codes` array at codes[doc*48..].
///
/// ESTIMATOR CONTRACT: out[j] = (2*set_sum_j - sum_qp)/sqrt(D) — the EXACT
/// rq1_batch32_scalar_g::<48> lane math (byte-ascending, bit-ascending
/// summation), so the walk admit formula `nr2 - k_inv*nr_q*dot` is unchanged.
/// Bit convention: dim 8g+j at byte g, bit 7-j (bit=1 <=> rotated coord >= 0).
///
/// SAFETY: `codes` must hold >= (max(docs)+1)*48 bytes; `qp` >= 384, docs may
/// repeat (chunk padding duplicates a live lane; the duplicate's dot is
/// discarded, exactly the batch kernel's pad class).
pub fn rq1_gather8_scalar(
    codes: &[u8],
    qp: &[f32],
    sum_qp: f32,
    docs: &[u32; 8],
    out: &mut [f32; 8],
) {
    rq1_gather8_scalar_g::<48>(codes, qp, sum_qp, docs, out, RQ_DIM)
}

/// Const-generic scalar body — GB byte-groups of 8 dims per row (48 = the
/// full-width 1-bit row; the sub-width instantiations ride the same math).
pub fn rq1_gather8_scalar_g<const GB: usize>(
    codes: &[u8],
    qp: &[f32],
    sum_qp: f32,
    docs: &[u32; 8],
    out: &mut [f32; 8],
    d: usize,
) {
    assert!(qp.len() >= GB * 8 && codes.len() >= GB, "rq1_gather8 inputs");
    let inv_sqrt_d = (d as f32).sqrt().recip();
    for j in 0..8 {
        let base = docs[j] as usize * GB;
        let mut set_sum = 0f32;
        for g in 0..GB {
            let byte = codes[base + g];
            for bit in 0..8usize {
                if (byte >> (7 - bit)) & 1 == 1 {
                    set_sum += qp[g * 8 + bit];
                }
            }
        }
        out[j] = (2.0 * set_sum - sum_qp) * inv_sqrt_d;
    }
}

/// aarch64 NEON arm of rq1_gather8 — the rq1_batch32_neon_g::<48> algorithm
/// with the 32 contiguous lanes replaced by 8 gathered docs: per byte-group g
/// the 8 docs' code bytes are scalar-loaded (NEON has no byte gather — the
/// same trade rq2_gather8_neon documents), each bit j widened 0/1 -> f32 and
/// FMA'd against broadcast(qp[8g+j]) into two float32x4 accumulators. FMA vs
/// the scalar arm's mul+add: last-bit deltas possible (the fidelity gate's
/// pearson bar absorbs them; the aarch64 walk always takes this arm).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn rq1_gather8_neon(
    codes: &[u8],
    qp: &[f32],
    sum_qp: f32,
    docs: &[u32; 8],
    out: &mut [f32; 8],
) {
    unsafe { rq1_gather8_neon_g::<48>(codes, qp, sum_qp, docs, out, RQ_DIM) }
}

/// Const-generic NEON body (SIZE-DIAL 1b shape — GB byte-groups per row).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn rq1_gather8_neon_g<const GB: usize>(
    codes: &[u8],
    qp: &[f32],
    sum_qp: f32,
    docs: &[u32; 8],
    out: &mut [f32; 8],
    d: usize,
) {
    use std::arch::aarch64::*;
    assert!(qp.len() >= GB * 8 && codes.len() >= GB, "rq1_gather8 inputs");
    let mut acc0 = vdupq_n_f32(0.0); // docs 0..3
    let mut acc1 = vdupq_n_f32(0.0); // docs 4..7
    // row bases for the 8 gathered docs (48B rows, doc-major)
    let mut rowb = [0usize; 8];
    for j in 0..8 {
        rowb[j] = docs[j] as usize * GB;
    }
    let oneq = vdupq_n_u8(1);
    for g in 0..GB {
        // 8 scalar byte loads -> a zero-padded uint8x16 (low 8 = the docs;
        // the no-gather NEON trade — same as rq2_gather8_neon's scalar loads)
        let mut bytes = [0u8; 16];
        for j in 0..8 {
            bytes[j] = *codes.get_unchecked(rowb[j] + g);
        }
        let c = vld1q_u8(bytes.as_ptr());
        // bit 7-j = dim 8g+j. Const-shift right by 7-j brings bit (7-j) to
        // bit 0 (the exact rq1_batch32_neon_g convention: j=0 <-> sh 7,
        // j=7 <-> the c&1 lsb arm). Only the low 8 lanes hold docs.
        macro_rules! bit_fma {
            ($j:expr, $sh:expr) => {{
                let val = vdupq_n_f32(*qp.get_unchecked(g * 8 + $j));
                let m = vandq_u8(vshrq_n_u8::<$sh>(c), oneq); // 0/1 per doc
                let w = vmovl_u8(vget_low_u8(m)); // u16x8 = the 8 docs
                let lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(w)));  // docs 0..3
                let hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(w))); // docs 4..7
                acc0 = vfmaq_f32(acc0, lo, val);
                acc1 = vfmaq_f32(acc1, hi, val);
            }};
        }
        bit_fma!(0, 7); bit_fma!(1, 6); bit_fma!(2, 5); bit_fma!(3, 4);
        bit_fma!(4, 3); bit_fma!(5, 2); bit_fma!(6, 1);
        {
            let val = vdupq_n_f32(*qp.get_unchecked(g * 8 + 7));
            let m = vandq_u8(c, oneq); // bit 0 = dim 8g+7
            let w = vmovl_u8(vget_low_u8(m));
            let lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(w)));
            let hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(w)));
            acc0 = vfmaq_f32(acc0, lo, val);
            acc1 = vfmaq_f32(acc1, hi, val);
        }
    }
    // out = (2*set_sum - sum_qp)/sqrt(D), per the batch kernel's epilogue
    let inv = vdupq_n_f32((d as f32).sqrt().recip());
    let off = vdupq_n_f32(sum_qp * (d as f32).sqrt().recip());
    let v0 = vsubq_f32(vmulq_f32(vaddq_f32(acc0, acc0), inv), off);
    let v1 = vsubq_f32(vmulq_f32(vaddq_f32(acc1, acc1), inv), off);
    // store as two f32x4 into out[0..8]
    vst1q_f32(out.as_mut_ptr(), v0);
    vst1q_f32(out.as_mut_ptr().add(4), v1);
}

/// CODEC DUEL 1.5b: 1-bit gather dispatcher (mirrors rq2_gather8's shape).
/// aarch64: NEON arm. x86_64/other archs: the arch-neutral scalar body —
/// compiled and runnable on x86_64, but per the CROSS-ARCH LAW the x86 path
/// is RUNS-UNTESTED until the CI lane (same class as the SIZE-DIAL 1b 1-bit
/// x86 scalar path); an AVX2 gather arm is a phase-2 garnish, not built.
pub unsafe fn rq1_gather8(
    codes: &[u8],
    qp: &[f32],
    sum_qp: f32,
    docs: &[u32; 8],
    out: &mut [f32; 8],
    d: usize,
) {
    #[cfg(target_arch = "aarch64")]
    unsafe { rq1_gather8_neon_g::<48>(codes, qp, sum_qp, docs, out, d) }
    #[cfg(not(target_arch = "aarch64"))]
    rq1_gather8_scalar_g::<48>(codes, qp, sum_qp, docs, out, d)
}

/// Width-dispatching 1-bit gather (lane_bytes in {24,32,40,48} — the same
/// widths as rq1_batch32_disp; the duel arms run 48).
pub unsafe fn rq1_gather8_disp(lane_bytes: usize, codes: &[u8],
                               qp: &[f32], sum_qp: f32,
                               docs: &[u32; 8], out: &mut [f32; 8], d: usize) {
    match lane_bytes {
        48 => unsafe { rq1_gather8_g::<48>(codes, qp, sum_qp, docs, out, d) },
        40 => unsafe { rq1_gather8_g::<40>(codes, qp, sum_qp, docs, out, d) },
        32 => unsafe { rq1_gather8_g::<32>(codes, qp, sum_qp, docs, out, d) },
        24 => unsafe { rq1_gather8_g::<24>(codes, qp, sum_qp, docs, out, d) },
        16 => unsafe { rq1_gather8_g::<16>(codes, qp, sum_qp, docs, out, d) },
        g => panic!("rq1_gather8_disp: unsupported lane_bytes {g} (want 16/24/32/40/48)"),
    }
}

/// Const-generic 1-bit gather arch dispatcher (mirror of rq1_batch32_g).
#[inline(always)]
pub unsafe fn rq1_gather8_g<const GB: usize>(codes: &[u8], qp: &[f32],
                                             sum_qp: f32,
                                             docs: &[u32; 8], out: &mut [f32; 8],
                                             d: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe { rq1_gather8_neon_g::<GB>(codes, qp, sum_qp, docs, out, d) }
    #[cfg(not(target_arch = "aarch64"))]
    rq1_gather8_scalar_g::<GB>(codes, qp, sum_qp, docs, out, d)
}

/// CODEC DUEL 1.5b: PQ4-ADC gather dispatcher — REGISTRY_CODEC_20261020 arm B.
/// The scoring kernels are crown.rs's adc8 gather-ADC family, deployed on the
/// PQ pack for the first time; their input contract fits EXACTLY: PQ codes
/// are doc-major 48B rows of 96 4-bit subquantizer nibbles (crown's packed4
/// convention: byte t holds subquantizer 2t in its LOW nibble and 2t+1 in its
/// HIGH nibble — packer b27_codec_pq_train.rs writes exactly this), so the
/// call is adc8_{neon,avx2_packed4}(codes, d=96, lut, docs) with the per-query
/// LUT lut[s*16+c] = <q_sub(s), cb[s,c]> (96*16 f32, built in prep()).
///
/// out[j] = sum_s lut[s*16 + code_s(doc_j)] — the per-doc ascending-subq
/// summation order of adc_packed4, so the scalar arm below (the per-doc
/// reference, mul+add) matches the NEON arm's FMA lanes to the last bit
/// class of rq2_gather8 (fidelity gate: pearson >= 0.9999 on >=10k vecs).
pub unsafe fn pq_gather8(
    codes: &[u8],
    lut: &[f32],
    docs: &[u32; 8],
    out: &mut [f32; 8],
) {
    assert!(lut.len() >= 96 * 16, "pq lut must be 96*16");
    #[cfg(target_arch = "aarch64")]
    unsafe { *out = crate::crown::CrownPack::adc8_neon(codes, 96, lut, docs) }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        static WARNED: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("[pq-gather] x86_64 arm: adc8_avx2_packed4 COMPILED, \
                       RUNS-UNTESTED on x86 silicon (cross-arch law; M3/NEON gates primary)");
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            *out = crate::crown::CrownPack::adc8_avx2_packed4(codes, 96, lut, docs);
        } else {
            for j in 0..8 {
                out[j] = crate::crown::CrownPack::adc_packed4(codes, 96, lut, docs[j]);
            }
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    for j in 0..8 {
        out[j] = crate::crown::CrownPack::adc_packed4(codes, 96, lut, docs[j]);
    }
}

/// x86_64 AVX2 batch-32 on one YPT2 3072B block — the rq2_batch32_neon port
/// per the cross-arch law (compiled AND run on x86_64, 2026-10-15 droplet).
///
/// Prep format is byte-identical to the aarch64 kernel (12-bit pair tables,
/// per-group scales, sum_mn) — all index adaptation happens INSIDE here:
///
///   * vpshufb is per-128-lane with 4-bit indices (bit 7 = zero flag). The
///     16-entry u8 tables broadcast cleanly to both lanes
///     (_mm256_broadcastsi128_si256), and the code nibbles (0..=15 after the
///     AND) can never set bit 7 — so NO masking pass and NO table-layout
///     change vs NEON (vqtbl1q needed the explicit vand because out-of-range
///     indices read 0; vpshufb needs none for in-range 4-bit indices).
///   * The NEON "(thi<<4)|tlo recombined in u16" step becomes the classic
///     vpmaddubsw trick: unpack(b_lo, a_hi) pairs each lane's [tlo, thi]
///     bytes, and madd against i8 multipliers [1, 16] yields
///     tlo + 16*thi = the 12-bit pair value directly as i16 (<= 4335, no
///     saturation). pair = u01 + u23 <= 8670 stays in i16. Same class as the
///     in-house adc8_avx2 kernels (crown.rs).
///   * unpack interleaves per 128-bit lane, so the i16/f32 lane order is
///     [0..8,16..24] / [8..16,24..32]; the epilogue writes the four f32x8
///     accumulators to out[] in that fixed order (sum_mn added once).
///
/// Requires AVX2 (caller checks is_x86_feature_detected!("avx2")).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn rq2_batch32_avx2(
    tables: &[u8; 96 * 64],
    scales: &[f32; 96],
    sum_mn: f32,
    block: &[u8; 96 * 32],
    out: &mut [f32; 32],
) {
    use std::arch::x86_64::*;
    let msk = _mm256_set1_epi8(0x0f);
    // vpmaddubsw multipliers [1, 16] (i8): u = tlo*1 + thi*16
    let mul = _mm256_set1_epi16(0x1001); // bytes [0x01, 0x10] repeated
    let mut acc_a = _mm256_setzero_ps(); // lanes 0..8
    let mut acc_b = _mm256_setzero_ps(); // lanes 8..16
    let mut acc_c = _mm256_setzero_ps(); // lanes 16..24
    let mut acc_d = _mm256_setzero_ps(); // lanes 24..32
    for g in 0..96 {
        // one group's 32 code bytes = one full 256-bit register
        let c = _mm256_loadu_si256(block.as_ptr().add(g * 32) as *const __m256i);
        let idx01 = _mm256_and_si256(_mm256_srli_epi16(c, 4), msk); // dims01 index
        let idx23 = _mm256_and_si256(c, msk); // dims23 index
        let thi01 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
            tables.as_ptr().add(g * 64) as *const __m128i));
        let tlo01 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
            tables.as_ptr().add(g * 64 + 16) as *const __m128i));
        let thi23 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
            tables.as_ptr().add(g * 64 + 32) as *const __m128i));
        let tlo23 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
            tables.as_ptr().add(g * 64 + 48) as *const __m128i));
        // table lookups: vpshufb (indices are 4-bit nibbles, bit 7 never set)
        let a01 = _mm256_shuffle_epi8(thi01, idx01);
        let b01 = _mm256_shuffle_epi8(tlo01, idx01);
        let a23 = _mm256_shuffle_epi8(thi23, idx23);
        let b23 = _mm256_shuffle_epi8(tlo23, idx23);
        // interleave [tlo, thi] per lane -> madd(*[1,16]) = (thi<<4)|tlo in i16
        let pair_lo = _mm256_add_epi16(
            _mm256_maddubs_epi16(_mm256_unpacklo_epi8(b01, a01), mul),
            _mm256_maddubs_epi16(_mm256_unpacklo_epi8(b23, a23), mul));
        let pair_hi = _mm256_add_epi16(
            _mm256_maddubs_epi16(_mm256_unpackhi_epi8(b01, a01), mul),
            _mm256_maddubs_epi16(_mm256_unpackhi_epi8(b23, a23), mul));
        // pair_lo lanes (unpack order): [0..8 | 16..24]; pair_hi: [8..16 | 24..32]
        let scale = _mm256_set1_ps(*scales.get_unchecked(g));
        let lo0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(
            _mm256_castsi256_si128(pair_lo)));
        let lo1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(
            _mm256_extracti128_si256(pair_lo, 1)));
        let hi0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(
            _mm256_castsi256_si128(pair_hi)));
        let hi1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(
            _mm256_extracti128_si256(pair_hi, 1)));
        acc_a = _mm256_add_ps(acc_a, _mm256_mul_ps(lo0, scale));
        acc_c = _mm256_add_ps(acc_c, _mm256_mul_ps(lo1, scale));
        acc_b = _mm256_add_ps(acc_b, _mm256_mul_ps(hi0, scale));
        acc_d = _mm256_add_ps(acc_d, _mm256_mul_ps(hi1, scale));
    }
    let off = _mm256_set1_ps(sum_mn);
    _mm256_storeu_ps(out.as_mut_ptr(), _mm256_add_ps(acc_a, off));
    _mm256_storeu_ps(out.as_mut_ptr().add(8), _mm256_add_ps(acc_b, off));
    _mm256_storeu_ps(out.as_mut_ptr().add(16), _mm256_add_ps(acc_c, off));
    _mm256_storeu_ps(out.as_mut_ptr().add(24), _mm256_add_ps(acc_d, off));
}

/// x86_64 AVX-512BW batch-32 on one YPT2 3072B block — the contest-chip
/// (Xeon Gold 6230, Cascade Lake) variant of rq2_batch32_avx2, block 8.
///
/// Same prep bytes, same math, same output order as the AVX2 kernel — one
/// vpshufb now covers FOUR 16-byte lookups = 64 code bytes per iteration:
/// a 512-bit register holds TWO consecutive groups (group g in bytes 0..32,
/// group g+1 in bytes 32..64), and each 128-bit lane's table is assembled as
/// [t_g, t_g, t_g1, t_g1] via 2x broadcast_i32x4 + shuffle_i32x4, so every
/// lane shuffles its own group's nibbles against its own group's 16-entry
/// table (vpshufb stays per-128-lane on AVX-512; no VBMI vpermb on CLX, and
/// none is needed). Nibble masking and the vpmaddubsw [1,16] recombine are
/// identical to the AVX2 port (4-bit indices, bit7=zero semantics unused).
/// Halves the shuffle/madd/cvt/FMA count per group vs AVX2 at the cost of
/// +2 table-build ops per group.
///
/// Lane bookkeeping: unpacklo per 128-lane gives pair sums for out-lanes
/// [g:0..8, g:16..24, g1:0..8, g1:16..24] — i.e. low 256 bits = group g,
/// high 256 bits = group g+1, BOTH in the f32 order [0..8, 16..24]. So two
/// f32x16 accumulators (acc_lo/acc_hi) cover the full 32 output lanes with
/// per-group set1 scales; the epilogue splits each 512 accumulator into its
/// 256-bit halves and stores in the same fixed order as the AVX2 kernel.
///
/// Cascade Lake downclocking note: 512-bit ops can trigger license-based
/// frequency reduction, but at this kernel's batch-32 duty cycle the wider
/// op halves the uop count per code byte, so the throughput win dominates —
/// standard batch-workload behavior, do not fear the license.
///
/// Requires AVX-512BW (which architecturally implies AVX-512F; the dispatcher
/// checks both anyway). Caller must have run is_x86_feature_detected.
/// CROSS-ARCH LAW (block 8): COMPILE-validated on x86_64 targets only until
/// real 6230 silicon (CI/VIBE) — the droplet lacks AVX-512, so the run-validated
/// coverage here is the dispatch FALLBACK path (avx512 check fails -> avx2).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
pub unsafe fn rq2_batch32_avx512(
    tables: &[u8; 96 * 64],
    scales: &[f32; 96],
    sum_mn: f32,
    block: &[u8; 96 * 32],
    out: &mut [f32; 32],
) {
    use std::arch::x86_64::*;
    let msk = _mm512_set1_epi8(0x0f);
    let mul = _mm512_set1_epi16(0x1001); // vpmaddubsw multipliers [1, 16]
    let mut acc_lo = _mm512_setzero_ps(); // out lanes [0..8, 16..24]
    let mut acc_hi = _mm512_setzero_ps(); // out lanes [8..16, 24..32]
    let mut g = 0usize;
    while g < 96 {
        let c = _mm512_loadu_si512(block.as_ptr().add(g * 32) as *const __m512i);
        let idx01 = _mm512_and_si512(_mm512_srli_epi16(c, 4), msk);
        let idx23 = _mm512_and_si512(c, msk);
        macro_rules! pair_table {
            ($off:expr) => {{
                let tg = _mm512_broadcast_i32x4(_mm_loadu_si128(
                    tables.as_ptr().add(g * 64 + $off) as *const __m128i));
                let tg1 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                    tables.as_ptr().add((g + 1) * 64 + $off) as *const __m128i));
                _mm512_shuffle_i32x4::<0x44>(tg, tg1)
            }};
        }
        let thi01 = pair_table!(0);
        let tlo01 = pair_table!(16);
        let thi23 = pair_table!(32);
        let tlo23 = pair_table!(48);
        let a01 = _mm512_shuffle_epi8(thi01, idx01);
        let b01 = _mm512_shuffle_epi8(tlo01, idx01);
        let a23 = _mm512_shuffle_epi8(thi23, idx23);
        let b23 = _mm512_shuffle_epi8(tlo23, idx23);
        let pair_lo = _mm512_add_epi16(
            _mm512_maddubs_epi16(_mm512_unpacklo_epi8(b01, a01), mul),
            _mm512_maddubs_epi16(_mm512_unpacklo_epi8(b23, a23), mul));
        let pair_hi = _mm512_add_epi16(
            _mm512_maddubs_epi16(_mm512_unpackhi_epi8(b01, a01), mul),
            _mm512_maddubs_epi16(_mm512_unpackhi_epi8(b23, a23), mul));
        let sc_g = _mm512_set1_ps(*scales.get_unchecked(g));
        let sc_g1 = _mm512_set1_ps(*scales.get_unchecked(g + 1));
        let lo_g = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
            _mm512_castsi512_si256(pair_lo)));
        let lo_g1 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
            _mm512_extracti64x4_epi64::<1>(pair_lo)));
        let hi_g = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
            _mm512_castsi512_si256(pair_hi)));
        let hi_g1 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
            _mm512_extracti64x4_epi64::<1>(pair_hi)));
        acc_lo = _mm512_fmadd_ps(lo_g, sc_g, acc_lo);
        acc_lo = _mm512_fmadd_ps(lo_g1, sc_g1, acc_lo);
        acc_hi = _mm512_fmadd_ps(hi_g, sc_g, acc_hi);
        acc_hi = _mm512_fmadd_ps(hi_g1, sc_g1, acc_hi);
        g += 2;
    }
    let off = _mm512_set1_ps(sum_mn);
    let lo = _mm512_add_ps(acc_lo, off);
    let hi = _mm512_add_ps(acc_hi, off);
    _mm256_storeu_ps(out.as_mut_ptr(), _mm512_castps512_ps256(lo));
    _mm256_storeu_ps(out.as_mut_ptr().add(8), _mm512_castps512_ps256(hi));
    _mm256_storeu_ps(out.as_mut_ptr().add(16), _mm512_extractf32x8_ps::<1>(lo));
    _mm256_storeu_ps(out.as_mut_ptr().add(24), _mm512_extractf32x8_ps::<1>(hi));
}

/// YPT2 batch-32 dispatcher — runtime feature detection with scalar fallback
/// (the code must COMPILE and RUN on any x86_64, AVX-512/AVX2 present or not).
/// aarch64: the NEON kernel (always available). x86_64: AVX-512BW first (block 8,
/// contest chip Xeon Gold 6230), else AVX2, else the scalar reference.
/// Other archs: scalar.
#[inline(always)]
pub fn rq2_batch32_supported() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    { "neon" }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512f") { "avx512bw" }
        else if std::arch::is_x86_feature_detected!("avx2") { "avx2" }
        else { "scalar" }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    { "scalar" }
}

/// Dispatching twin of rq2_batch32_neon (same signature, same contract).
/// Call sites use this; the arch-specific kernels stay addressable directly
/// for benches/fidelity checks.
#[inline(always)]
pub unsafe fn rq2_batch32(
    tables: &[u8; 96 * 64],
    scales: &[f32; 96],
    sum_mn: f32,
    block: &[u8; 96 * 32],
    out: &mut [f32; 32],
) {
    #[cfg(target_arch = "aarch64")]
    unsafe { rq2_batch32_neon(tables, scales, sum_mn, block, out) }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        // AVX-512BW first (contest chip Xeon Gold 6230), AVX2 next, scalar last
        if std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512f") {
            rq2_batch32_avx512(tables, scales, sum_mn, block, out)
        } else if std::arch::is_x86_feature_detected!("avx2") {
            rq2_batch32_avx2(tables, scales, sum_mn, block, out)
        } else {
            rq2_batch32_scalar(tables, scales, sum_mn, block, out)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    rq2_batch32_scalar(tables, scales, sum_mn, block, out)
}

/// BUILDER BLOCK 23 (D2, 2026-10-18): 1-bit YPT1 batch-32 kernel — scores
/// one 1536B block ([6 groups][32 lanes] of 48B code rows) against the
/// full-precision rotated query q'. Output contract matches the 2-bit kernel:
/// out[lane] = (xbar · q') INCLUDING the 1/sqrt(D) factor, so the admit
/// formula `nr2 - k_inv * nr_q * dot` is mode-agnostic (for 1-bit,
/// est_cos = out/sv and rank = nr2 - 2*nr*nr_q*est_cos = nr2 - k_inv*nr_q*out).
/// Scalar reference (arch-neutral; the x86 fallback arm and fidelity ground
/// truth). Bit convention: dim 8g+j lives at byte g, bit 7-j (bit=1 <=>
/// rotated coord >= 0) — identical to the key() 1-bit path.
///
/// SIZE-DIAL 1b (b27, 2026-10-20): const-generic over the byte-group count
/// GB (= code row bytes). GB=48 is the full-width 1-bit row; GB in
/// {24,32,40} are the SUB-1-BIT dim-subsampled lanes (k = GB*8 top-variance
/// rotated dims, ranked by pack_rabitq1_sub.py; the engine permutes qp into
/// stored-dim order at prep, so the kernel math is UNCHANGED). The kernel
/// runs over stored dims only; sum_qp must be the STORED-dims-only sum
/// (prep() does this when a sub_rank is attached — see set_sub_rank).
pub fn rq1_batch32_scalar(block: &[u8; 1536], qp: &[f32], sum_qp: f32, out: &mut [f32; 32]) {
    rq1_batch32_scalar_g::<48>(block, qp, sum_qp, out, RQ_DIM)
}

/// Const-generic scalar body (SIZE-DIAL 1b) — GB byte-groups of 8 dims.
pub fn rq1_batch32_scalar_g<const GB: usize>(block: &[u8], qp: &[f32],
                                             sum_qp: f32, out: &mut [f32; 32],
                                             d: usize) {
    assert_eq!(block.len(), GB * 32, "block must be GB*32 bytes");
    let inv_sqrt_d = (d as f32).sqrt().recip(); // D = the engine's native d
    for lane in 0..32 {
        let mut set_sum = 0f32;
        // GB byte-groups of 8 dims: block[g*32+lane] = lane's row byte g
        for g in 0..GB {
            let byte = block[g * 32 + lane];
            for j in 0..8 {
                if (byte >> (7 - j)) & 1 == 1 {
                    set_sum += qp[g * 8 + j];
                }
            }
        }
        out[lane] = (2.0 * set_sum - sum_qp) * inv_sqrt_d;
    }
}

/// aarch64 NEON 1-bit batch-32: per byte-group g (48 total, 8 dims each),
/// per bit j (const shift; bit 7-j = dim 8g+j), widen the 0/1 byte mask to
/// f32 and FMA broadcast(qp[8g+j]) into 8 float32x4 accumulators (32 lanes).
/// vbslq_f32 selects per 32-bit lane on bit 31 — byte masks CANNOT be
/// reinterpreted across lane widths (the 2026-10-19 fidelity catch: a
/// u8x16-as-u32x4 reinterpret gave right answers only when all 16 bytes were
/// identical — rq1_fidelity now tests DISTINCT lanes).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn rq1_batch32_neon(block: &[u8; 1536], qp: &[f32], sum_qp: f32,
                               out: &mut [f32; 32]) {
    unsafe { rq1_batch32_neon_g::<48>(block, qp, sum_qp, out, RQ_DIM) }
}

/// Const-generic NEON body (SIZE-DIAL 1b) — same algorithm as the 48B
/// kernel, GB byte-groups per row (block = GB*32 bytes).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn rq1_batch32_neon_g<const GB: usize>(block: &[u8],
                                                  qp: &[f32], sum_qp: f32,
                                                  out: &mut [f32; 32],
                                                  d: usize) {
    assert_eq!(block.len(), GB * 32, "block must be GB*32 bytes");
    use std::arch::aarch64::*;
    let mut acc: [float32x4_t; 8] = [vdupq_n_f32(0.0); 8]; // 8 x 4 lanes = 32
    let one = vdupq_n_u8(1);
    for g in 0..GB { // GB byte-groups of 8 dims (48B 1-bit rows; 24/32/40 sub)
        let c0 = vld1q_u8(block.as_ptr().add(g * 32));      // lanes 0..16
        let c1 = vld1q_u8(block.as_ptr().add(g * 32 + 16)); // lanes 16..32
        // bit 7-j = dim 8g+j. Shifted arms (vshrq_n_u8 shift is COMPILE-time,
        // N>=1) and the shift-0 lsb arm (mask = c&1) — a runtime `if` would
        // still const-evaluate the <0> instantiation.
        macro_rules! bit_add {
            ($j:expr, $sh:expr) => {{
                let val = vdupq_n_f32(*qp.get_unchecked(g * 8 + $j));
                let s0 = vandq_u8(vshrq_n_u8::<$sh>(c0), one); // 0/1, lanes 0..16
                let s1 = vandq_u8(vshrq_n_u8::<$sh>(c1), one); // lanes 16..32
                let w0 = vmovl_u8(vget_low_u8(s0));  // u16x4: lanes 0..4
                let w1 = vmovl_u8(vget_high_u8(s0)); // lanes 8..12
                let w2 = vmovl_u8(vget_low_u8(s1));  // lanes 16..20
                let w3 = vmovl_u8(vget_high_u8(s1)); // lanes 24..28
                macro_rules! quad {
                    ($w:expr, $base:expr) => {{
                        let lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16($w)));
                        let hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16($w)));
                        acc[$base] = vmlaq_f32(acc[$base], lo, val);     // +0..4
                        acc[$base + 1] = vmlaq_f32(acc[$base + 1], hi, val); // +4..8
                    }};
                }
                quad!(w0, 0); quad!(w1, 2); quad!(w2, 4); quad!(w3, 6);
            }};
            ($j:expr) => {{
                let val = vdupq_n_f32(*qp.get_unchecked(g * 8 + $j));
                let s0 = vandq_u8(c0, one);
                let s1 = vandq_u8(c1, one);
                let w0 = vmovl_u8(vget_low_u8(s0));
                let w1 = vmovl_u8(vget_high_u8(s0));
                let w2 = vmovl_u8(vget_low_u8(s1));
                let w3 = vmovl_u8(vget_high_u8(s1));
                macro_rules! quad {
                    ($w:expr, $base:expr) => {{
                        let lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16($w)));
                        let hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16($w)));
                        acc[$base] = vmlaq_f32(acc[$base], lo, val);
                        acc[$base + 1] = vmlaq_f32(acc[$base + 1], hi, val);
                    }};
                }
                quad!(w0, 0); quad!(w1, 2); quad!(w2, 4); quad!(w3, 6);
            }};
        }
        bit_add!(0, 7); bit_add!(1, 6); bit_add!(2, 5); bit_add!(3, 4);
        bit_add!(4, 3); bit_add!(5, 2); bit_add!(6, 1); bit_add!(7);
    }
    // out = (2*set_sum - sum_qp) * inv_sqrt_d
    let inv = vdupq_n_f32((d as f32).sqrt().recip());
    let off = vdupq_n_f32(sum_qp * (d as f32).sqrt().recip());
    for k in 0..8 {
        let v = vsubq_f32(vmulq_f32(vaddq_f32(acc[k], acc[k]), inv), off);
        vst1q_f32(out.as_mut_ptr().add(k * 4), v);
    }
}

/// 1-bit batch-32 dispatcher: aarch64 NEON, other archs scalar (the scalar
/// body is arch-neutral Rust — compiled and runnable on x86_64 as-is; an
/// AVX-512VPOPCNTDQ arm is a possible later garnish, not built in D2).
#[inline(always)]
pub unsafe fn rq1_batch32(block: &[u8; 1536], qp: &[f32], sum_qp: f32, out: &mut [f32; 32]) {
    unsafe { rq1_batch32_g::<48>(block, qp, sum_qp, out, RQ_DIM) }
}

/// Const-generic 1-bit batch-32 arch dispatcher (SIZE-DIAL 1b).
#[inline(always)]
pub unsafe fn rq1_batch32_g<const GB: usize>(block: &[u8], qp: &[f32],
                                             sum_qp: f32, out: &mut [f32; 32],
                                             d: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe { rq1_batch32_neon_g::<GB>(block, qp, sum_qp, out, d) }
    #[cfg(not(target_arch = "aarch64"))]
    rq1_batch32_scalar_g::<GB>(block, qp, sum_qp, out, d)
}

/// SIZE-DIAL 1b (b27, 2026-10-20): width-dispatching 1-bit batch-32 kernel
/// over lane_bytes in {24,32,40,48} — the const-generic instantiations of
/// rq1_batch32_g. aarch64: NEON; x86_64/other: the arch-neutral scalar body
/// (compiles and runs, but per the CROSS-ARCH LAW the x86 path is
/// RUNS-UNTESTED until the CI lane exercises it — same class as the phase-1
/// 48B rq1 kernel; CI x86 hygiene is queued with those items).
pub unsafe fn rq1_batch32_disp(lane_bytes: usize, block: &[u8], qp: &[f32],
                               sum_qp: f32, out: &mut [f32; 32], d: usize) {
    match lane_bytes {
        48 => unsafe { rq1_batch32_g::<48>(block, qp, sum_qp, out, d) },
        40 => unsafe { rq1_batch32_g::<40>(block, qp, sum_qp, out, d) },
        32 => unsafe { rq1_batch32_g::<32>(block, qp, sum_qp, out, d) },
        24 => unsafe { rq1_batch32_g::<24>(block, qp, sum_qp, out, d) },
        16 => unsafe { rq1_batch32_g::<16>(block, qp, sum_qp, out, d) },
        g => panic!("rq1_batch32_disp: unsupported lane_bytes {g} (want 16/24/32/40/48)"),
    }
}

/// Rotation-matvec inner dot (slice length = RQ_DIM = 384). Non-x86_64:
/// the plain auto-vectorizing scalar loop (aarch64 codegen path UNCHANGED —
/// same expression as before block 8). x86_64: runtime-dispatched OnceLock
/// fn pointer — AVX-512F 16-wide FMA (4 accumulators x 16, stride 64,
/// 384 = 6x64 exact, block 8 contest-chip variant) -> AVX2+FMA (4 acc x 8,
/// stride 32, 384 = 12x32) -> scalar. Same float-reassociation class as the
/// rabitq_gate.rs dot384 dispatch (that one predates block 8 and already had
/// its AVX-512 arm; this is the prep() twin).
/// CROSS-ARCH LAW (block 8): the AVX-512 arm is COMPILE-validated only until
/// real 6230 silicon; the droplet run exercises the AVX2/scalar fallback arms.
#[inline(always)]
fn rq_matvec_dot(x: &[f32], q: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    unsafe { rq_fma_dot_x86(x, q) }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut s = 0f32;
        for t in 0..x.len() {
            s += x[t] * q[t];
        }
        s
    }
}

/// x86_64 runtime dispatch for rq_matvec_dot (avx512f -> avx2+fma -> scalar).
#[cfg(target_arch = "x86_64")]
fn rq_fma_dot_x86(x: &[f32], q: &[f32]) -> f32 {
    use std::sync::OnceLock;
    type DotFn = fn(&[f32], &[f32]) -> f32;
    static DOT: OnceLock<DotFn> = OnceLock::new();
    let f = *DOT.get_or_init(|| {
        // 4 accumulators x 16 floats, stride 64: exact coverage of 384 = 6x64
        // (same loop structure as the rabitq_gate.rs avx512 dot384 arm).
        #[target_feature(enable = "avx512f")]
        unsafe fn avx512(x: &[f32], q: &[f32]) -> f32 {
            use std::arch::x86_64::*;
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let mut j = 0usize;
            while j + 64 <= x.len() {
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(x.as_ptr().add(j)), _mm512_loadu_ps(q.as_ptr().add(j)), a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(x.as_ptr().add(j + 16)), _mm512_loadu_ps(q.as_ptr().add(j + 16)), a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(x.as_ptr().add(j + 32)), _mm512_loadu_ps(q.as_ptr().add(j + 32)), a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(x.as_ptr().add(j + 48)), _mm512_loadu_ps(q.as_ptr().add(j + 48)), a3);
                j += 64;
            }
            while j < x.len() {
                let mut tail = 0f32;
                for t in j..x.len() {
                    tail += x[t] * q[t];
                }
                let s = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
                return _mm512_reduce_add_ps(s) + tail;
            }
            let s = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
            _mm512_reduce_add_ps(s)
        }
        // 4 accumulators x 8 floats, stride 32: exact coverage of 384 = 12x32.
        #[target_feature(enable = "avx2", enable = "fma")]
        unsafe fn avx2(x: &[f32], q: &[f32]) -> f32 {
            use std::arch::x86_64::*;
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut j = 0usize;
            while j + 32 <= x.len() {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x.as_ptr().add(j)), _mm256_loadu_ps(q.as_ptr().add(j)), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x.as_ptr().add(j + 8)), _mm256_loadu_ps(q.as_ptr().add(j + 8)), a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x.as_ptr().add(j + 16)), _mm256_loadu_ps(q.as_ptr().add(j + 16)), a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x.as_ptr().add(j + 24)), _mm256_loadu_ps(q.as_ptr().add(j + 24)), a3);
                j += 32;
            }
            let s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
            let lo = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
            let sh = _mm_movehl_ps(lo, lo);
            let s2 = _mm_add_ps(lo, sh);
            let mut total = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehdup_ps(s2)));
            for t in j..x.len() {
                total += x[t] * q[t];
            }
            total
        }
        #[allow(clippy::needless_bool)] // readability of the detect ladder
        fn scalar(x: &[f32], q: &[f32]) -> f32 {
            let mut s = 0f32;
            for t in 0..x.len() {
                s += x[t] * q[t];
            }
            s
        }
        unsafe {
            // closures coerce to the safe fn pointer; the unsafe kernels stay
            // #[target_feature] (safe to call here: detection passed)
            if std::arch::is_x86_feature_detected!("avx512f") { |a: &[f32], b: &[f32]| unsafe { avx512(a, b) } }
            else if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") { |a: &[f32], b: &[f32]| unsafe { avx2(a, b) } }
            else { scalar }
        }
    });
    unsafe { f(x, q) }
}

/// YPT2/YPT1 transposed colocation store (spec §3): variable-block layout,
/// magic "YPT2" | u64 n | u64 reserved | u64 off[n+1] | off[n] x blk-size blocks.
/// YPT2 block = [96 groups][32 lanes] u8 (2-bit, 3072B); node i has
/// ceil(deg/32) blocks. BUILDER BLOCK 23 (D2): YPT1 = the 48B 1-bit variant
/// ([48 byte-groups][32 lanes], 1536B blocks, rq1_tcoloc.rs) — same off
/// table, block size carried in `blk`.
pub struct RqTcoloc {
    pub blocks: Vec<u8>,
    pub off: Vec<u64>,
    pub n: usize,
    /// block payload bytes: 3072 (YPT2, 2-bit) or 1536 (YPT1, 1-bit)
    pub blk: usize,
}

impl RqTcoloc {
    pub fn load(path: &str) -> std::io::Result<Self> {
        use std::io::Read;
        let mut f = std::fs::File::open(path)?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic)?;
        let blk = match &magic {
            b"YPT2" => 3072usize,
            b"YPT1" => 1536usize, // D2: 48B 1-bit rows, 6 groups x 32 lanes
            _ => return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("bad magic ({})", String::from_utf8_lossy(&magic)))),
        };
        let mut b8 = [0u8; 8];
        f.read_exact(&mut b8)?;
        let n = u64::from_le_bytes(b8) as usize;
        f.read_exact(&mut b8)?; // reserved
        let mut off = Vec::with_capacity(n + 1);
        for _ in 0..=n {
            f.read_exact(&mut b8)?;
            off.push(u64::from_le_bytes(b8));
        }
        let mut blocks = Vec::new();
        f.read_to_end(&mut blocks)?;
        if off.len() != n + 1 || off[n] as usize * blk != blocks.len() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("{} size mismatch: off[{}]={} blocks={}",
                    String::from_utf8_lossy(&magic), n, off[n], blocks.len())));
        }
        Ok(RqTcoloc { blocks, off, n, blk })
    }
}

/// BUILDER BLOCK 9 (YPT3): fused per-node records — the layer-0 CSR edge
/// slice AND the node's tcoloc block(s) live in ONE 128B-aligned record, so
/// the walk makes ONE random DRAM access per pop instead of two serially
/// dependent ones (the quiet-profile mechanism: CSR slice fetch 'preamble'
/// + YPT2 block fetch 'eval incl block loop').
/// DESIGN CORRECTION 2026-10-17 (council debug + b9_ab.log): records are
/// RAM-RESIDENT (fs::read). The file-backed mmap variant measured 10x SLOWER
/// — the walk touches each record ~once per run, so every pop paid a
/// synchronous ~110us page-in; clean MAP_PRIVATE file pages are the kernel's
/// first purge victims, while an anonymous Vec survives because reclaiming
/// it costs swap/compress. "Never read into RAM" was precisely "never cached".
pub struct RqYpt3 {
    map: Vec<u8>,
    /// n+1 absolute byte offsets (prefix); record i spans off[i]..off[i+1]
    off: Vec<u64>,
    pub n: usize,
    /// MOAT M2: record format version. 1 = BUILDER BLOCK 9 layout (builder
    /// rq2_ypt3: back-to-back 3072B blocks). 2 = MOAT M2 fused layout
    /// (builder rq2_ypt5: 3328B block units = 3072B codes + 256B lane
    /// metadata; see lane_meta()). 3 = SIZE-DIAL (builder rq2_ypt6,
    /// b27 2026-10-20): same fused unit shape at any lane width —
    /// 48B (1-bit), 64B (2-bit x 256 dims) or 96B (2-bit); lane_bytes is
    /// carried in the header's second u32 (the v2 "reserved" slot).
    /// Phase 1b adds 24/32/40B sub-1-bit lanes (dim-subsampled 1-bit codes).
    pub version: u32,
    /// SIZE-DIAL: code row bytes per lane (24/32/40/48/64/96). v2 files
    /// imply 96.
    pub lane_bytes: usize,
}

impl RqYpt3 {
    pub fn load(path: &str) -> std::io::Result<Self> {
        let map = std::fs::read(path)?; // RAM-resident, NOT mmap — see struct doc
        if map.len() < 20 || &map[0..4] != b"YPT3" {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad magic (YPT3)"));
        }
        // MOAT M2: versioned header. v2 = "YPT3" | u32 version=2 | u32
        // reserved | u64 n | u64 total | off[n+1] (records at
        // align128(28 + 8(n+1))). v1 files (builder rq2_ypt3) have u64 n
        // directly after the magic, so their n-low-bits occupy the version
        // slot: any value other than 2 or 3 is parsed as the LEGACY v1
        // layout and validated exactly as before (a v1 file whose n-low-bits
        // collide with 2/3 fails the size/off-table checks loudly, same wart
        // class as the original v2 gate).
        let version = u32::from_le_bytes(map[4..8].try_into().unwrap());
        let hdr_end: u64 = if version == 2 || version == 3 { 28 } else { 20 };
        if (map.len() as u64) < hdr_end {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("YPT3 header truncated: version={version} len={}", map.len())));
        }
        // SIZE-DIAL v3: lane_bytes lives in the v2 "reserved" slot.
        // 48/64/96 = phase-1 widths; 24/32/40 = phase-1b sub-1-bit lanes
        // (dim-subsampled 1-bit codes, rq1_sub_rank at the gate).
        let lane_bytes = if version == 3 {
            let lb = u32::from_le_bytes(map[8..12].try_into().unwrap()) as usize;
            if ![24usize, 32, 40, 48, 64, 96].contains(&lb) {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                    format!("YPT3 v3 bad lane_bytes {lb} (want 24/32/40/48/64/96)")));
            }
            lb
        } else {
            96
        };
        let n = u64::from_le_bytes(map[(hdr_end - 16) as usize..(hdr_end - 8) as usize]
            .try_into().unwrap()) as usize;
        let total = u64::from_le_bytes(map[(hdr_end - 8) as usize..hdr_end as usize]
            .try_into().unwrap());
        let off_end = hdr_end + 8 * (n as u64 + 1);
        if total as usize != map.len() || off_end > total {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("YPT3 size mismatch: version={version} header total={total} file={}",
                    map.len())));
        }
        let mut off = Vec::with_capacity(n + 1);
        for i in 0..=n {
            let s = hdr_end as usize + 8 * i;
            off.push(u64::from_le_bytes(map[s..s + 8].try_into().unwrap()));
        }
        if off[0] % 128 != 0 || off[0] < off_end || off[n] != total {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("YPT3 off table corrupt: off[0]={} off[n]={} total={total}", off[0], off[n])));
        }
        let version = if version == 2 { 2 } else if version == 3 { 3 } else { 1 };
        Ok(RqYpt3 { map, off, n, version, lane_bytes })
    }

    #[inline(always)]
    fn deg(&self, i: usize) -> usize {
        let base = self.off[i] as usize;
        u32::from_le_bytes(self.map[base..base + 4].try_into().unwrap()) as usize
    }

    /// The node's layer-0 edge slice (deg x u32, stored inside the record).
    #[inline(always)]
    pub fn edges(&self, i: usize) -> &[u32] {
        let base = self.off[i] as usize;
        let deg = self.deg(i);
        // SAFETY: the builder guarantees 8 + deg*4 (+pad) record bytes from
        // off[i]; record starts are 128B-aligned so +8 keeps u32 alignment.
        unsafe {
            std::slice::from_raw_parts(self.map.as_ptr().add(base + 8) as *const u32, deg)
        }
    }

    #[inline(always)]
    pub fn nblocks(&self, i: usize) -> usize {
        self.deg(i).div_ceil(32)
    }

    /// Block unit stride in bytes: v1 = back-to-back 3072B code blocks (no
    /// metadata); v2/v3 = lane_bytes*32 codes + 256B lane metadata.
    #[inline(always)]
    pub fn unit_stride(&self) -> usize {
        if self.version == 1 { 3072 } else { self.lane_bytes * 32 + 256 }
    }

    /// Block b of node i — [96][32] transposed lanes, byte-identical to the
    /// YPT2 block for this node (builder-verified per lane).
    /// MOAT M2: v2 records stride their block units by 3328B (3072B codes +
    /// 256B lane metadata); v1 records use back-to-back 3072B blocks.
    /// 3072B view — valid for v1/v2 and v3-96B records only (the 2-bit walk
    /// arm); v3 48B/64B records go through block_raw + the width dispatcher.
    #[inline(always)]
    pub fn block(&self, i: usize, b: usize) -> &[u8; 3072] {
        assert!(self.lane_bytes == 96, "block() is the 3072B view; lane_bytes={}",
            self.lane_bytes);
        let base = self.off[i] as usize;
        let deg = self.deg(i);
        let blk0 = base + (8 + deg * 4).div_ceil(128) * 128 + b * self.unit_stride();
        // SAFETY: the builder guarantees ceil(deg/32) block units of `stride`
        // bytes from blk0, each holding a full 3072B code block at its head.
        unsafe { &*(self.map.as_ptr().add(blk0) as *const [u8; 3072]) }
    }

    /// SIZE-DIAL: raw code-block view of block b of node i — lane_bytes*32
    /// bytes of [lane_bytes groups][32 lanes] transposed codes. SAFETY: same
    /// builder guarantee as block(), at the record's own lane width.
    #[inline(always)]
    pub fn block_raw(&self, i: usize, b: usize) -> &[u8] {
        let base = self.off[i] as usize;
        let deg = self.deg(i);
        let blk0 = base + (8 + deg * 4).div_ceil(128) * 128 + b * self.unit_stride();
        // SAFETY: builder guarantees ceil(deg/32) units of unit_stride() from
        // blk0; the code block occupies the first lane_bytes*32 bytes.
        unsafe {
            std::slice::from_raw_parts(self.map.as_ptr().add(blk0), self.lane_bytes * 32)
        }
    }

    /// MOAT M2 (v2 records only): the 256B lane-metadata unit of block b of
    /// node i — 32 x [f32 nr2, f32 k_inv], one entry per lane (pad lanes
    /// duplicate lane 0's neighbor, the v1 pad convention). The values are
    /// verbatim copies produced by the EXACT engine expressions
    /// (nr2 = nr*nr, k_inv = 2.0*nr/sv — rabitq.rs from_files_2bit); pass B
    /// substitutes these for the nr2/k_inv array reads, which is bit-
    /// identical by construction. Panics (via index math) on v1 files if
    /// miscalled — the walk only touches this when version >= 2.
    #[inline(always)]
    pub fn lane_meta(&self, i: usize, b: usize) -> &[[f32; 2]; 32] {
        let base = self.off[i] as usize;
        let deg = self.deg(i);
        let blk0 = base + (8 + deg * 4).div_ceil(128) * 128;
        // SAFETY: the v2/v3 builder guarantees ceil(deg/32) block units of
        // unit_stride() (= lane_bytes*32 + 256) from blk0; blk0 is 128B-
        // aligned and the unit stride is a multiple of 128 at every width
        // (24B: 1024 = 8x128, 32B: 1280 = 10x128, 40B: 1536 = 12x128,
        // 48B: 1792 = 14x128, 64B: 2304 = 18x128, 96B: 3328 = 26x128), so
        // the unit metadata is 128B-aligned and the f32 pairs are 8B-aligned
        // within it.
        unsafe { &*(self.map.as_ptr().add(blk0 + b * self.unit_stride()
            + self.lane_bytes * 32) as *const [[f32; 2]; 32]) }
    }
}

/// LIGHTFOOT (b27, 2026-10-20 — REGISTRY_LIGHTFOOT_20261020): the flat
/// ~500MB walk index. Fixed-stride edge array N x K u32 (K=64, -1 padded)
/// over the SAME layer-0 graph the champion v2 fused records carry;
/// candidate codes are gathered per-lane from the standalone [N,96] codes
/// array instead of per-node transposed blocks. File layout (all LE):
///   [0..4]   b"LFED" magic
///   [4..8]   u32 version (=1)
///   [8..16]  u64 n
///   [16..20] u32 k (row stride in u32s; 64)
///   [20..24] u32 row_bytes (=4*k; the walked edge row is 256B)
///   [24..32] u64 deg_total (sum of degs)
///   [32..40] u64 FNV-1a of the concatenated edge stream (canonical node
///            order, CSR edge order — the builder's before==after tripwire)
///   [40..64] reserved (zero)
///   [64..]   n rows x k u32; row i = node i's layer-0 edges then u32::MAX
///            pad. The array starts 64B-aligned; mmap consumers that want
///            2MB THP alignment map at a 2MB-aligned base and offset by 64
///            (MADV_HUGEPAGE path ready — the walk itself is RAM-resident
///            here, same class as RqYpt3::load).
/// GLASSFOOT G1 (gf_a, 2026-10-21): the flat 64B-stride walk-code array
/// (REGISTRY_GLASSFOOT_20261021 L1/M4 — 32B 2-bit payload + 32B zero pad,
/// one whole cache line per vertex). Content-wise IDENTICAL to the packed
/// `codes` rows it shadows (load-time tripwire enforces row equality); only
/// the row addressing differs. Default None = the packed layout,
/// bit-identical off.
pub struct GfFlat {
    pub codes: Vec<u8>,
    pub stride: usize,
}

pub struct LfEdges {
    map: Vec<u8>,
    pub n: usize,
    pub k: usize,
    deg_total: u64,
    fnv: u64,
}

impl LfEdges {
    pub const HDR: usize = 64;

    pub fn load(path: &str) -> std::io::Result<Self> {
        let map = std::fs::read(path)?;
        if map.len() < Self::HDR || &map[0..4] != b"LFED" {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                "bad magic (LFED)"));
        }
        let version = u32::from_le_bytes(map[4..8].try_into().unwrap());
        if version != 1 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("LFED version {version} != 1")));
        }
        let n = u64::from_le_bytes(map[8..16].try_into().unwrap()) as usize;
        let k = u32::from_le_bytes(map[16..20].try_into().unwrap()) as usize;
        let row_bytes = u32::from_le_bytes(map[20..24].try_into().unwrap()) as usize;
        let deg_total = u64::from_le_bytes(map[24..32].try_into().unwrap());
        let fnv = u64::from_le_bytes(map[32..40].try_into().unwrap());
        if row_bytes != 4 * k || k == 0 || k > 256 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("LFED bad k/row_bytes: k={k} row_bytes={row_bytes}")));
        }
        let want = Self::HDR + n * k * 4;
        if map.len() != want {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("LFED size mismatch: header+array={want} file={}", map.len())));
        }
        // Load-time tripwire (same class as set_ypt3's sampled CSR check):
        // recompute the FNV over the concatenated non-pad edge stream and the
        // deg total; a builder-side corruption (or a truncated pad run) fails
        // LOUD here, before any walk.
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |b: u8| { h ^= b as u64; h = h.wrapping_mul(0x0000_0100_0000_01b3); };
        let mut dtot = 0u64;
        for i in 0..n {
            let base = Self::HDR + i * k * 4;
            let row: &[u32] = unsafe {
                std::slice::from_raw_parts(map.as_ptr().add(base) as *const u32, k)
            };
            let d = match row.iter().position(|&e| e == u32::MAX) {
                Some(p) => p,
                None => k,
            };
            if row[d..].iter().any(|&e| e != u32::MAX) {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                    format!("LFED row {i}: non-contiguous pad (interior u32::MAX gap)")));
            }
            for &e in &row[..d] {
                dtot += 1;
                for b in e.to_le_bytes() { mix(b); }
            }
        }
        if dtot != deg_total || h != fnv {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("LFED tripwire FAIL: deg_total {dtot}!={deg_total} fnv {h:016x}!={fnv:016x}")));
        }
        Ok(LfEdges { map, n, k, deg_total, fnv })
    }

    /// GF_PF lever 2 (THP deployment): byte range of the flat edge array
    /// for MADV_HUGEPAGE. The array is one anonymous Vec (RAM-resident by
    /// design — see the struct doc); madvise needs no alignment, the kernel
    /// aligns inward at PMD boundaries.
    pub fn thp_range(&self) -> (*const u8, usize) {
        (self.map.as_ptr(), self.map.len())
    }

    /// Row i (fixed k u32s, -1 padded).
    #[inline(always)]
    pub fn row(&self, i: usize) -> &[u32] {
        let base = Self::HDR + i * self.k * 4;
        // SAFETY: load() validated map.len() == HDR + n*k*4.
        unsafe { std::slice::from_raw_parts(self.map.as_ptr().add(base) as *const u32, self.k) }
    }

    /// The node's layer-0 edge slice (deg = first pad index; the builder
    /// guarantees contiguous padding, load() enforces it).
    #[inline(always)]
    pub fn edges(&self, i: usize) -> &[u32] {
        let r = self.row(i);
        let d = r.iter().position(|&e| e == u32::MAX).unwrap_or(self.k);
        &r[..d]
    }
}

/// STEP 4 RaBitQ engine: 48B codes x m rotations + per-vector factors (sv, nr) + P.
/// Codes/sv/P are rotation-major ([m,N,48] / [N,m] / [m,D,D], pack_rabitq.py).
pub struct Rabitq {
    nodes: Vec<RqNode>,
    m: usize,
    /// NATIVEd (b27): the native rotated dimension, resolved from P.f32 at
    /// load (was the RQ_DIM=384 const). All estimator 1/sqrt(D) factors and
    /// payload row strides use this. d=384 reproduces the legacy numbers
    /// bit-identically.
    d: usize,
    /// m * n * 48 bytes, rotation-major; bit=1 <=> rotated coord >= 0
    codes: Vec<u8>,
    /// [N, m] — s_v = <xbar,o_unit> per vector per rotation
    sv: Vec<f32>,
    nr: Vec<f32>,
    nr2: Vec<f32>,
    /// rotation-major [m, D, D]; engine convention q'_j = P_j @ q_unit
    p_mat: Vec<f32>,
    csr: Vec<LayerCsr>,
    enter_point: Option<usize>,
    ef_search: usize,
    /// SCOUT-DEBUG ONLY (YP_F32_WALK=1): exact f32 L2 keys — the graph-delivery
    /// control. Never a shipping path.
    exact: Option<Vec<f32>>,
    exact_x2: Vec<f32>,
    /// Optimistic-beam slack (UCB-style): candidates are explored by
    /// key - LAMBDA*spread (uncertain candidates survive), results are ranked
    /// by the honest mean key. YP_LAMBDA env, default 0. Spread = the m
    /// rotations' estimator range — already computed, zero storage.
    lambda: f32,
    /// per-candidate rank key cache slot (set by keys(), consumed by search_layer)
    last_rank: std::cell::Cell<f32>,
    /// multi-bit mode (ExRaBitQ-class): Some(levels) -> 96B rows for 4 levels
    /// (2-bit), 192B rows for 16 levels (4-bit)
    levels: Option<Vec<f32>>,
    /// per-vector bound factor r_v/s_v denominator piece: r_v (derive eps = eps0*r_v/sv)
    rv: Option<Vec<f32>>,
    /// SIZE-DIAL 1b (b27): dim-subsample ranking for sub-48B 1-bit lanes —
    /// rank[d] = the ORIGINAL rotated dim stored at packed position d
    /// (d in 0..row_bytes*8; the top-variance dims of the fixed rotation P,
    /// emitted by pack_rabitq1_sub.py). None = full-width 48B, the
    /// bit-identical legacy path. 1-bit m==1 only.
    sub_rank: Option<Vec<u32>>,
    /// Layer-1 YPT2 transposed coloc (spec §3); None = scalar walk (bit-identical)
    tcoloc: Option<RqTcoloc>,
    /// BUILDER BLOCK 9: fused per-node records (edges + tcoloc blocks in one
    /// mmap-backed record). When Some, the layer-0 walk reads edges AND
    /// blocks from the record; None = the current two-file path (default,
    /// bit-identical fallback).
    ypt3: Option<RqYpt3>,
    /// LIGHTFOOT (b27): flat N x K u32 edge array (env YP_LIGHTFOOT). When
    /// Some, the layer-0 walk reads edges from the flat array and scores
    /// candidates by GATHERING their 96B code rows from `codes` (see
    /// rq2_gather8) — the small-index alternative to the fused v2 records.
    /// The gate attaches this INSTEAD of ypt3 (the two never coexist).
    lightfoot: Option<LfEdges>,
    /// GLASSFOOT (gf_a, Stage A G1): flat 64B-stride walk-code array
    /// (M4 line invariant; see GfFlat). None = packed layout, bit-identical.
    /// Set ONLY by the gate with YP_GF_FLAT=1 AND YP_LIGHTFOOT attached —
    /// the gf gather arm requires the Lightfoot flat-edge walk.
    gf_flat: Option<GfFlat>,
    /// GF_P2 (2026-10-24): per-vertex code COLOCATION — one 64B-aligned row
    /// carries the node's edges AND its 64B M4 walk-code line (see gf_p2::
    /// GfP2Coloc). None = the incumbent two-array path (lightfoot + gf_flat /
    /// packed), BIT-IDENTICAL OFF. Env-gated YP_P2_COLOC; the row IS the unit
    /// (no sidecar code array). The mechanism is page/TLB consolidation, not a
    /// byte/line reduction — see ledger 2026-10-24 ~14:2x pre-reg.
    gf_p2_coloc: Option<crate::gf_p2::GfP2Coloc>,
    /// GLASSFOOT G3 (gf_c, Stage C G3 — THE HINGE, REGISTRY_GLASSFOOT_20261021
    /// §3 L2): pop-time neighbor-code prefetch lead, glass M1/SearchImpl2
    /// pattern on the flat chassis. 0 = OFF = default = zero new code paths
    /// (bit-identical). po > 0: during popped node u's STAGED edge scan, the
    /// 64B code line of u's neighbor po staged-lanes ahead is prefetched
    /// (aarch64 prfm; x86_64 _mm_prefetch compiled behind cfg — RUNS-UNTESTED
    /// until CI per the cross-arch law). Fixed-width flat codes: no off[]
    /// indirection per issue (REPLICA R1 cause (a) designed out); every
    /// staged lane is scored THIS pop (~100% consumption — R1 cause (b)
    /// designed out). Prefetch is side-effect-free: answers at every po are
    /// bit-identical (YP_DUMP_RES FNV is the arbiter). AtomicUsize (not
    /// Cell) so the field never alters the engine's auto-trait shape; the
    /// gate's load-time autotune (glass Optimize() pattern — copy the
    /// TUNING, not the constant) stores it between query batches, Relaxed.
    gf_po: std::sync::atomic::AtomicUsize,
    /// CODEC DUEL 1.5b (b27): PQ4-ADC mode (REGISTRY_CODEC_20261020 arm B).
    /// Some = the 48B code rows in `codes` are PQ nibble packs scored by
    /// pq_gather8 against a per-query LUT (see RqPq). None = RaBitQ (all
    /// existing paths bit-identical).
    pq: Option<RqPq>,
    /// Layer-1: k[i] = 2*nr[i]/sv[i], precomputed once per vector at load
    /// (spec §2 — replaces the per-candidate sv division with one FMA per edge)
    k_inv: Vec<f32>,
    /// P40 (block 7): v5 per-edge quantized exact L2^2 d(u,v) bytes
    /// (NGT-qg edge-bound pruning). Empty unless a v5 graph was loaded.
    /// edge_q_lut[b] = sqrt(b*scale + scale) = guaranteed UPPER bound of
    /// sqrt(d(u,v)) for byte b (float_hnsw save_v5/load layout, verbatim).
    edge_q: Vec<Vec<u8>>,
    edge_q_scale: f32,
    edge_q_lut: Vec<f32>,
    /// MX1b: per-node max layer-0 edge length (the certificate's qlut_max).
    /// Filled at load_ypfl ONLY when YP_EARLY_STOP is set: from the v5
    /// edge-q LUT when present, else from the v3/v4 cached per-edge f32
    /// dists (LOUD banner names the source). Empty = certificate unarmable.
    estop_emax: Vec<f32>,
    /// SUNBIRD CCL (gf_sb, 2026-10-22): v6 certified-construction trailer
    /// (layer 0). role[i] = 0 normal edge / 1..3 certified escape ring;
    /// slack[i] = quantized bound_margin (slack_scale key-units/byte, 0 =
    /// normal). Empty unless a v6 file was loaded. No walk path reads these
    /// yet — the certified-path kernel substrate (Stage 2).
    edge_role: Vec<u8>,
    edge_slack: Vec<u8>,
    edge_slack_scale: f32,
}

/// P40 (block 7): the same est-error slack the layer-2 band certifier uses,
/// applied to the popped node's walk key before the triangle-bound test.
/// |est_cos - cos| <= eps0 * r_v/s_v (calibrated, rabitq2_recipe.json);
/// key units: eps = PRUNE_M * eps0 * (rv/sv) * 2*nr*nr_q.
const PRUNE_EPS0: f32 = 0.25;

fn prune_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("YP_PRUNE").map(|v| v == "1").unwrap_or(false))
}

/// Results-floor before the prune may fire (protects early exploration).
fn prune_floor() -> usize {
    static F: OnceLock<usize> = OnceLock::new();
    *F.get_or_init(|| std::env::var("YP_PRUNE_FLOOR").ok().and_then(|v| v.parse().ok()).unwrap_or(100))
}

/// Safety multiplier on the calibrated eps0 bound (gate default YP_BAND_M=0.22).
fn prune_m() -> f32 {
    static M: OnceLock<f32> = OnceLock::new();
    *M.get_or_init(|| std::env::var("YP_PRUNE_M").ok().and_then(|v| v.parse().ok()).unwrap_or(0.22))
}

/// BUILDER BLOCK 15 (YPT4 screen probe fallout, 2026-10-18): VISITED-AWARE
/// BLOCK SKIP. The certified prefix-header screen was measured DEAD before any
/// repack (probe 09a58842 + scripts/b15_screen.py): (1) YPT2 blocks are
/// group-major, so per-lane fetch reduction is architecturally impossible (a
/// survivor lane's 96B straddle all 24 128B lines); (2) at the ef2048
/// operating point the walk lives in the ADMIT-ALL regime — an exact replay
/// shows 99.7% of fresh lanes are admitted (results.len() median 1136/2048),
/// so a threshold-certified screen would wrongly skip ~90% of evals (recall
/// collapse). The one surviving demand reduction: blocks where EVERY lane
/// fails the visited gate (measured 4.08% of blocks) — their 3KB body is
/// fetched and scored today for dots that pass 1 discards. Skipping them is
/// BIT-IDENTICAL BY CONSTRUCTION (visited lanes are never re-marked, never
/// admitted; dots unused; prune/EDGE_HOPS accounting preserved in pass A).
/// YP_VSKIP=1 arms; default off. The ARMED banner at the first skipped block
/// makes an unarmed mechanism unable to pass a guard silently.
fn vskip_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("YP_VSKIP").map(|v| v == "1").unwrap_or(false))
}

pub static VSKIP_BLOCKS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// LEADERS-REPLICA R1 (REGISTRY_REPLICA_20261020, 2026-10-20): replicate the
/// glass leader mechanics on our chassis — M2 flat sorted pool + M1
/// admission-triggered, long-lead record prefetch (same-thread, NOT the
/// CLASS burner threads). All runtime-env gated, default OFF, zero effect
/// on the walk (prefetch is side-effect-free; the pool is a bit-identical
/// replacement — the FNV guard is the arbiter).
///   YP_REPLICA=1   arm the flat pool (replaces MinHeap4 for the candidates
///                  queue). Default unset = original MinHeap4 path, untouched.
///   YP_PF_PO       prefetch lead: issue the record prefetch for a candidate
///                  PO ADMISSIONS after its admission (glass po semantics —
///                  how far ahead of demand the prefetch stays, in admission
///                  units). 0 (default) = prefetch issue disabled (pool-only
///                  arm). Grid: {4,8,16,32}. Clamped to 60 (fifo depth).
///   YP_PF_PL       lines per prefetch step, from the v2 record base
///                  off[v] (+64B steps). Grid: {1,2,4}, default 1.
/// M4 deviation (documented per registry): glass rows are fixed-width so
/// prefetch addresses need no indirection; our v2 records are VARIABLE-
/// LENGTH, so each issue costs one u64 load from the ~7-11MB off[] table.
/// That load is the known deviation — the fixed-width ideal is unattainable
/// without an M4 repack (R2+ scope).
fn replica_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("YP_REPLICA").map(|v| v == "1").unwrap_or(false))
}

fn pf_po() -> usize {
    static P: OnceLock<usize> = OnceLock::new();
    *P.get_or_init(|| std::env::var("YP_PF_PO").ok().and_then(|v| v.parse().ok())
        .unwrap_or(0).min(60))
}

fn pf_pl() -> usize {
    static P: OnceLock<usize> = OnceLock::new();
    *P.get_or_init(|| std::env::var("YP_PF_PL").ok().and_then(|v| v.parse().ok())
        .unwrap_or(1).clamp(1, 4))
}

/// DUAL-POP (REGISTRY_DUALPOP_20261020, b27 2026-10-20): committed parallel
/// demand inside the walk step — the last unmeasured cell of the fetch class.
/// Per step the walk pops the top-W heap entries (W = YP_DUALPOP in {2,4};
/// unset/1 = OFF = the original sequential step), issues ALL W record loads
/// up front (plain sequential demand loads — the CPU's MLP overlaps them; NO
/// explicit prefetch, NO threads, NO hints), then expands the popped nodes IN
/// POP ORDER with heap/pool mutations applied in that same order. The pop set
/// is frozen at step start: an expansion that admits a candidate better than
/// a not-yet-expanded pop does NOT change the pop set — exactly the
/// sequential walk's guarantee. Only fetch TIMING differs; pop sequence,
/// heap evolution, and results must be bit-identical (the YP_DUMP_RES FNV
/// per-query guard + pops/edge_evals counter equality).
fn dualpop_width() -> usize {
    static W: OnceLock<usize> = OnceLock::new();
    *W.get_or_init(|| std::env::var("YP_DUALPOP").ok().and_then(|v| v.parse().ok())
        .unwrap_or(1).clamp(1, 4))
}

/// DUAL-POP GUARD DIAGNOSTIC ONLY (not a shipped arm): YP_DUALPOP_PUSHBACK=1
/// pops the top-W at step start, expands ONLY the first, and pushes the rest
/// back onto the candidates heap in pop order — so they compete with new
/// admissions exactly as the sequential walk's next pops do. This is the
/// sequential walk's semantics with the step's pops batched, and must be
/// BIT-IDENTICAL to OFF. It isolates the frozen-runner-up as the sole source
/// of any OFF!=W guard mismatch (plumbing proof for the pop loop, labeled
/// breaks, and the demand-load preamble).
fn dualpop_pushback() -> bool {
    static P: OnceLock<bool> = OnceLock::new();
    *P.get_or_init(|| std::env::var("YP_DUALPOP_PUSHBACK").map(|v| v == "1").unwrap_or(false))
}

/// R1 telemetry: prefetched records / cache lines issued (per issue, not
/// per admission — a po-delayed issue fires once per admitted candidate).
pub static PF_RECORDS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub static PF_LINES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// GLASSFOOT G3 (gf_c, Stage C G3): edge-row prefetch on candidates-heap
/// INSERT (glass graph_po mechanism; graph_searcher.hpp:44). YP_GF_PFGRAPH=1
/// arms it; default OFF = zero new code paths. When armed, every node
/// admitted to the candidates queue gets its Lightfoot edge-row HEAD LINE
/// prefetched (the row is a fixed k u32 = k*4 bytes; the k64 testbed row is
/// 256B = 4 x 64B lines — only the head line is prefetched because the
/// pass-A edge scan starts there and the tail lines are demand-fetched as
/// the scan proceeds; issuing all 4 lines per admission would quadruple a
/// mostly-wasted issue stream). CONSUMPTION CAVEAT (measured, R1-shaped):
/// at our ef the admission:pops ratio is ~18:1, so most edge-row prefetches
/// target never-popped nodes — unlike glass's ~0.66 ratio (26.6 deg over
/// ~40 pops). The paired G3 gate measures the net effect honestly; the
/// nograph attribution arm isolates (b) code prefetch from this (c).
fn pfgraph_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("YP_GF_PFGRAPH").map(|v| v == "1").unwrap_or(false))
}

/// GLASSFOOT G3 (gf_c): 64B-aligned per-block edge staging scratch — the
/// SearchImpl2 staging pattern adapted to this chassis (which chunks the
/// popped node's edge row by 32 lanes with vskip, so staging happens per
/// non-skipped block). One 128B unit holds a full block's live neighbor
/// ids in id order; the gather's id stream then reads sequential L1 bytes
/// instead of re-walking the edge row interleaved with random code gathers.
#[repr(align(64))]
struct GfEdgeBuf([u32; 32]);
static VSKIP_BANNER: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// One-shot loud-warning latch: YP_PRUNE=1 without a usable edge-q section
/// (not a v5 graph, or 1-bit mode without rv) would silently no-op.
static PRUNE_WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline(always)]
fn prune_warn(msg: &str) {
    if !PRUNE_WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!("[YP_PRUNE] WARNING: {msg} — pruning DISABLED");
    }
}

/// MOAT MX1b (BUILDER BLOCK 27b, 2026-10-20): certified 1-hop admissible-
/// closure EARLY STOP (pre-registered ~/yp_ann/REGISTRY_MOAT_20261020.md,
/// MX1b). DEFAULT-BUILD code (no prof dependency — candidate engine path),
/// runtime-gated on YP_EARLY_STOP=<margin> (margin m, gate sweep {0, 1e-3});
/// unset ⇒ arm() returns None ⇒ the walk is bit-identical to the current
/// engine by construction (cert is None; no site executes).
///
/// STOP CONDITION (checked after a pop's admissions, before the next
/// expansion; council-reviewed formula): for EVERY frontier (candidates
/// heap) node u, with cd_u = u's heap key (est-key basis, minimizing walk),
///   lb(u) = (max(0, sqrt(max(0, cd_u - eps_u)) - emax_u))^2 - nr_q^2
///   eps_u = PRUNE_M*PRUNE_EPS0*rv[u]*k_inv[u]*nr_q   (the P40 / theory-r_v
///           two-sided est-error bound already in the engine)
///   emax_u = max edge length d(u,.) over u's layer-0 edges (the design's
///           qlut_max(u); from the v5 edge-q LUT when present, else computed
///           at load from the v3 cached per-edge f32 dists — LOUD banner)
/// if min_u lb(u) >= K100_running + m, where K100_running = the current
/// 100th-best admitted rank key (incremental 100-deep max-heap), STOP and
/// return the band as-is.
///
/// SOUNDNESS PROOF (certificate class: CONDITIONAL-EMPIRICAL — assumptions
/// A1/A2 stated, unverifiable in-code; the per-query RESDUMP FNV equality
/// gate is the arbiter):
///  P1 (frontier coverage). With edge pruning OFF (this gate: YP_PRUNE
///     unset), every visited node is pushed to `candidates` when first
///     marked and expanded at pop time; the only ever-unexpanded pop is the
///     terminal break, which the certificate replaces. Therefore any
///     unvisited v has a visited neighbor u that is either already expanded
///     (v would have been pushed ⇒ visited — contradiction) or still in the
///     `candidates` heap: every unvisited node is within 1 hop of the
///     frontier. (If YP_PRUNE were on, P40-pruned unvisited nodes would
///     break this — arm() refuses to fire then is not possible to detect per
///     node, so the gate simply runs pruning off; stated here.)
///  P2 (1-hop lower bound). For frontier u and its unvisited neighbor v:
///     exact_v = ||q-v||^2 - nr_q^2
///            >= (max(0, ||q-u|| - d(u,v)))^2 - nr_q^2          [triangle
///     inequality on the EXACT metric — A1]
///            >= (max(0, sqrt(cd_u + nr_q^2 - eps_u) - emax_u))^2 - nr_q^2
///     (||q-u||^2 >= cd_u + nr_q^2 - eps_u from the two-sided est bound —
///     A2; d(u,v) <= emax_u by construction). The implementation's
///     sqrt(max(0, cd_u - eps_u)) <= sqrt(cd_u + nr_q^2 - eps_u) makes the
///     implemented lb(u) CONSERVATIVE whenever the outer max(0, .) clamps a
///     negative t (the design's literal square-of-a-negative is provably
///     unsound — t=-5, true t=+1 inflates the bound; the max(0,.) clamp is
///     the sound reading and matches P40's own `tt > 0` guard).
///  P3 (fire ⇒ est-top-100 final). If min_u lb(u) >= K100_running + m, then
///     every unvisited v has exact_v >= K100_running + m: no unvisited node
///     can enter the est top-100, so the band's current top-100 is final and
///     STOP returns results as-is.
///  A1: triangle inequality for exact L2 in payload space (true for L2;
///     stated, not checked in-code).
///  A2: |est key - exact key| <= eps pointwise — the calibrated PRUNE_EPS0
///     bound the layer-2 band certifier already banks on.
///  GAP (marked UNSOUND-in-theory; the FNV gate is the arbiter): P3 bounds
///     exact_v, but the walk ADMITS by rank key rk_v >= exact_v - eps_v with
///     eps_v unknown for unvisited v; the pre-registered formula omits the
///     eps_v term (sound completion: subtract eps_max = c*nr_q*max_u
///     (rv_u*k_inv_u), not implemented — a protocol change would need a
///     re-gate).
///  SCOPE (marked): the certificate certifies the est-top-100 ONLY. The
///     gate's RESDUMP FNV covers the est-top-500 (res after truncate(500)),
///     and post-fire band admissions are ungated while the band is filling
///     (cur < ef) — they can reshuffle ranks 100..500. FNV equality is a
///     STRICTER requirement than the certificate's claim; a mismatch is a
///     certificate-scope failure, reported as such, not silently patched.
///
/// AMORTIZATION CHOICE (documented per brief): the frontier scan runs at
/// most every 16 pops (pop_count % 16 == 0). A full scan of |candidates| is
/// chosen OVER an incremental frontier-min structure: a push happens ~23x
/// per pop, so per-push bookkeeping (parallel heap + lazy invalidation of
/// popped nodes) costs more than one |candidates| scan per 16 pops, and the
/// scan touches only hot heap-cache arrays (rv/k_inv/emax). Measured per-
/// check cost is reported via CHECK_NS (gate prints stops/checks/ns).
/// GLASSFOOT X0 — AUTOPSY (Cell A/B/C, 2026-10-22; cfg feature "autopsy",
/// COMPILE-GATED per the b5 codegen lesson — the default/bank build contains
/// ZERO of this). Armed at runtime with YP_GF_AUTOPSY=1 (analysis builds
/// only; every hook is observation-only: no heap, no admission, no counter
/// the walk uses is touched, so the traced walk is bit-identical to the
/// untraced one at the same env).
///
/// PURPOSE: per-query, per-pop trace of the layer-0 beam walk for the X1
/// failure-driven-repair fork (miss delivery replay), the X5 routing-leg
/// diagnostic, and the X2 transit-bottleneck stats. All ids in the trace are
/// EXTERNAL node ids (nodes[idx].id), the gt file's id space.
///
/// SCHEMA:
///   Pop  = (seq, node_ext, parent_ext, key, theta, res_len)
///     seq        1-based expanding-pop index (the terminal break pop is NOT
///                in this vec; term row carries the bound it failed).
///     parent_ext the popped node whose expansion ADMITTED this node into the
///                candidates heap (u32::MAX = the search entry node).
///     key        the pop's heap key (batch path: rank key rk; the value the
///                admission sweep compared against best0).
///     theta      results.peek() read right AFTER this pop passed the
///                terminal check, BEFORE its expansion — POPDUMP-VERIFIED
///                2026-10-22: MinHeap4 is a MIN-heap over order-preserving
///                packed keys, so peek = the BEST key in the results set,
///                NOT a frontier/worst bound (the in-code `worst0` name is a
///                misnomer). The sweep's res_ok predicate is verbatim
///                `cur < ef || rk < theta`; the trace records it as-is and
///                the replay must not relabel it a frontier bound.
///     res_len    results heap size at that moment (res_ok's not-full
///                disjunct; popdump: the heap reaches ef only in the FINAL
///                block(s) of the walk at ef1536, so the disjunct dominates
///                almost the whole walk).
///   Ev   = (target_ext, via_ext, seq, rk, worst0, flags)
///     one row per (target, evaluation): flags bit2=seen (pass-B rank key
///     computed for a live lane), bit0=cand_ok, bit1=res_ok (the sweep's
///     exact predicates at that moment). A target evaluated but swept past
///     the ascending-break has bit2 only.
///   res_count: net target membership in the results heap (admit +1,
///     eviction -1) — the M1a/M1b funnel at termination.
pub mod autopsy {
    use std::collections::{HashMap, HashSet};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, OnceLock};

    pub type Pop = (u32, u32, u32, f32, f32, u32);
    pub type Ev = (u32, u32, u32, f32, f32, u8);
    pub const F_CAND: u8 = 1;
    pub const F_RES: u8 = 2;
    pub const F_SEEN: u8 = 4;

    pub struct Trace {
        pub pops: Vec<Pop>,
        pub events: Vec<Ev>,
        pub res_count: HashMap<u32, i32>,
        /// results.peek() at termination = the BEST est key found (NOT a
        /// frontier bound — popdump-verified 2026-10-22).
        pub theta_term: f32,
        pub res_len_term: usize,
        /// The TRUE band cutoff: the 500th-best est key of the results set
        /// at termination (the gate band = est top-500 of the walk result).
        pub band_cut: f32,
    }

    struct State {
        targets: HashSet<u64>,
        parent: HashMap<u32, u32>, // local idx -> parent local idx
        trace: Trace,
    }

    static STATE: Mutex<Option<State>> = Mutex::new(None);
    static ON: OnceLock<bool> = OnceLock::new();
    static BANNER: AtomicBool = AtomicBool::new(false);

    #[inline(always)]
    pub fn on() -> bool {
        let p = *ON.get_or_init(|| std::env::var("YP_GF_AUTOPSY")
            .map(|v| v == "1").unwrap_or(false));
        if p && !BANNER.swap(true, Ordering::Relaxed) {
            eprintln!("=== [yp-autopsy] ARMED: X0 per-pop trace (observation-only; ids = external) ===");
        }
        p
    }

    /// Gate hook, BEFORE engine.search: select this query's gt10 target set
    /// (external ids; negatives/out-of-range ignored).
    pub fn begin_query(targets: &[i64]) {
        if !on() {
            return;
        }
        *STATE.lock().unwrap() = Some(State {
            targets: targets.iter().filter(|&&t| t >= 0 && t <= u32::MAX as i64)
                .map(|&t| t as u64).collect(),
            parent: HashMap::new(),
            trace: Trace {
                pops: Vec::with_capacity(256),
                events: Vec::with_capacity(16),
                res_count: HashMap::new(),
                theta_term: f32::NAN,
                res_len_term: 0,
                band_cut: f32::NAN,
            },
        });
    }

    #[inline(always)]
    pub fn has_target(ext: u64) -> bool {
        let g = STATE.lock().unwrap();
        g.as_ref().map(|s| s.targets.contains(&ext)).unwrap_or(false)
    }

    #[inline(always)]
    pub fn set_parent(local: u32, parent: u32) {
        let mut g = STATE.lock().unwrap();
        if let Some(s) = g.as_mut() {
            s.parent.insert(local, parent);
        }
    }

    #[inline(always)]
    pub fn parent_of(local: u32) -> Option<u32> {
        let g = STATE.lock().unwrap();
        g.as_ref().and_then(|s| s.parent.get(&local).copied())
    }

    #[inline(always)]
    pub fn note_pop(seq: usize, ext: u32, parent_ext: u32, key: f32, theta: f32,
                    res_len: usize) {
        let mut g = STATE.lock().unwrap();
        if let Some(s) = g.as_mut() {
            s.trace.pops.push((seq as u32, ext, parent_ext, key, theta,
                res_len as u32));
        }
    }

    #[inline(always)]
    pub fn note_seen(target_ext: u32, via_ext: u32, seq: usize, rk: f32, worst0: f32) {
        let mut g = STATE.lock().unwrap();
        if let Some(s) = g.as_mut() {
            s.trace.events.push((target_ext, via_ext, seq as u32, rk, worst0, F_SEEN));
        }
    }

    #[inline(always)]
    pub fn note_admit(target_ext: u32, via_ext: u32, seq: usize, rk: f32,
                      worst0: f32, cand_ok: bool, res_ok: bool) {
        let mut g = STATE.lock().unwrap();
        if let Some(s) = g.as_mut() {
            let mut f = F_SEEN;
            if cand_ok { f |= F_CAND; }
            if res_ok { f |= F_RES; }
            s.trace.events.push((target_ext, via_ext, seq as u32, rk, worst0, f));
        }
    }

    #[inline(always)]
    pub fn res_inc(ext: u32) {
        let mut g = STATE.lock().unwrap();
        if let Some(s) = g.as_mut() {
            *s.trace.res_count.entry(ext).or_insert(0) += 1;
        }
    }

    #[inline(always)]
    pub fn res_dec(ext: u32) {
        let mut g = STATE.lock().unwrap();
        if let Some(s) = g.as_mut() {
            *s.trace.res_count.entry(ext).or_insert(0) -= 1;
        }
    }

    #[inline(always)]
    pub fn note_term(theta: f32, res_len: usize, band_cut: f32) {
        let mut g = STATE.lock().unwrap();
        if let Some(s) = g.as_mut() {
            s.trace.theta_term = theta;
            s.trace.res_len_term = res_len;
            s.trace.band_cut = band_cut;
        }
    }

    /// Gate hook, AFTER engine.search: drain this query's trace.
    pub fn take() -> Option<Trace> {
        STATE.lock().unwrap().take().map(|s| s.trace)
    }
}

pub mod sb {
    //! SUNBIRD Stage-1 DELIVERY REPLAY (gf_sb, 2026-10-22; cfg feature
    //! "autopsy", COMPILE-GATED per the b5 lesson — default builds contain
    //! ZERO of this). Runtime-armed ONLY when YP_SB_ESCAPE_TABLE is set;
    //! without it every hook is inert and the walk is bit-identical to the
    //! untraced one (the OFF guard is the arbiter).
    //!
    //! MECHANISM: stall-fired certified-escape detours. The X0 autopsy tracer
    //! already records REAL per-pop theta (results.peek() = BEST key,
    //! popdump-verified). This module adds, on top of the SAME walk:
    //!   STALL DETECTION (pre-registered): zero strict improvement of theta
    //!     over the last W pops (W = YP_SB_STALL_W, default 16; eps =
    //!     YP_SB_STALL_EPS, default 0.0 — scale-free by construction).
    //!   ESCAPE FIRING: when stalled at the pop of node x, every escape entry
    //!     (x -> v, ring) in the loaded table is fired as an honest admission:
    //!     rk = engine key(v); res_ok = len < ef || rk < worst0; cand_ok =
    //!     len < ef || rk < worst0 + tau — the sweep's EXACT predicates
    //!     (rabitq.rs admission block, verbatim semantics). cand_ok pushes v
    //!     to candidates (visited-marked, parent = x); res_ok pushes v to
    //!     results with lazy eviction to ef. The walk then continues
    //!     v -> ... -> t NATURALLY (v's own expansion admits toward t — the
    //!     honest continuation, no grafted t).
    //!   TRUNCATION (the oracle's open question — BOTH models, config flags):
    //!     YP_SB_TRUNC=0 (default): delivered targets only reshape the band;
    //!     the walk terminates by the normal terminal break.
    //!     YP_SB_TRUNC=1: once EVERY gt10 target this query has been admitted
    //!     to results, break immediately (the Oracle-B delivery-truncates
    //!     assumption, made real).
    //!   REAL-THETA CERTIFICATION per fire: bound_margin at the REAL firing
    //!     theta — (theta_fire - rk) - eps_v with eps_v = YP_BAND_M(0.22) *
    //!     PRUNE_EPS0(0.25) * rv*k_inv*nr_q (the P40/MX1b slack, rabitq.rs) —
    //!     logged per fire (certified iff bm >= 0.22*eps_v), giving the
    //!     real-theta certified fraction the const-theta A1 pass cannot.
    use std::collections::{HashMap, HashSet};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock};

    static ARMED: OnceLock<bool> = OnceLock::new();
    static BANNER: AtomicBool = AtomicBool::new(false);
    /// local source idx -> (local target idx, ring)
    static TABLE: Mutex<Option<HashMap<u32, Vec<(u32, u8)>>>> = Mutex::new(None);
    /// per-query gt10 targets (external ids) not yet admitted — for TRUNC=1.
    static PENDING: Mutex<Option<(u64, HashSet<u64>)>> = Mutex::new(None);
    /// theta improvement ring (last W thetas, oldest first)
    static THETAS: Mutex<Vec<f32>> = Mutex::new(Vec::new());

    pub static FIRES: AtomicU64 = AtomicU64::new(0);
    pub static FIRE_CAND: AtomicU64 = AtomicU64::new(0);
    pub static FIRE_RES: AtomicU64 = AtomicU64::new(0);
    pub static FIRE_DELIVERED: AtomicU64 = AtomicU64::new(0);
    pub static FIRE_CERT_RT: AtomicU64 = AtomicU64::new(0);
    pub static TRUNC_STOPS: AtomicU64 = AtomicU64::new(0);

    #[inline(always)]
    pub fn armed() -> bool {
        let a = *ARMED.get_or_init(|| std::env::var("YP_SB_ESCAPE_TABLE")
            .map(|p| !p.is_empty()).unwrap_or(false));
        if a && !BANNER.swap(true, Ordering::Relaxed) {
            eprintln!("=== [yp-sb] ARMED: SUNBIRD delivery replay (stall-fired escape detours) ===");
        }
        a
    }

    pub fn stall_w() -> usize {
        static W: OnceLock<usize> = OnceLock::new();
        *W.get_or_init(|| std::env::var("YP_SB_STALL_W").ok()
            .and_then(|v| v.parse().ok()).unwrap_or(16))
    }
    pub fn trunc() -> bool {
        static T: OnceLock<bool> = OnceLock::new();
        *T.get_or_init(|| std::env::var("YP_SB_TRUNC").map(|v| v == "1").unwrap_or(false))
    }

    /// Load the escape table (text rows "p_ext v_ext ring") and map external
    /// ids to LOCAL indices. Called by the gate after engine load; rows whose
    /// ids are out of range are dropped (loud count).
    pub fn load_table(path: &str, ext_of_local: &[u64]) -> (usize, usize, usize) {
        let txt = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("YP_SB_ESCAPE_TABLE {path}: {e}"));
        let mut ext2local = HashMap::with_capacity(ext_of_local.len());
        for (i, &e) in ext_of_local.iter().enumerate() {
            ext2local.insert(e as u32, i as u32);
        }
        let mut tab: HashMap<u32, Vec<(u32, u8)>> = HashMap::new();
        let (mut rows, mut bad) = (0usize, 0usize);
        for line in txt.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') { continue; }
            let mut it = line.split_whitespace();
            let (p, v, r) = match (it.next(), it.next(), it.next()) {
                (Some(a), Some(b), Some(c)) => (a, b, c),
                _ => continue,
            };
            let (p, v, r): (u32, u32, u8) = match (p.parse(), v.parse(), r.parse()) {
                (Ok(a), Ok(b), Ok(c)) => (a, b, c),
                _ => { bad += 1; continue; }
            };
            let (pl, vl) = match (ext2local.get(&p), ext2local.get(&v)) {
                (Some(&a), Some(&b)) => (a, b),
                _ => { bad += 1; continue; }
            };
            tab.entry(pl).or_default().push((vl, r));
            rows += 1;
        }
        let entries: usize = tab.values().map(|v| v.len()).sum();
        eprintln!("=== [yp-sb] table loaded: rows={} entries={} bad_dropped={} sources={} ===",
            rows, entries, bad, tab.len());
        *TABLE.lock().unwrap() = Some(tab);
        (rows, entries, bad)
    }

    #[inline]
    pub fn escapes(local: u32) -> Option<Vec<(u32, u8)>> {
        TABLE.lock().unwrap().as_ref()
            .and_then(|t| t.get(&local).cloned())
    }

    /// Per-query state: register the gt10 targets (external ids, qi = query
    /// index for the fire log). Called from the gate next to autopsy begin.
    pub fn begin_query(qi: usize, targets: &[i64]) {
        if !armed() { return; }
        let set: HashSet<u64> = targets.iter().filter(|&&t| t >= 0)
            .map(|&t| t as u64).collect();
        THETAS.lock().unwrap().clear();
        *PENDING.lock().unwrap() = Some((qi as u64, set));
    }

    /// Stall detection on the REAL theta trajectory: push this pop's theta;
    /// stalled iff no strict improvement over the last W pops
    /// (theta_now >= theta_W_ago). Pre-registered eps = 0 (YP_SB_STALL_EPS).
    pub fn note_theta(th: f32) -> bool {
        let mut g = THETAS.lock().unwrap();
        g.push(th);
        let w = stall_w();
        if g.len() <= w { return false; }
        let ago = g[g.len() - 1 - w];
        g.remove(0);
        th >= ago // zero strict improvement over W pops (eps = 0)
    }

    /// A detour admission of external id `ext` into results: clears it from
    /// the pending set. Returns true iff EVERY pending target is now delivered
    /// (the TRUNC=1 stop condition).
    pub fn note_delivery(ext: u64) -> bool {
        let mut g = PENDING.lock().unwrap();
        if let Some((_, set)) = g.as_mut() {
            set.remove(&ext);
            return set.is_empty();
        }
        false
    }

    /// Current query index (for the fire log).
    pub fn current_qi() -> u64 {
        PENDING.lock().unwrap().as_ref().map(|p| p.0).unwrap_or(u64::MAX)
    }

    /// Append one fire log row (fire log = analysis artifact; LOUD path).
    pub fn log_fire(row: &str) {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true)
            .open(std::env::var("YP_SB_FIRE_LOG")
                .unwrap_or_else(|_| "/tmp/gf_sb_fires.csv".into())) {
            let _ = writeln!(f, "{row}");
        }
    }

    pub fn summary() -> String {
        format!("fires={} cand={} res={} delivered={} cert_rt={} trunc_stops={}",
            FIRES.load(Ordering::Relaxed), FIRE_CAND.load(Ordering::Relaxed),
            FIRE_RES.load(Ordering::Relaxed), FIRE_DELIVERED.load(Ordering::Relaxed),
            FIRE_CERT_RT.load(Ordering::Relaxed), TRUNC_STOPS.load(Ordering::Relaxed))
    }
}

pub mod estop {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::OnceLock;

    pub static STOPS: AtomicU64 = AtomicU64::new(0);
    pub static CHECKS: AtomicU64 = AtomicU64::new(0);
    pub static CHECK_NS: AtomicU64 = AtomicU64::new(0);
    pub static SCAN_ENTRIES: AtomicU64 = AtomicU64::new(0);
    static REFUSED: AtomicBool = AtomicBool::new(false);
    static BANNER: AtomicBool = AtomicBool::new(false);

    /// YP_EARLY_STOP margin m (gate sweep {0, 1e-3}); unset = feature OFF.
    #[inline(always)]
    pub fn margin() -> Option<f32> {
        static M: OnceLock<Option<f32>> = OnceLock::new();
        *M.get_or_init(|| std::env::var("YP_EARLY_STOP").ok()
            .and_then(|v| v.parse().ok()))
    }

    fn refuse(msg: &str) -> Option<Cert> {
        if !REFUSED.swap(true, Ordering::Relaxed) {
            eprintln!("[yp-estop] REFUSING TO ARM: YP_EARLY_STOP set but {msg} — walk continues unmodified");
        }
        None
    }

    /// Arm the certificate for one search_layer_body call. None = OFF (or
    /// unarmable): every hook site is inert and the walk is unchanged.
    /// `prune_on` is passed so the P1 frontier-coverage proof cannot be
    /// silently broken by an YP_PRUNE=1 configuration.
    pub fn arm(n: usize, rv: Option<&[f32]>, emax: &[f32], prune_on: bool) -> Option<Cert> {
        let m = margin()?;
        if prune_on {
            return refuse("YP_PRUNE=1 (P40-pruned unvisited nodes break the 1-hop frontier coverage P1)");
        }
        let rv = match rv {
            Some(r) => r,
            None => return refuse("no r_v bound array (eps_u unavailable)"),
        };
        if emax.len() != n {
            return refuse("per-node max edge length (estop_emax) not loaded — graph has no v5 edge-q section and no v3 cached edge dists");
        }
        if !BANNER.swap(true, Ordering::Relaxed) {
            eprintln!("[yp-estop] ARMED: MX1b 1-hop admissible-closure early stop (margin m={m}, checks every 16 pops, emax source see load banner; proof+class in src/rabitq.rs estop module doc)");
        }
        Some(Cert::new(m))
    }

    /// Per-query certificate state: an allocation-free 100-deep MAX-heap of
    /// the smallest admitted rank keys. Once full, root = the 100th-smallest
    /// admitted key = K100_running. The 100 smallest admitted keys can never
    /// be evicted from the band (eviction removes the band max, which is >=
    /// the band's 100th best >= the admitted 100th smallest), so the running
    /// root equals the band's 100th-best key at all times once full.
    pub struct Cert {
        margin: f32,
        top: [f32; 100],
        tlen: usize,
        k100: f32,
    }

    impl Cert {
        fn new(margin: f32) -> Self {
            Cert { margin, top: [0.0; 100], tlen: 0, k100: f32::NAN }
        }

        /// Maintain K100_running on every results-band admission (rank key).
        /// Common case is O(1): a key >= the current 100th best changes
        /// nothing (the band's top-100 is unaffected by admissions at rank
        /// > 100, and evictions never touch the 100 smallest admitted).
        #[inline(always)]
        pub fn note_admit(&mut self, rk: f32) {
            if self.tlen == 100 {
                if rk >= self.top[0] {
                    return;
                }
                // replace the root (the current 100th best) and sift down
                self.top[0] = rk;
                let mut i = 0usize;
                loop {
                    let c0 = 2 * i + 1;
                    if c0 >= 100 { break; }
                    let mut mc = c0;
                    let mut mv = self.top[c0];
                    if c0 + 1 < 100 && self.top[c0 + 1] > mv {
                        mv = self.top[c0 + 1];
                        mc = c0 + 1;
                    }
                    if mv <= rk { break; }
                    self.top[i] = mv;
                    i = mc;
                }
                self.top[i] = rk;
                self.k100 = self.top[0];
            } else {
                // fill phase: append + sift up (max-heap)
                let mut i = self.tlen;
                self.tlen += 1;
                while i > 0 {
                    let p = (i - 1) / 2;
                    if self.top[p] >= rk { break; }
                    self.top[i] = self.top[p];
                    i = p;
                }
                self.top[i] = rk;
                if self.tlen == 100 {
                    self.k100 = self.top[0];
                }
            }
        }

        /// Certificate check — at most every 16 pops. Returns true = STOP
        /// (the caller breaks with the band as-is).
        pub fn maybe_stop(&mut self, pop_count: usize, cand_words: &[u64],
                          rv: &[f32], k_inv: &[f32], emax: &[f32], nr_q: f32) -> bool {
            if self.tlen < 100 || pop_count % 16 != 0 || cand_words.is_empty() {
                return false;
            }
            CHECKS.fetch_add(1, Ordering::Relaxed);
            let t0 = std::time::Instant::now();
            let nq2 = nr_q * nr_q;
            // SAME eps formula as the P40 prune site (rabitq.rs): reusing
            // the theory-r_v / calibrated bound, c = PRUNE_M * PRUNE_EPS0.
            let c_eps = super::prune_m() * super::PRUNE_EPS0 * nr_q;
            let mut lb_min = f32::INFINITY;
            for &w in cand_words {
                let u = (w & 0xffff_ffff) as usize;
                let cd = super::rq_unsort_key((w >> 32) as u32);
                let eps_u = c_eps * rv[u] * k_inv[u];
                // sound reading of the design formula: the outer clamp
                // max(0,.) (square-of-negative is provably unsound; see
                // module doc P2). Identical to the design formula whenever
                // sqrt(max(0, cd-eps_u)) - emax_u >= 0.
                let t = (cd - eps_u).max(0.0).sqrt() - emax[u];
                let t = t.max(0.0);
                let lb = t * t - nq2;
                if lb < lb_min { lb_min = lb; }
            }
            CHECK_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            SCAN_ENTRIES.fetch_add(cand_words.len() as u64, Ordering::Relaxed);
            if lb_min >= self.k100 + self.margin {
                STOPS.fetch_add(1, Ordering::Relaxed);
                return true;
            }
            false
        }
    }
}

/// MOAT MX3 (BUILDER BLOCK 28, 2026-10-20): STATISTICAL mid-walk hardness
/// signal instrumentation (REGISTRY_MX3_20261020, phase 1). NOT the MX1b
/// certificate early-stop (that cell is CLOSED — certificates cannot clear
/// the norm floor); MX3 is observation + a separately-gated live rule
/// validation stop. STRICTLY compile-gated behind `prof` (production builds
/// contain none of this) and runtime-gated on YP_MX3_LOG=<csv> (trace) and
/// YP_MX3_STOP=<spec> (live rule stop, validation only).
///
/// TRACE SCHEMA (one row per pop INCLUDING the terminal break pop, rep 0
/// only — the gate selects which reps record):
///   q,ef,pop,results_len,band_target,worst_key,frontier_min,admits,evals,
///   vtop_admits,vtop_heap
/// where worst_key = unpack_key(results.peek()) = the key the walk itself
/// uses as the band admission threshold (rabitq.rs batch/scalar admit sites),
/// frontier_min = candidates.peek() (None -> NaN), evals = cumulative
/// edge-evals this query, vtop_* require YP_MX3_VTOP (the pass-1 answer dump)
/// loaded by the gate: vtop_admits = final-answer nodes admitted this pop,
/// vtop_heap = how many of the final answer's 100 nodes are IN the results
/// heap right now (eviction-corrected — the MX1 naive trap was ignoring
/// eviction; an answer node admitted early can leave the band again).
#[cfg(feature = "prof")]
pub mod mx3 {
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, OnceLock, RwLock};

    type Row = (u32, u32, u32, f32, f32, u32, u64, u32, u32);
    thread_local! {
        static BUF: std::cell::RefCell<Vec<Row>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    static PATH: OnceLock<Option<String>> = OnceLock::new();
    static BANNER: AtomicBool = AtomicBool::new(false);
    static VTOP: RwLock<Option<Arc<HashSet<u32>>>> = RwLock::new(None);
    pub static STOPS: AtomicU64 = AtomicU64::new(0);
    static RECORD: AtomicBool = AtomicBool::new(false);
    static QID: AtomicU64 = AtomicU64::new(0);

    #[inline(always)]
    fn path() -> Option<&'static str> {
        PATH.get_or_init(|| std::env::var("YP_MX3_LOG").ok()
            .filter(|s| !s.is_empty())).as_deref()
    }

    /// True when the trace is armed (YP_MX3_LOG set). One loud banner.
    #[inline(always)]
    pub fn on() -> bool {
        let p = path().is_some();
        if p && !BANNER.swap(true, Ordering::Relaxed) {
            eprintln!("=== [yp-mx3] ARMED: mid-walk trace -> {} (schema: q,ef,pop,results_len,band_target,worst_key,frontier_min,admits,evals,vtop_admits,vtop_heap; rep 0 only) ===",
                path().unwrap());
        }
        p
    }

    /// Gate hook: select the current query's final-answer set (pass-1 dump,
    /// node indices) and whether this (rep of the) query is recorded.
    pub fn begin_query(qid: u64, vtop: Option<Arc<HashSet<u32>>>, record: bool) {
        if !on() {
            return;
        }
        QID.store(qid, Ordering::Relaxed);
        *VTOP.write().unwrap() = vtop;
        RECORD.store(record, Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn vtop_has(node: u32) -> bool {
        let g = VTOP.read().unwrap();
        g.as_ref().map(|s| s.contains(&node)).unwrap_or(false)
    }

    #[inline(always)]
    pub fn log_pop(pop: usize, results_len: usize, ef: usize, worst: f32,
                   frontier: Option<f32>, admits: u32, evals: u64,
                   vt_admits: u32, vt_heap: u32) {
        if !RECORD.load(Ordering::Relaxed) {
            return;
        }
        BUF.with(|b| b.borrow_mut().push((
            pop.min(u32::MAX as usize) as u32, results_len.min(u32::MAX as usize) as u32,
            ef.min(u32::MAX as usize) as u32, worst,
            frontier.unwrap_or(f32::NAN), admits, evals, vt_admits, vt_heap)));
    }

    /// Called from search_layer next to sweep::flush() (query end). The q
    /// column is the qid the gate set in begin_query (rep 0 only records).
    pub fn flush() {
        if !on() || !RECORD.swap(false, Ordering::Relaxed) {
            return;
        }
        let q = QID.load(Ordering::Relaxed);
        let p = path().unwrap();
        let rows: Vec<Row> = BUF.with(|b| std::mem::take(&mut *b.borrow_mut()));
        if rows.is_empty() {
            return;
        }
        use std::io::Write;
        let first = !std::path::Path::new(p).exists();
        let mut f = std::fs::OpenOptions::new().create(true).write(true)
            .append(!first).truncate(first).open(p).expect("YP_MX3_LOG open");
        if first {
            f.write_all(b"q,ef,pop,results_len,band_target,worst_key,frontier_min,admits,evals,vtop_admits,vtop_heap\n")
                .expect("YP_MX3_LOG header");
        }
        let mut s = String::with_capacity(rows.len() * 56);
        for (pop, rlen, ef, worst, frontier, admits, evals, vta, vth) in rows.iter() {
            s.push_str(&format!("{q},{ef},{pop},{rlen},{ef},{worst:.6e},{frontier:.6e},{admits},{evals},{vta},{vth}\n"));
        }
        f.write_all(s.as_bytes()).expect("YP_MX3_LOG write");
    }

    /// LIVE RULE STOP (validation only — the phase-2 controller is built
    /// only if the registry bands pass). YP_MX3_STOP spec (one of):
    ///   bf,<theta>   band_fill = results_len/band_target >= theta
    ///   mg,<margin>  frontier_min - worst_key >= margin (absolute key units)
    ///   ar,<K>,<a>   mean admits over the last K pops <= a
    /// Checked after a pop's admissions (same position as the trace row);
    /// the break returns the band as-is. Loud banner when armed.
    pub mod stop {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        use std::sync::OnceLock;

        #[derive(Clone, Copy, PartialEq, Debug)]
        pub enum Rule { Off, BandFill(f32), Margin(f32), AdmitRate(usize, f32) }

        static RULE: OnceLock<Rule> = OnceLock::new();
        static BANNER: AtomicBool = AtomicBool::new(false);
        pub static STOPS: AtomicU64 = AtomicU64::new(0);

        pub fn rule() -> Rule {
            *RULE.get_or_init(|| {
                let spec = std::env::var("YP_MX3_STOP").unwrap_or_default();
                let mut it = spec.split(',');
                match it.next().unwrap_or("") {
                    "bf" => Rule::BandFill(it.next().and_then(|v| v.parse().ok()).unwrap_or(f32::MAX)),
                    "mg" => Rule::Margin(it.next().and_then(|v| v.parse().ok()).unwrap_or(f32::MAX)),
                    "ar" => {
                        let k = it.next().and_then(|v| v.parse().ok()).unwrap_or(16);
                        let a = it.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                        Rule::AdmitRate(k, a)
                    }
                    _ => Rule::Off,
                }
            })
        }

        #[inline(always)]
        pub fn on() -> bool {
            let on = rule() != Rule::Off;
            if on && !BANNER.swap(true, Ordering::Relaxed) {
                eprintln!("=== [yp-mx3] LIVE RULE STOP ARMED (validation): {:?} — walk returns the band as-is when the rule fires ===",
                    rule());
            }
            on
        }

        /// Evaluate at pop end. `recent` = per-pop admits ring (last K), most
        /// recent at index (len-1); the caller keeps it only when armed.
        #[inline(always)]
        pub fn fire(band_fill: f32, margin: f32, recent: &[u32]) -> bool {
            match rule() {
                Rule::Off => false,
                Rule::BandFill(t) => band_fill >= t,
                Rule::Margin(m) => margin >= m,
                Rule::AdmitRate(_, a) => {
                    let s: u64 = recent.iter().map(|&v| v as u64).sum();
                    recent.is_empty() || (s as f32 / recent.len() as f32) <= a
                }
            }
        }

        #[inline(always)]
        pub fn note_stop() {
            STOPS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl Rabitq {
    /// codes: raw 48B rows (no u64 assembly — the estimator reads bits
    /// directly with the explicit byte/bit convention, so the BE-u64 council
    /// bugfix class cannot recur here).
    pub fn from_files(codes: &[u8], sv: &[f32], nr: &[f32], p_mat: &[f32]) -> Self {
        // NATIVEd (b27): d resolved from the rotation file (m x d x d).
        let (m, d) = infer_m_d(p_mat.len());
        assert!(m >= 1 && m * d * d == p_mat.len(), "P must be m x d x d (got {} f32)", p_mat.len());
        assert!(d % 8 == 0, "native d must be a multiple of 8 (got {d})");
        let n = nr.len();
        assert!(sv.len() == n * m, "sv must be [N,m]");
        // SIZE-DIAL 1b (b27): m==1 1-bit rows may be 24/32/40/48 bytes —
        // sub-1-bit dim-subsampled codes (top-variance k=row*8 rotated dims,
        // ranking attached via set_sub_rank). NATIVEd: the FULL-width row is
        // d/8 bytes (48 at d=384, 16 at d=128); sub-widths are row*8 < d.
        if m == 1 {
            assert!(codes.len() % n == 0, "codes: n*row mismatch (n={n}, len={})", codes.len());
            let row = codes.len() / n;
            assert!(row * 8 <= d && row >= 1,
                "1-bit row bytes {row} store {} dims, must be <= d={d}", row * 8);
        } else {
            assert!(codes.len() == n * m * (d / 8),
                "codes must be rotation-major [m,N,{}]", d / 8);
        }
        let nr2 = nr.iter().map(|v| v * v).collect();
        // BUILDER BLOCK 23 (D2): k_inv = 2*nr/sv is consumed by the layer-0
        // batch admit path (nr2 - k_inv*nr_q*dot). Precompute it for m==1
        // (1-bit single rotation; was zeros here — only the 2-bit ctor set it).
        let k_inv: Vec<f32> = if m == 1 {
            assert!(sv.iter().all(|&v| v > 0.0), "sv must be > 0 (rabitq load oath)");
            nr.iter().zip(sv.iter()).map(|(&a, &b)| 2.0 * a / b).collect()
        } else {
            vec![0.0; n]
        };
        Rabitq {
            nodes: Vec::new(),
            m,
            d,
            codes: codes.to_vec(),
            sv: sv.to_vec(),
            nr: nr.to_vec(),
            nr2,
            p_mat: p_mat.to_vec(),
            csr: Vec::new(),
            enter_point: None,
            ef_search: 64,
            exact: None,
            exact_x2: Vec::new(),
            lambda: std::env::var("YP_LAMBDA").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
            last_rank: std::cell::Cell::new(0.0),
            levels: None,
            rv: None,
            sub_rank: None,
            tcoloc: None,
            ypt3: None,
            lightfoot: None,
            gf_flat: None,
            gf_p2_coloc: None,
            gf_po: std::sync::atomic::AtomicUsize::new(0),
            pq: None,
            k_inv,
            edge_q: Vec::new(),
            edge_q_scale: 0.0,
            edge_q_lut: Vec::new(),
            estop_emax: Vec::new(),
            edge_role: Vec::new(),
            edge_slack: Vec::new(),
            edge_slack_scale: 0.0,
        }
    }

    /// NATIVEd (b27): the engine's native dimension (from P.f32 at load).
    pub fn dim(&self) -> usize { self.d }

    /// SUNBIRD CCL (gf_sb): v6 trailer witness — Some((E0, n_escape_slots,
    /// slack_scale)) when a v6 certified-construction file was loaded.
    pub fn ccl_trailer(&self) -> Option<(usize, usize, f32)> {
        if self.edge_role.is_empty() {
            None
        } else {
            Some((self.edge_role.len(),
                  self.edge_role.iter().filter(|&&r| r > 0).count(),
                  self.edge_slack_scale))
        }
    }

    /// BUILDER BLOCK 23 (D2): synthesize the per-vector bound factor
    /// r_v = sqrt(1 - s_v^2) from the stored s_v (theory bound, verbatim from
    /// rabitq_recipe.json: eps_cos = sqrt(1-s_v^2)/s_v * eps0/sqrt(D-1)).
    /// m==1 only (single rotation). Enables the YP_BAND certifier on the
    /// 1-bit walk, which has no packed r_v file (the 2-bit r_v came from
    /// pack_rabitq2.py). eps0 calibration note: 1-bit uses the THEORY eps0
    /// (1.9) — never empirically calibrated for 1-bit; band widths will be
    /// wider than the 2-bit certified band. Labeled in the gate log.
    pub fn set_rv_theory(&mut self) {
        assert_eq!(self.m, 1, "theory rv synthesis is m==1-only");
        self.rv = Some(self.sv.iter().map(|&s| (1.0 - s * s).max(0.0).sqrt()).collect());
    }

    /// SIZE-DIAL (b27, 2026-10-20): attach a PACKED per-vector r_v file to the
    /// 1-bit engine (the D2 theory-rv fix — theory rv ran the band 2x wide).
    /// m==1 only; len must be N. The dial gates pass the champion's real
    /// packed rv (rabitq2_rv_gorder_dense_m.f32) for every width, per
    /// REGISTRY_SIZEDIAL — a per-width rv is a possible phase-2 refinement.
    pub fn set_rv_packed(&mut self, rv: Vec<f32>) {
        assert_eq!(self.m, 1, "packed rv is m==1-only");
        assert_eq!(rv.len(), self.nr.len(), "rv must be [N]");
        self.rv = Some(rv);
    }

    /// SIZE-DIAL 1b (b27, 2026-10-20): attach the dim-subsample ranking for
    /// sub-48B 1-bit lanes (REGISTRY_SIZEDIAL_20261020 phase 1b). The stored
    /// code keeps the sign bits of the top-variance k = row_bytes*8 rotated
    /// dims only; rank[d] = original rotated dim stored at packed position d.
    /// The ranking is FIXED by the fixed rotation P (variance over a payload
    /// subsample, MX2-probe method) and emitted by pack_rabitq1_sub.py as
    /// rq1_subrank_dense_m_{k}d.u32.
    ///
    /// SUBSET ESTIMATOR — the correctness crux. Notation: o = P @ (x/|x|) the
    /// rotated unit vector, D = 384, k = stored dims, s_d = +1 iff
    /// o[rank[d]] >= 0 (d = 0..k-1), t = (s_0..s_{k-1}) the ±1 pattern.
    ///   * Code vector: xbar = t/sqrt(D) on stored dims, ZERO elsewhere — the
    ///     component scale 1/sqrt(D) is UNCHANGED (a partial xbar, not a
    ///     renormalized one); the dropped dims contribute nothing to any dot.
    ///   * Kernel: out = (2*set_sum - sum_qp)/sqrt(D), where qp has been
    ///     PERMUTED into stored-dim order (prep does this) and sum_qp is the
    ///     sum over the STORED dims only. Then out = xbar·q' exactly.
    ///   * s_v (packer-written): sv = <xbar,o> = (sum_d s_d*o[rank[d]])/sqrt(D)
    ///     — a sum of |o| terms, hence strictly positive (load oath safe).
    ///   * est_cos = out/sv; rank key = nr2 - k_inv*nr_q*out with
    ///     k_inv = 2*nr/sv (unchanged engine formula on the subset sv).
    ///     The 1/sqrt(D) factor is in BOTH out and sv, so it cancels in the
    ///     est_cos ratio — the estimate is scale-clean.
    ///   * BOUND for the band certifier: |est_cos - cos|
    ///     = |<t - (t·o)o, q'>| / |t·o|  <=  sqrt(k - (t·o)^2) / |t·o|
    ///     = sqrt(k/D - sv^2) / sv   (unit q', o; Cauchy on the residual).
    ///     The packer therefore writes the SUBSET THEORY rv
    ///         rv = sqrt(k/D - sv^2)
    ///     which reduces EXACTLY to the 48B theory form sqrt(1 - sv^2) at
    ///     k = D. The engine consumes it as plain packed rv (bound_rv).
    pub fn set_sub_rank(&mut self, rank: Vec<u32>) {
        assert_eq!(self.m, 1, "sub-rank is m==1-only");
        assert!(self.levels.is_none(), "sub-rank is 1-bit-only");
        let row = self.row_bytes();
        assert_eq!(rank.len(), row * 8,
            "sub-rank len {} != row_bytes*8 {} (rank file must match the codes)",
            rank.len(), row * 8);
        assert!(rank.iter().all(|&dd| (dd as usize) < self.d),
            "sub-rank dims must be < {}", self.d);
        let mut sorted = rank.clone();
        sorted.sort_unstable();
        for w in sorted.windows(2) {
            assert!(w[0] != w[1], "sub-rank dims must be distinct");
        }
        eprintln!("[rabitq] 1-bit SUBSET mode armed: k={} stored dims of D={} (row {}B)",
            rank.len(), self.d, row);
        self.sub_rank = Some(rank);
    }

    /// Multi-bit mode constructor (pack_rabitq2.py): levels len 4 -> 96B rows
    /// (2-bit, 4 dims/byte, 384 dims) or 64B rows (SIZE-DIAL: 2-bit x 256
    /// dims, the 64B dial row); len 16 -> 192B rows (4-bit, 2 dims/byte).
    /// m must be 1; sv is [N] (single rotation).
    pub fn from_files_2bit(codes: &[u8], sv: &[f32], nr: &[f32], p_mat: &[f32],
                           levels: Vec<f32>, rv: &[f32]) -> Self {
        let n = nr.len();
        // NATIVEd (b27): d from the rotation file; row width derived from it
        // (2-bit = 4 dims/byte -> d/4; the 64B SIZE-DIAL row implies d=256;
        // 4-bit = 2 dims/byte -> d/2).
        let (pm, d) = infer_m_d(p_mat.len());
        let row = match levels.len() {
            4 => {
                assert!(codes.len() % n == 0, "codes: n*row mismatch");
                let r = codes.len() / n.max(1);
                assert!(r * 4 == d || r == 64,
                    "2-bit rows must be d/4={}B (or the 64B dial), got {}B (d={})",
                    d / 4, r, d);
                r
            }
            16 => {
                assert!(codes.len() % n == 0, "codes: n*row mismatch");
                let r = codes.len() / n.max(1);
                assert!(r * 2 == d, "4-bit rows must be d/2={}B, got {}B (d={})", d / 2, r, d);
                r
            }
            l => panic!("levels len must be 4 (2-bit) or 16 (4-bit), got {l}"),
        };
        assert_eq!(pm, 1, "multi-bit mode: single rotation P (m==1)");
        assert!(d % 8 == 0, "native d must be a multiple of 8 (got {d})");
        eprintln!("[rabitq] NATIVEd load: d={d} row_bytes={row} (resolved from P.f32)",);
        assert_eq!(sv.len(), n, "sv must be [N] in multi-bit mode");
        assert_eq!(codes.len(), n * row, "codes must be {row}B rows");
        assert_eq!(rv.len(), n, "rv must be [N]");
        let nr2 = nr.iter().map(|v| v * v).collect();
        // spec §2: exact per-vector k = 2*nr/sv (assert sv > 0, load-time oath class)
        assert!(sv.iter().all(|&v| v > 0.0), "sv must be > 0 (rabitq load oath)");
        let k_inv: Vec<f32> = nr.iter().zip(sv.iter()).map(|(&a, &b)| 2.0 * a / b).collect();
        Rabitq {
            nodes: Vec::new(),
            m: 1,
            d,
            codes: codes.to_vec(),
            sv: sv.to_vec(),
            nr: nr.to_vec(),
            nr2,
            p_mat: p_mat.to_vec(),
            csr: Vec::new(),
            enter_point: None,
            ef_search: 64,
            exact: None,
            exact_x2: Vec::new(),
            lambda: std::env::var("YP_LAMBDA").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
            last_rank: std::cell::Cell::new(0.0),
            levels: Some(levels),
            rv: Some(rv.to_vec()),
            sub_rank: None,
            tcoloc: None,
            ypt3: None,
            lightfoot: None,
            gf_flat: None,
            gf_p2_coloc: None,
            gf_po: std::sync::atomic::AtomicUsize::new(0),
            pq: None,
            k_inv,
            edge_q: Vec::new(),
            edge_q_scale: 0.0,
            edge_q_lut: Vec::new(),
            estop_emax: Vec::new(),
            edge_role: Vec::new(),
            edge_slack: Vec::new(),
            edge_slack_scale: 0.0,
        }
    }

    /// Bound factor r_v for candidate i (2-bit mode; eps_cos = eps0 * rv/sv).
    #[inline(always)]
    pub fn bound_rv(&self, i: usize) -> f32 {
        self.rv.as_ref().map(|r| r[i]).unwrap_or(0.0)
    }

    /// Scout-debug: score the walk with exact f32 L2 keys (graph-delivery control).
    pub fn set_exact_payload(&mut self, payload: Vec<f32>) {
        let d = self.d;
        assert!(payload.len() == self.nr.len() * d, "payload n mismatch");
        let mut x2 = vec![0f32; self.nr.len()];
        for i in 0..self.nr.len() {
            let mut s = 0f32;
            for j in 0..d {
                let v = payload[i * d + j];
                s += v * v;
            }
            x2[i] = s;
        }
        self.exact_x2 = x2;
        self.exact = Some(payload);
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn set_ef_search(&mut self, ef: usize) {
        self.ef_search = ef.max(1);
    }

    /// Rotate + constants for one raw query. Inside the timed region.
    pub fn prep(&self, q: &[f32]) -> RqQuery {
        let d = self.d; // NATIVEd: runtime dim (384 = legacy bit-identical)
        assert!(q.len() == d, "query dim {} != engine d {d}", q.len());
        let mut norm = 0f32;
        for &v in q {
            norm += v * v;
        }
        let nr_q = norm.sqrt();
        let inv = if nr_q > 0.0 { 1.0 / nr_q } else { 0.0 };
        let mut qp_full = vec![0f32; self.m * d];
        // q'_j = P_j @ q_unit — rotation-major P, inner dot auto-vectorizes.
        for j in 0..self.m {
            let pbase = j * d * d;
            for i in 0..d {
                let base = pbase + i * d;
                let s = rq_matvec_dot(&self.p_mat[base..base + d], q);
                qp_full[j * d + i] = s * inv;
            }
        }
        let sum_qp_full: Vec<f32> = (0..self.m)
            .map(|j| qp_full[j * d..(j + 1) * d].iter().sum()).collect();
        // SIZE-DIAL 1b: sub-48B 1-bit lanes PERMUTE the rotated query into
        // stored-dim order and offset (2*set_sum - sum_qp) by the STORED dims
        // only (see set_sub_rank for the estimator derivation). Unset = the
        // full-width path, bit-identical to the legacy behavior.
        let (qp, sum_qp): (Vec<f32>, Vec<f32>) = if let Some(rank) = &self.sub_rank {
            assert_eq!(self.m, 1, "sub-rank is m==1-only");
            let k = rank.len();
            let mut p = vec![0f32; k];
            let mut s = 0f32;
            for (i, &dd) in rank.iter().enumerate() {
                let v = qp_full[dd as usize];
                p[i] = v;
                s += v;
            }
            (p, vec![s])
        } else {
            (qp_full, sum_qp_full)
        };
        let prep2 = match self.levels.as_ref() {
            // SIZE-DIAL: group count = code row bytes (96 classic, 64 dial)
            Some(lv) if lv.len() == 4 => Some(build_rq_prep(&qp[..self.d], lv,
                self.row_bytes())),
            _ => None,
        };
        // CODEC DUEL 1.5b: the PQ ADC LUT rides the same prep. ROTATED space
        // dots the rotated unit query qp (the RaBitQ basis); RAW space dots
        // the raw query (Entry 790 basis). pq mode never has a sub_rank
        // (set_pq oath), so qp[..self.d] is the full rotated query.
        let pq_lut = self.pq.as_ref().map(|pq| {
            if pq.raw {
                pq.build_lut(q, inv) // inv = 1/nr_q (unit-query LUT; see RqPq)
            } else {
                pq.build_lut(&qp[..self.d], 1.0)
            }
        });
        RqQuery { qp, nr_q, sum_qp, q_raw: q.to_vec(), prep2, pq_lut }
    }

    /// CODEC DUEL 1.5b (b27): arm PQ4-ADC mode (REGISTRY_CODEC_20261020).
    /// Oaths: single rotation (m==1), no multi-bit levels, no sub_rank, 48B
    /// rows, codebook exactly 96*16*4 f32. sv := 1 and rv := 1 (PQ has no
    /// per-vector estimator certificate): k_inv becomes 2*nr (rotated) or 2.0
    /// (raw) so the walk admit formula is verbatim; the GATE's band certifier
    /// then runs at the FIXED UNCERTIFIED margin eps = band_m*eps0*1*2*nr*nr_q
    /// (rv/sv pinned to 1) — the registry's PQ band protocol. LOUD banner.
    pub fn set_pq(&mut self, cb: Vec<f32>, raw: bool) {
        assert_eq!(self.m, 1, "PQ mode is single-rotation (like the 1-bit arm)");
        assert!(self.levels.is_none(), "PQ mode is incompatible with multi-bit levels");
        assert!(self.sub_rank.is_none(), "PQ mode never carries a sub_rank");
        assert_eq!(self.row_bytes(), 48, "PQ rows are 48B (96 subq x 4 bits)");
        assert_eq!(self.codes.len(), self.nr.len() * 48, "PQ codes must be [N,48]");
        assert_eq!(cb.len(), 96 * 16 * 4, "PQ codebook must be 96*16*4 f32");
        let n = self.nr.len();
        self.sv = vec![1.0f32; n];
        self.rv = Some(vec![1.0f32; n]);
        self.k_inv = if raw { vec![2.0f32; n] } else {
            self.nr.iter().map(|&r| 2.0 * r).collect()
        };
        self.pq = Some(RqPq { cb, raw });
        eprintln!("[rabitq] PQ4-ADC mode ARMED: space={} cb=96x16x4 sv:=1 rv:=1 \
                   k_inv:={} — NO eps CERTIFICATE; gate band runs FIXED \
                   UNCERTIFIED margin (band_m sweep per REGISTRY_CODEC)",
            if raw { "raw" } else { "rotated" },
            if raw { "2.0" } else { "2*nr" });
    }

    /// Layer-1 accessor: layer-0 CSR (edges, off) for the YPT2 builder bin.
    pub fn layer0_csr(&self) -> (&[u32], &[u32]) {
        let l = &self.csr[0];
        (&l.edges, &l.off)
    }

    /// Layer-1 A1 tripwire port (spec §4, mirroring pq_hnsw::set_tcoloc):
    /// sampled lanes must equal per-vertex code rows. Layout check only —
    /// kernel fidelity lives in the rq2_micro bench. BUILDER BLOCK 23 (D2):
    /// generalized to BOTH tcoloc formats: YPT2/3072B = 2-bit mode
    /// (m==1, levels len 4, 96-group blocks of 96B rows); YPT1/1536B =
    /// 1-bit mode (m==1, no levels, 6-group blocks of 48B rows).
    pub fn set_tcoloc(&mut self, t: RqTcoloc) {
        assert_eq!(t.n, self.nodes.len(), "YPT2 n {} != graph n {}", t.n, self.nodes.len());
        let groups = t.blk / 32; // 96 (2-bit) or 6 (1-bit)
        let one_bit = t.blk == 1536;
        let row_b = self.row_bytes();
        assert!(self.m == 1
            && ((one_bit && self.levels.is_none() && row_b == 48)
                || (!one_bit && self.levels.as_ref().map(|l| l.len()) == Some(4) && row_b == 96)),
            "tcoloc/format mismatch: blk={} one_bit={} levels={:?} row_b={}",
            t.blk, one_bit, self.levels.as_ref().map(|l| l.len()), row_b);
        assert_eq!(groups, row_b, "tcoloc groups {groups} != code row bytes {row_b}");
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let sample = t.n.min(256);
        let mut checked = 0usize;
        for _ in 0..sample {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let cidx = (state % t.n as u64) as usize;
            let cedges = self.edges_of(0, cidx);
            let deg = cedges.len();
            let nblk = (t.off[cidx + 1] - t.off[cidx]) as usize;
            assert!(nblk == deg.div_ceil(32), "YPT2 block count {nblk} != ceil(deg/32) {} at node {cidx}", deg.div_ceil(32));
            for b in 0..nblk {
                for lane in 0..(deg - 32 * b).min(32) {
                    let target = cedges[32 * b + lane] as usize;
                    for g in 0..groups {
                        let got = t.blocks[((t.off[cidx] + b as u64) as usize) * t.blk + g * 32 + lane];
                        assert_eq!(got, self.codes[target * row_b + g],
                            "YPT2 PAIRING BROKEN node {cidx} block {b} lane {lane} group {g}");
                    }
                    checked += 1;
                }
            }
        }
        eprintln!("[rabitq] YPT{} tripwire: {sample} nodes, {checked} lane-rows verified",
            if one_bit { "1" } else { "2" });
        self.tcoloc = Some(t);
    }

    /// BUILDER BLOCK 26 (CLASS-1, cfg yp_burn): hand the burners a read-only
    /// map of the RAM-resident walk arrays (tcoloc + CSR layer-0, or fused
    /// ypt3 records). SAFETY: burners must be joined before this engine
    /// drops. Returns None when neither tcoloc nor ypt3 is attached
    /// (nothing meaningful to warm — the gate then refuses to arm burners).
    #[cfg(feature = "yp_burn")]
    pub fn burn_map(&self) -> Option<crate::burn::BurnMap> {
        use crate::burn::{BurnKind, BurnMap};
        let n = self.nodes.len();
        if let Some(y) = &self.ypt3 {
            return Some(BurnMap { n, kind: BurnKind::Ypt3 {
                map: y.map.as_ptr(), off: y.off.as_ptr() } });
        }
        let tc = self.tcoloc.as_ref()?;
        if self.csr.is_empty() {
            return None;
        }
        Some(BurnMap { n, kind: BurnKind::Tcoloc {
            edges: self.csr[0].edges.as_ptr(),
            edges_off: self.csr[0].off.as_ptr(),
            blocks: tc.blocks.as_ptr(),
            blocks_off: tc.off.as_ptr(),
            blk: tc.blk,
        } })
    }

    /// BUILDER BLOCK 9 YPT3 wiring: tripwire port mirroring set_tcoloc —
    /// sampled nodes' record edges must equal the layer-0 CSR slice and every
    /// block lane (INCLUDING pad lanes, target = edges[0]) must equal the
    /// per-vertex code row. Layout check only — kernel fidelity lives in the
    /// rq2_micro bench (unchanged). SIZE-DIAL (b27): generalized to v3
    /// records at any lane width — 24/32/40/48B (1-bit, no levels; 24-40 are
    /// the phase-1b dim-subsampled lanes), 64B/96B (2-bit, levels len 4);
    /// record lane_bytes must equal the engine code row.
    pub fn set_ypt3(&mut self, t: RqYpt3) {
        assert_eq!(t.n, self.nodes.len(), "YPT3 n {} != graph n {}", t.n, self.nodes.len());
        let row_b = self.row_bytes();
        let lvl_ok = match t.lane_bytes {
            24 | 32 | 40 | 48 => self.levels.is_none(),
            64 | 96 => self.levels.as_ref().map(|l| l.len()) == Some(4),
            lb => panic!("YPT3 lane_bytes {lb} not in {{24,32,40,48,64,96}}"),
        };
        assert!(self.m == 1 && lvl_ok && row_b == t.lane_bytes,
            "YPT3/format mismatch: record v{} lane_bytes={} vs engine row_b={} levels={:?}",
            t.version, t.lane_bytes, row_b, self.levels.as_ref().map(|l| l.len()));
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let sample = t.n.min(256);
        let mut checked = 0usize;
        for _ in 0..sample {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let cidx = (state % t.n as u64) as usize;
            let cedges = self.edges_of(0, cidx);
            let redges = t.edges(cidx);
            assert_eq!(redges, cedges, "YPT3 EDGES MISMATCH node {cidx}");
            let deg = cedges.len();
            assert_eq!(t.nblocks(cidx), deg.div_ceil(32), "YPT3 block count at node {cidx}");
            for b in 0..deg.div_ceil(32) {
                for lane in 0..32usize {
                    let li = 32 * b + lane;
                    // pad lanes duplicate edges[0] — same convention as the
                    // YPT2 builder (rq2_tcoloc), verified here explicitly.
                    let target = cedges[if li < deg { li } else { 0 }] as usize;
                    let blk = t.block_raw(cidx, b);
                    for g in 0..t.lane_bytes {
                        assert_eq!(blk[g * 32 + lane], self.codes[target * row_b + g],
                            "YPT3 PAIRING BROKEN node {cidx} block {b} lane {lane} group {g}");
                    }
                    checked += 1;
                }
            }
            // MOAT M2 / SIZE-DIAL: v2 and v3 records carry per-lane (nr2,
            // k_inv) metadata — verify it equals the engine-formula values
            // for the lane's neighbor, bit-for-bit. This is the load-time
            // half of the builder/walk formula-drift enforcement (spec §5.4).
            if t.version >= 2 {
                for b in 0..deg.div_ceil(32) {
                    let meta = t.lane_meta(cidx, b);
                    for lane in 0..32usize {
                        let li = 32 * b + lane;
                        let target = cedges[if li < deg { li } else { 0 }] as usize;
                        assert_eq!(meta[lane], [self.nr2[target], self.k_inv[target]],
                            "YPT3 v2 METADATA MISMATCH node {cidx} block {b} lane {lane}");
                    }
                }
            }
        }
        eprintln!("[rabitq] YPT3 tripwire (v{}, lane_bytes={}): {sample} nodes, {checked} lane-rows verified",
            t.version, t.lane_bytes);
        self.ypt3 = Some(t);
    }

    /// LIGHTFOOT (b27): attach the flat edge array. Load-time tripwire in the
    /// set_ypt3 class: 256 sampled nodes' flat-array edge slices must equal
    /// the layer-0 CSR slices (the builder's FNV tripwire already proved the
    /// FILE self-consistent; this proves it matches THE GRAPH the engine
    /// loaded).
    pub fn set_lightfoot(&mut self, t: LfEdges) {
        assert_eq!(t.n, self.nodes.len(), "LFED n {} != graph n {}", t.n, self.nodes.len());
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let sample = t.n.min(256);
        let mut sorted_class = 0usize;
        for _ in 0..sample {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let cidx = (state % t.n as u64) as usize;
            if t.edges(cidx) != self.edges_of(0, cidx) {
                // GF_SE (protocol gf-se-v1, CELL #3): the sorted-edge lfed is
                // a row-local PERMUTATION of the CSR row (strongest-first by
                // the P40 cached edge distance). Fall back to the MULTISET
                // check for this node — a real corruption (missing/extra/
                // different edge) still fails loud. Order-exact lfed files
                // never reach this arm (strict check above stays first).
                let mut a = t.edges(cidx).to_vec();
                let mut b = self.edges_of(0, cidx).to_vec();
                a.sort_unstable();
                b.sort_unstable();
                assert_eq!(a, b,
                    "LFED EDGES MISMATCH node {cidx} (NOT even a multiset match — real corruption)");
                sorted_class += 1;
            }
        }
        if sorted_class > 0 {
            eprintln!("=== LIGHTFOOT SORTED-CLASS LOUD: {sorted_class}/{sample} sampled rows are row-local \
                       permutations of the layer-0 CSR (edge multisets identical, order differs) — the \
                       gf_se _sorted.lfed class (CELL#3, protocol gf-se-v1); walk edge order = sorted ===");
        }
        eprintln!("[rabitq] LIGHTFOOT tripwire: {sample} nodes verified vs layer-0 CSR \
                  (deg_total={}, fnv={:016x})", t.deg_total, t.fnv);
        let engages = self.pq.is_some()
            || (self.m == 1 && self.levels.is_none())   // 1-bit gather arm
            || (self.m == 1 && self.levels.as_ref().map(|l| l.len()) == Some(4));
        if !engages {
            eprintln!("=== LIGHTFOOT WARNING: engine is NOT PQ / 1-bit / 2-bit-96B — \
                       the gather scoring arm will NOT engage; the flat array \
                       serves EDGES only, scoring falls to the ordinary \
                       dispatch ===");
        }
        self.lightfoot = Some(t);
    }

    /// GLASSFOOT G1 (gf_a, Stage A): arm the flat 64B-stride walk-code array
    /// (M4 one-line invariant). OATHS: Lightfoot flat-edge walk attached
    /// (the gf gather arm lives in the lf2b path), 2-bit mode (m==1, 4
    /// levels), stride a multiple of 64 (whole cache lines), codes.len() ==
    /// n*stride, payload bytes at row[..row_bytes] with zero pad beyond.
    /// TRIPWIRE (load-time, same class as set_lightfoot's): deterministic
    /// 256-row sampled equality vs the packed `codes` rows + full pad scan
    /// of those rows — the flat array must be CONTENT-IDENTICAL to the
    /// packed codes it shadows (G1 pairs OFF/ON with the same argv codes).
    pub fn set_gf_flat(&mut self, codes: Vec<u8>, stride: usize) {
        assert!(self.lightfoot.is_some(),
            "YP_GF_FLAT requires YP_LIGHTFOOT attached (the gf arm is the lf2b gather path)");
        assert!(self.m == 1 && self.levels.as_ref().map(|l| l.len()) == Some(4),
            "YP_GF_FLAT is a 2-bit single-rotation arm (m==1, 4 levels)");
        let n = self.nr.len();
        let rb = self.row_bytes();
        assert!(stride % 64 == 0 && stride >= rb,
            "gf stride must be a whole number of 64B lines >= row_bytes {rb}, got {stride}");
        assert_eq!(codes.len(), n * stride, "gf codes must be [N,{stride}]");
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let sample = n.min(256);
        let mut pad_bad = 0usize;
        for _ in 0..sample {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let i = (state % n as u64) as usize;
            assert_eq!(&codes[i * stride..i * stride + rb], &self.codes[i * rb..(i + 1) * rb],
                "GF FLAT ROW MISMATCH node {i}");
            if codes[i * stride + rb..(i + 1) * stride].iter().any(|&b| b != 0) {
                pad_bad += 1;
            }
        }
        assert_eq!(pad_bad, 0, "GF FLAT PAD NONZERO in {pad_bad}/{sample} sampled rows");
        // whole-array pad scan (pad is the only bytes this array adds —
        // verify ALL of it, the array exists precisely to make those bytes 0)
        for i in 0..n {
            if codes[i * stride + rb..(i + 1) * stride].iter().any(|&b| b != 0) {
                panic!("GF FLAT PAD NONZERO at row {i}");
            }
        }
        eprintln!("[gf] FLAT {stride}B-stride walk-code array ARMED: n={n} payload={rb}B \
                  (tripwire PASSED: {sample} rows == packed codes, full zero-pad scan)",);
        self.gf_flat = Some(GfFlat { codes, stride });
    }

    /// GLASSFOOT G3 (gf_c): the gf (flat+lightfoot) arm is armed — the gate
    /// uses this to decide whether prefetch-lead resolution / autotune
    /// applies at all (non-gf engine instances keep po=0 forever).
    pub fn gf_armed(&self) -> bool {
        self.gf_flat.is_some()
    }

    /// GF_P2 (2026-10-24): attach the per-vertex colocated edge+code array
    /// (env YP_P2_COLOC). OATHS: 2-bit single-rotation mode (the colocated
    /// code line is the 32B 2-bit payload), the engine is the Lightfoot
    /// flat-edge walk class. TRIPWIRE (load-time, same class as
    /// set_lightfoot / set_gf_flat): the coloc edge FNV + deg_total are
    /// re-verified in GfP2Coloc::load; HERE we additionally check a 256-row
    /// sampled equality of the inline code payloads vs the packed `codes`
    /// rows this engine was built with (the colocated code must be the SAME
    /// bytes the incumbent path scores) + the k/row geometry. The coloc
    /// becomes the SOLE layer-0 edge+code source (the walk resolves edges via
    /// lf_ref() and codes via code_array()); lfed/gf_flat are NOT attached on
    /// this path.
    pub fn set_gf_p2_coloc(&mut self, c: crate::gf_p2::GfP2Coloc) {
        assert!(self.m == 1 && self.levels.as_ref().map(|l| l.len()) == Some(4),
            "YP_P2_COLOC is a 2-bit single-rotation arm (m==1, 4 levels)");
        let n = self.nr.len();
        let rb = self.row_bytes();
        assert_eq!(c.n, n, "GF2C n {} != graph n {}", c.n, n);
        assert_eq!(rb, crate::gf_p2::CODE_PAYLOAD,
            "GF2C code payload {} != packed row_bytes {rb}", crate::gf_p2::CODE_PAYLOAD);
        assert!(self.lightfoot.is_none() && self.gf_flat.is_none(),
            "YP_P2_COLOC is the SOLE edge+code source; do not attach lfed/gf_flat with it");
        // 256-row sampled code equality vs the packed codes this engine owns.
        let view = c.codes_view();
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..256usize.min(n) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let i = (state % n as u64) as usize;
            let pay = &view[i * crate::gf_p2::ROW_BYTES
                ..i * crate::gf_p2::ROW_BYTES + rb];
            assert_eq!(pay, &self.codes[i * rb..(i + 1) * rb],
                "GF2C CODE MISMATCH node {i}");
        }
        eprintln!("[gf_p2] COLOC colocated edge+code array ARMED: n={n} k={} row={}B \
                   code_off={}B (tripwire PASSED: load FNVs + 256-row code==packed)",
                  c.k, crate::gf_p2::ROW_BYTES, crate::gf_p2::CODE_OFF);
        self.gf_p2_coloc = Some(c);
    }

    /// GF_P2: is the colocation the layer-0 source?
    pub fn gf_p2_coloc_armed(&self) -> bool {
        self.gf_p2_coloc.is_some()
    }

    /// GF_P2: the unified layer-0 edge source — the colocated array when
    /// armed, else the Lightfoot flat edge array. Bit-identical when OFF.
    #[inline(always)]
    fn lf_ref(&self) -> Option<crate::gf_p2::LfRef<'_>> {
        match &self.gf_p2_coloc {
            Some(c) => Some(crate::gf_p2::LfRef::C(c)),
            None => self.lightfoot.as_ref().map(crate::gf_p2::LfRef::F),
        }
    }

    /// GLASSFOOT G3 (gf_c): set the pop-time prefetch lead (0 = OFF). The
    /// POLICY (env override vs load-time autotune) lives in the gate — the
    /// engine stores the number. Relaxed atomic: written between query
    /// batches only; read once per scored block in the walk.
    pub fn set_gf_po(&self, po: usize) {
        self.gf_po.store(po, std::sync::atomic::Ordering::Relaxed);
    }

    #[inline(always)]
    fn gf_po(&self) -> usize {
        self.gf_po.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// GF_PF lever 2 (THP deployment on the flat champion chassis):
    /// byte ranges of the big walk arrays for MADV_HUGEPAGE — the
    /// LIGHTFOOT edge rows, the flat 64B-stride walk codes, and the
    /// layer-0 graph CSR edges (the three arrays the P1 attribution
    /// walks). Empty/absent arrays are simply not returned.
    pub fn thp_ranges(&self) -> Vec<(&'static str, *const u8, usize)> {
        let mut v: Vec<(&'static str, *const u8, usize)> = Vec::new();
        if let Some(lf) = &self.lightfoot {
            let (p, l) = lf.thp_range();
            v.push(("lfed_edge_rows", p, l));
        }
        if let Some(gf) = &self.gf_flat {
            if !gf.codes.is_empty() {
                v.push(("gf_flat_codes", gf.codes.as_ptr(), gf.codes.len()));
            }
        }
        for (li, l) in self.csr.iter().enumerate() {
            if !l.edges.is_empty() {
                let name: &'static str = match li {
                    0 => "graph_edges_l0",
                    1 => "graph_edges_l1",
                    _ => "graph_edges_lN",
                };
                v.push((name, l.edges.as_ptr() as *const u8, l.edges.len() * 4));
            }
        }
        v
    }

    /// est_L2 key with multi-P averaging: est_cos = mean_j (xbar_j · q'_j)/sv[j];
    /// xbar_j · q'_j = (2*set_sum_j - sum_qp_j)/sqrt(D). Ascending = nearer.
    /// With YP_LAMBDA > 0 returns the OPTIMISTIC explore key (rank - LAMBDA*spread)
    /// and caches the honest rank key in last_rank for the results heap.
    #[inline(always)]
    pub fn key(&self, i: usize, qq: &RqQuery) -> f32 {
        // ORDER MATTERS (council audit 2026-10-16): the exact control MUST be
        // checked first — a levels-file (2-bit) invocation silently shadowed
        // YP_F32_WALK and the "exact walk = 0.77" measurement was actually a
        // 2-bit estimator walk for half a day.
        if let Some(px) = &self.exact {
            let d = self.d;
            let mut s = 0f32;
            let base = i * d;
            for j in 0..d {
                s += px[base + j] * qq.q_raw[j];
            }
            // YP_COS=1: cosine walk key (1 - x.q/(|x||q|)) — hypothesis test
            // 2026-10-16: the f32 control walks with cosine and explores 12x more;
            // L2^2's norm-jitter term may be choking basin traversal. The WALK
            // metric need not equal the gt/verify metric (raw L2 stays the verify
            // basis in the gate).
            let k = if cos_on() {
                1.0 - s / (self.nr[i] * qq.nr_q + 1e-12)
            } else {
                self.exact_x2[i] - 2.0 * s
            };
            self.last_rank.set(k);
            return k;
        }
        // CODEC DUEL 1.5b: PQ4-ADC estimator — the doc's 48B row against the
        // per-query LUT (crown packed4 nibble convention: byte t holds subq
        // 2t in the LOW nibble, 2t+1 in the HIGH nibble — the packer's
        // layout, identical to pq_gather8's adc kernels). Same rank formula
        // as every arm: rank = nr2 - k_inv*nr_q*dot (k_inv = 2*nr rotated,
        // 2.0 raw — see set_pq).
        if let Some(_pq) = &self.pq {
            let row = &self.codes[i * 48..i * 48 + 48];
            let lut = qq.pq_lut.as_deref().expect("PQ key needs the prep LUT");
            let mut dot = 0f32;
            for t in 0..48usize {
                let b = row[t];
                dot += lut[2 * t * 16 + (b & 0x0F) as usize];
                dot += lut[(2 * t + 1) * 16 + (b >> 4) as usize];
            }
            let rank = self.nr2[i] - self.k_inv[i] * (qq.nr_q * dot);
            self.last_rank.set(rank);
            return rank;
        }
        if let Some(lv) = &self.levels {
            let row_b = self.row_bytes();
            let row = &self.codes[i * row_b..i * row_b + row_b];
            let qp = &qq.qp[..self.d];
            // GF_P2B (phase 2, gf-p2b-v1): YP_P2_1BIT=1 swaps the walk
            // estimator to the 1-bit sign dot (SAME rank formula
            // nr2 - k_inv*nr_q*dot; k_inv = 2*nr/sv — the batch arm feeds the
            // identical sign dot, so every heap key in the walk is one
            // estimator). DEFAULT OFF = the 2-bit dequant below, bit-identical.
            if crate::gf_p2b::gf_p2_1bit() {
                assert!(lv.len() == 4, "YP_P2_1BIT requires 2-bit mode (4 levels)");
                let dot1 = crate::gf_p2b::gf_p2b_key_1bit(&row[..32], qp,
                    qq.sum_qp[0], self.d);
                let rank = self.nr2[i] - self.k_inv[i] * (qq.nr_q * dot1);
                self.last_rank.set(rank);
                return rank;
            }
            let mut dot = 0f32;
            if lv.len() == 4 {
                // 2-bit: 4 dims per byte, MSB-first nibbles (96 or 64 bytes)
                for bi in 0..row_b {
                    let b = row[bi];
                    dot += lv[((b >> 6) & 3) as usize] * qp[bi * 4];
                    dot += lv[((b >> 4) & 3) as usize] * qp[bi * 4 + 1];
                    dot += lv[((b >> 2) & 3) as usize] * qp[bi * 4 + 2];
                    dot += lv[(b & 3) as usize] * qp[bi * 4 + 3];
                }
            } else {
                // 4-bit: 2 dims per byte, high nibble = dim 2*bi, low = dim 2*bi+1
                for bi in 0..row_b {
                    let b = row[bi];
                    dot += lv[((b >> 4) & 15) as usize] * qp[bi * 2];
                    dot += lv[(b & 15) as usize] * qp[bi * 2 + 1];
                }
            }
            let est_cos = dot / self.sv[i]; // single rotation: sv[i], not [i*m]
            let rank = self.nr2[i] - 2.0 * self.nr[i] * qq.nr_q * est_cos;
            self.last_rank.set(rank);
            return rank;
        }
        let n = self.nr.len();
        let inv_sqrt_d = (self.d as f32).sqrt().recip();
        let mut est_cos = 0f32;
        let mut cmin = f32::MAX;
        let mut cmax = f32::MIN;
        // SIZE-DIAL 1b: 1-bit rows may be 24/32/40/48 bytes (sub-1-bit
        // subsets); multi-P stays rotation-major 48/rotation.
        let row_b = self.row_bytes();
        for j in 0..self.m {
            let base = j * n * row_b + i * row_b;
            let row = &self.codes[base..base + row_b];
            let mut set_sum = 0f32;
            for (bi, &byte) in row.iter().enumerate() {
                let mut b = byte;
                while b != 0 {
                    let k = b.trailing_zeros() as usize; // k=0 -> LSB(0x01) -> dim 8*bi+7
                    set_sum += qq.qp[j * self.d + bi * 8 + (7 - k)];  // MSB k=7 -> dim 8*bi+0
                    b &= b - 1;
                }
            }
            let dot = 2.0 * set_sum - qq.sum_qp[j];
            let c = dot * inv_sqrt_d / self.sv[i * self.m + j];
            est_cos += c;
            if c < cmin { cmin = c; }
            if c > cmax { cmax = c; }
        }
        est_cos /= self.m as f32;
        let rank = self.nr2[i] - 2.0 * self.nr[i] * qq.nr_q * est_cos;
        self.last_rank.set(rank);
        if self.lambda > 0.0 {
            let spread_key = 2.0 * self.nr[i] * qq.nr_q * (cmax - cmin);
            rank - self.lambda * spread_key
        } else {
            rank
        }
    }

    pub fn debug_ep(&self) -> Option<usize> {
        self.enter_point
    }

    /// Scout-debug accessors for the CSR-misalignment canary (YP_DUMP_EDGES).
    pub fn debug_degree(&self, idx: usize) -> usize {
        self.edges_of(0, idx).len()
    }
    /// GLASSFOOT X0 autopsy: external id -> local index map (gt ids live in
    /// the external id space; the trace records external ids, this resolves
    /// the rare never-seen miss for an est-key evaluation).
    #[cfg(feature = "autopsy")]
    pub fn build_id_map(&self) -> std::collections::HashMap<u64, u32> {
        self.nodes.iter().enumerate().map(|(i, nd)| (nd.id, i as u32)).collect()
    }
    /// GLASSFOOT X0 autopsy: local index -> external id (degrees.csv).
    #[cfg(feature = "autopsy")]
    pub fn nodes_pub_id(&self, idx: usize) -> u64 {
        self.nodes[idx].id
    }
    /// GF_A3 (2026-10-25): the T3 payload-row binding tripwire — the landmark
    /// overlay stores (graph_local, payload_row) pairs; the loader verifies
    /// the engine's own external-id table agrees (wrong-map artifact class).
    pub(crate) fn a3_node_pub_id(&self, idx: usize) -> u64 {
        self.nodes[idx].id
    }
    /// GF_A3: the walk's code view + stride (same source the SC2 arms use).
    pub(crate) fn a3_code_array(&self) -> (&[u8], usize) {
        self.code_array()
    }
    pub fn debug_edges(&self, idx: usize, max: usize) -> Vec<u32> {
        self.edges_of(0, idx).iter().take(max).copied().collect()
    }

    /// Honest rank key for the last key() call (for the results heap under
    /// optimistic exploration). Falls back to the stored value.
    #[inline(always)]
    fn rank_key_of(&self, _i: usize, qq: &RqQuery) -> f32 {
        // recompute cheaply only when optimistic mode is off the cache is stale;
        // search_layer calls key() then rank_key_of() for the same node, so the
        // cache is fresh by construction.
        let _ = qq;
        self.last_rank.get()
    }

    /// YPFL topology loader — transcribed from bit_hnsw::load_ypfl
    /// (code-agnostic; arena and cached edge dists skipped).
    pub fn load_ypfl(&mut self, path: &str) -> std::io::Result<()> {
        use std::io::{Read, Seek, SeekFrom};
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
        let v = version[0];
        if v != 2 && v != 3 && v != 4 && v != 5 && v != 6 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("unsupported version {v}")));
        }
        let mut rd8 = |f: &mut std::fs::File, buf: &mut [u8; 8]| -> std::io::Result<usize> {
            f.read_exact(buf).map(|_| u64::from_le_bytes(*buf) as usize)
        };
        let _dim = rd8(&mut file, &mut buf8)?;
        let _m = rd8(&mut file, &mut buf8)?;
        let _efc = rd8(&mut file, &mut buf8)?;
        let _efs = rd8(&mut file, &mut buf8)?;
        let num_layers = rd8(&mut file, &mut buf8)?;
        let ep_raw = rd8(&mut file, &mut buf8)?;
        self.enter_point = if ep_raw == usize::MAX { None } else { Some(ep_raw) };
        let node_count = rd8(&mut file, &mut buf8)?;

        if v == 4 {
            let f16_len = rd8(&mut file, &mut buf8)?;
            file.seek(SeekFrom::Current((f16_len * 2) as i64))?;
        } else {
            let arena_len = rd8(&mut file, &mut buf8)?;
            file.seek(SeekFrom::Current((arena_len * 4) as i64))?;
        }

        let mut nodes = Vec::with_capacity(node_count);
        let mut csr: Vec<LayerCsr> = Vec::with_capacity(num_layers);
        if v == 2 {
            let mut layers: Vec<Vec<Vec<u32>>> = (0..num_layers)
                .map(|_| vec![Vec::new(); node_count])
                .collect();
            for idx in 0..node_count {
                file.read_exact(&mut buf8)?;
                let id = u64::from_le_bytes(buf8);
                let _off = rd8(&mut file, &mut buf8)?;
                nodes.push(RqNode { id });
                for layer in 0..num_layers {
                    file.read_exact(&mut buf4)?;
                    let count = u32::from_le_bytes(buf4) as usize;
                    let mut es = Vec::with_capacity(count);
                    for _ in 0..count {
                        file.read_exact(&mut buf4)?;
                        es.push(u32::from_le_bytes(buf4));
                        file.read_exact(&mut buf4)?; // cached f32 dist — skipped
                    }
                    layers[layer][idx] = es;
                }
            }
            for layer in layers {
                let total: usize = layer.iter().map(|e| e.len()).sum();
                let mut edges = Vec::with_capacity(total);
                let mut off = Vec::with_capacity(node_count + 1);
                off.push(0u32);
                for el in &layer {
                    edges.extend_from_slice(el);
                    off.push(edges.len() as u32);
                }
                csr.push(LayerCsr { edges, off });
            }
            return self.finish_load(nodes, csr, node_count);
        }

        for _ in 0..node_count {
            file.read_exact(&mut buf8)?;
            let id = u64::from_le_bytes(buf8);
            let _off = rd8(&mut file, &mut buf8)?;
            nodes.push(RqNode { id });
        }
        // MX1b: when YP_EARLY_STOP is set, retain the v3/v4/v5 cached
        // per-edge f32 dists for layer 0 to compute the certificate's
        // per-node max edge length (the design's qlut_max). This graph is
        // v3 = NO v5 edge-q section, so the dists are the ONLY edge-length
        // source — LOUD banner at computation. One transient Vec<f32>
        // (~E*4B) at load, dropped immediately after.
        let estop_collect = estop::margin().is_some();
        for li in 0..num_layers {
            let edges_len = rd8(&mut file, &mut buf8)?;
            let mut edges = Vec::with_capacity(edges_len);
            let mut edists: Vec<f32> = if estop_collect && li == 0 {
                Vec::with_capacity(edges_len)
            } else {
                Vec::new()
            };
            for _ in 0..edges_len {
                file.read_exact(&mut buf4)?;
                edges.push(u32::from_le_bytes(buf4));
                file.read_exact(&mut buf4)?; // cached f32 dist
                if estop_collect && li == 0 {
                    edists.push(f32::from_le_bytes(buf4));
                }
            }
            let mut off = Vec::with_capacity(node_count + 1);
            for _ in 0..=node_count {
                file.read_exact(&mut buf4)?;
                off.push(u32::from_le_bytes(buf4));
            }
            if estop_collect && li == 0 {
                let t0 = std::time::Instant::now();
                let mut emax = vec![0f32; node_count];
                for u in 0..node_count {
                    let (s, e) = (off[u] as usize, off[u + 1] as usize);
                    let mut mx = 0f32;
                    for d in &edists[s..e] {
                        if *d > mx { mx = *d; }
                    }
                    emax[u] = mx;
                }
                let nzero = emax.iter().filter(|&&v| v == 0.0).count();
                let emean = emax.iter().sum::<f32>() / node_count as f32;
                let mut esort = emax.clone();
                esort.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
                eprintln!("[yp-estop] LOUD: graph has NO v5 edge-q section — per-node max edge length computed from v{} CACHED per-edge f32 dists (layer 0, E={}, {:.1}s, {} zero-dist nodes, emax mean={:.4} p50={:.4} p99={:.4} max={:.4})",
                    v, edges_len, t0.elapsed().as_secs_f64(), nzero,
                    emean, esort[node_count/2], esort[node_count*99/100], esort[node_count-1]);
                self.estop_emax = emax;
            }
            // the on-disk table carries the true final entry (v3/v5 writers
            // emit n+1 offs; an earlier transcription synthesized it instead,
            // silently leaving the reader 4 bytes short of the section end —
            // harmless until the v5 trailer needed the true position).
            assert_eq!(off[node_count] as usize, edges.len(), "ypfl off[n] != E");
            csr.push(LayerCsr { edges, off });
        }
        // P40 (block 7): v5 trailer — per-layer u8 edge-distance bytes parallel
        // to each layer's edge array, then the trailing f32 scale
        // (float_hnsw save_v5/load layout, verbatim; loaded ALWAYS when present
        // but read by the walk ONLY under YP_PRUNE=1, so v5 files walk
        // bit-identically to v3 when the gate is off). SUNBIRD CCL (gf_sb,
        // 2026-10-22): v6 = the SAME trailer plus the certified-construction
        // extension (layer-0 escape role bytes + bound-slack bytes, see below).
        if v == 5 || v == 6 {
            let mut edge_q: Vec<Vec<u8>> = Vec::with_capacity(num_layers);
            for l in &csr {
                let q_len = rd8(&mut file, &mut buf8)?;
                if q_len != l.edges.len() {
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                        format!("v5 edge_q length mismatch: {q_len} vs edges {}", l.edges.len())));
                }
                let mut q = vec![0u8; q_len];
                file.read_exact(&mut q)?;
                edge_q.push(q);
            }
            file.read_exact(&mut buf4)?;
            let edge_q_scale = f32::from_le_bytes(buf4);
            let edge_q_lut: Vec<f32> = (0..256u32)
                .map(|b| (b as f32 * edge_q_scale + edge_q_scale).sqrt())
                .collect();
            self.edge_q = edge_q;
            self.edge_q_scale = edge_q_scale;
            self.edge_q_lut = edge_q_lut;
            // MX1b: v5 edge-q present — the certificate's per-node max edge
            // length comes from the P40 LUT (design's primary source).
            if estop_collect && !self.edge_q.is_empty() {
                let t0 = std::time::Instant::now();
                let l = &self.edge_q[0];
                let lut = &self.edge_q_lut;
                let off0 = &csr[0].off;
                let mut emax = vec![0f32; node_count];
                for u in 0..node_count {
                    let (s, e) = (off0[u] as usize, off0[u + 1] as usize);
                    let mut mx = 0f32;
                    for &b in &l[s..e] {
                        let d = lut[b as usize];
                        if d > mx { mx = d; }
                    }
                    emax[u] = mx;
                }
                eprintln!("[yp-estop] LOUD: per-node max edge length from v5 edge-q LUT (layer 0, E={}, {:.1}s)",
                    l.len(), t0.elapsed().as_secs_f64());
                self.estop_emax = emax;
            }
        }
        // SUNBIRD CCL (gf_sb, 2026-10-22): v6 certified-construction trailer.
        // Layer 0 only: u64 role_len (== layer-0 E) | u8 role[E] (0 = normal
        // edge, 1/2/3 = certified escape ring) | f32 slack_scale | u8 slack[E]
        // (quantized bound_margin of escape edges, 0 = normal). Written by
        // ~/yp_ann/scripts/gf_sb_ccl_build.py; format doc:
        // gf_sift_bq8_r32_l400_h2ssg_ccl.manifest.json. Read ALWAYS when
        // present; consumed by NO walk path yet (the delivery replay is
        // table-driven; the O(1) kernel compare is Stage-2 work), so v6
        // files walk bit-identically to the same topology without it.
        if v == 6 {
            let e0 = csr[0].edges.len();
            let role_len = rd8(&mut file, &mut buf8)?;
            if role_len != e0 {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                    format!("v6 role length mismatch: {role_len} vs edges {e0}")));
            }
            let mut role = vec![0u8; e0];
            file.read_exact(&mut role)?;
            file.read_exact(&mut buf4)?;
            let slack_scale = f32::from_le_bytes(buf4);
            let mut slack = vec![0u8; e0];
            file.read_exact(&mut slack)?;
            self.edge_role = role;
            self.edge_slack_scale = slack_scale;
            self.edge_slack = slack;
        }
        self.finish_load(nodes, csr, node_count)
    }

    fn finish_load(&mut self, nodes: Vec<RqNode>, csr: Vec<LayerCsr>, node_count: usize)
        -> std::io::Result<()>
    {
        if node_count * self.m * self.row_bytes() != self.codes.len() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("graph n={node_count} != codes n={}",
                    self.codes.len() / (self.row_bytes() * self.m))));
        }
        self.nodes = nodes;
        // 2026-11-11 council fix (results-integrity seat P1, AMENDED same day):
        // the engine returns EXTERNAL ids (nodes[idx].id) and every downstream
        // consumer (exact re-score, prefetch, norms, RESDUMP) addresses payload
        // by that external id — so identity ids are NOT required; BIJECTIVITY
        // onto 0..n-1 IS (a duplicate or out-of-range id would silently score
        // wrong rows, recall collapses looking like a bad index). The champion
        // lightfoot graph itself carries a non-identity permutation — the
        // first assert version (identity) loudly refused the real recipe;
        // this weaker invariant is the one the scoring code assumes.
        let n = self.nodes.len();
        if let Some(id) = self.nodes.iter().find(|nd| nd.id >= n as u64).map(|nd| nd.id) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("graph id {id} out of range 0..{n}")));
        }
        let mut seen = vec![false; n];
        if let Some(id) = self.nodes.iter()
            .map(|nd| nd.id as usize)
            .find(|&i| std::mem::replace(&mut seen[i], true))
            .map(|i| i as u64)
        {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("duplicate graph id {id}")));
        }
        self.csr = csr;
        Ok(())
    }

    #[inline(always)]
    fn row_bytes(&self) -> usize {
        // SIZE-DIAL: derive from the codes buffer — 48 (1-bit), 64 or 96
        // (2-bit), 192 (4-bit), rotation-major m*48 for multi-P 1-bit.
        self.codes.len() / (self.nr.len() * self.m)
    }

    #[inline(always)]
    fn edges_of(&self, layer: usize, idx: usize) -> &[u32] {
        let l = &self.csr[layer];
        &l.edges[l.off[idx] as usize..l.off[idx + 1] as usize]
    }

    /// NGT-qg style exploration slack (YP_TAU, key units; default 0 = classic).
    fn explore_tau() -> f32 {
        static TAU: OnceLock<f32> = OnceLock::new();
        *TAU.get_or_init(|| std::env::var("YP_TAU").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0))
    }


    /// P32: greedy descent with carried key.
    fn greedy_closest(&self, ep: usize, level: usize, qq: &RqQuery) -> usize {
        let mut curr = ep;
        let mut key = self.key(curr, qq);
        let mut changed = true;
        while changed {
            changed = false;
            for &to in self.edges_of(level, curr) {
                let k2 = self.key(to as usize, qq);
                if k2 < key {
                    curr = to as usize;
                    key = k2;
                    changed = true;
                    break;
                }
            }
        }
        curr
    }

    /// Signed search_layer walk (P29/P30-f32/P36/P39 transcribed).
    fn search_layer(&self, ep: usize, level: usize, qq: &RqQuery, ef: usize)
        -> Vec<(usize, f32)>
    {
        let ef = ef.max(1);
        let n = self.nodes.len();
        #[cfg(feature = "prof")]
        {
            prof::bump(&prof::QUERIES, 1);
            let walk = std::time::Instant::now();
            // R1 dispatch: YP_REPLICA=1 -> glass flat pool + admission prefetch
            let r = if replica_on() {
                with_visited(n, |visited, gen|
                    self.search_layer_body::<FlatPool>(ep, level, qq, ef, visited, gen))
            } else {
                with_visited(n, |visited, gen|
                    self.search_layer_body::<MinHeap4>(ep, level, qq, ef, visited, gen))
            };
            sweep::flush();
            // gf_mr1 S1: per-pop full-cost record flush + per-query sidecar
            // (walk_ns from the search_layer clock above; drain from the body).
            poplog::flush_q(walk.elapsed().as_nanos() as u64, r.len());
            // GLASSFOOT G3 (gf_c): per-chunk covered/uncovered probe flush
            // (same per-query contract as the block-13 sweeper).
            gfsw::flush();
            // MX3 (block 28): per-pop mid-walk trace flush (rep 0 rows only).
            mx3::flush();
            // MX1 (block 27): per-query sidecar (pops, K100 bits) alongside the
            // sweeper flush. out is ascending by key; out[99] = 100th-smallest
            // rank key of the final band = the gate's band anchor.
            evt::flush_q(r.len(), r.get(99).map(|&(_, k)| k.to_bits()).unwrap_or(u32::MAX));
            #[cfg(feature = "prof")]
            hdrprobe::flush();
            // GF_P1 P3: per-lane prefix probe flush (bin rows + .meta).
            #[cfg(feature = "prof")]
            gf_p1probe::flush();
            if prof::enabled() {
                prof::WALK_NS.fetch_add(walk.elapsed().as_nanos() as u64,
                    std::sync::atomic::Ordering::Relaxed);
            }
            return r;
        }
        #[cfg(not(feature = "prof"))]
        {
            if replica_on() {
                with_visited(n, |visited, gen|
                    self.search_layer_body::<FlatPool>(ep, level, qq, ef, visited, gen))
            } else {
                with_visited(n, |visited, gen|
                    self.search_layer_body::<MinHeap4>(ep, level, qq, ef, visited, gen))
            }
        }
    }

    /// Walk body, extracted from search_layer so the YP_PROF instrumentation
    /// can be COMPILE-gated (cfg(feature = "prof")) without duplicating this
    /// code. The runtime-gated variant (branchy prof::now()/add() sites in the
    /// hot loop) measurably wrecked codegen: ~1.85x walk, paired-verified
    /// 2026-10-17 (~/yp_ann/logs/b5_s4cur_ab.log). NEVER reintroduce
    /// runtime-gated timers into the default build.
    #[inline]
    fn search_layer_body<P: CandPool>(&self, ep: usize, level: usize, qq: &RqQuery,
                                      ef: usize, visited: &mut [u32], gen: u32)
        -> Vec<(usize, f32)>
    {
        // SUNBIRD-CORE (Track A SC0, 2026-10-24): the staged batch eval loop
        // — the wholesale layer-0 walk replacement, env-gated YP_CORE=1.
        // DEFAULT OFF = one predictable branch, champion bit-exact by
        // construction. Autopsy builds never dispatch (the X0/SB tracers
        // live inside the champion body below). Unsupported configs get a
        // loud one-shot note and fall through. See sc_core.rs module doc.
        #[cfg(not(feature = "autopsy"))]
        if sc_core::on() {
            if let Some(out) = sc_core::dispatch(self, ep, level, qq, ef, visited, gen) {
                return out;
            }
        }
        {
            // R1: candidates queue is monomorphized MinHeap4 (YP_REPLICA
            // unset — original path) or FlatPool (YP_REPLICA=1, glass M2
            // structure + M1 admission prefetch). Results pool stays MinHeap4
            // (documented deviation — see FlatPool doc).
            let mut candidates = P::with_capacity(ef, self.ypt3.as_ref());
            // MR0 (gf_mr0): results pool is MinHeap4 (YP_MR_TOPK unset —
            // banked best-key semantics) or TopEf (YP_MR_TOPK=1 — textbook
            // top-ef worst-key semantics). See ResPool docs.
            let mut results = ResPool::with_capacity(ef);
            let d0 = self.key(ep, qq);
            let r0 = self.rank_key_of(ep, qq);
            candidates.push(pack_key(d0, ep as u32));
            results.push(pack_key(r0, ep as u32));
            visited[ep] = gen;
            #[cfg(feature = "autopsy")]
            {
                // GLASSFOOT X0: the entry node is pop-seq 0's implicit
                // evaluation (worst0 = +inf: the heap is not full).
                autopsy::set_parent(ep as u32, u32::MAX);
                let eext = self.nodes[ep].id;
                if autopsy::has_target(eext) {
                    autopsy::note_seen(eext as u32, u32::MAX, 0, r0, f32::INFINITY);
                    autopsy::res_inc(eext as u32);
                }
            }

            // MOAT MX1b: certified 1-hop early stop. DEFAULT-BUILD, runtime-
            // gated on YP_EARLY_STOP=<margin>; None = current behavior
            // bit-identically. P1 requires edge pruning OFF (checked loudly
            // in arm()); level-0 only (emax is a layer-0 table).
            let mut cert = if level == 0 {
                estop::arm(self.nodes.len(), self.rv.as_deref(), &self.estop_emax,
                    prune_enabled())
            } else {
                None
            };
            if let Some(c) = cert.as_mut() {
                c.note_admit(r0);
            }

            // GLASSFOOT X1 (gf_x1): multi-entry seeding — ep plus K-1 extra
            // entries in the SAME pools (see GfX1Entries doc). OFF (k==1) is
            // a single branch; armed only at layer 0 with ef headroom.
            let gf_x1 = gf_x1_entries();
            if level == 0 && gf_x1.k > 1 && ef > gf_x1.k {
                let want = gf_x1.k - 1;
                let nloc = self.nodes.len();
                let mut seeded = 0usize;
                let mut seed_one = |e: usize,
                                    candidates: &mut P,
                                    results: &mut ResPool,
                                    visited: &mut [u32],
                                    gen: u32,
                                    cert: &mut Option<estop::Cert>,
                                    seeded: &mut usize| {
                    if e >= nloc || visited[e] == gen {
                        return; // collision with ep or an earlier entry
                    }
                    let de = self.key(e, qq);
                    let re = self.rank_key_of(e, qq);
                    candidates.push(pack_key(de, e as u32));
                    results.push(pack_key(re, e as u32));
                    visited[e] = gen;
                    if let Some(c) = cert.as_mut() {
                        c.note_admit(re);
                    }
                    #[cfg(feature = "autopsy")]
                    {
                        autopsy::set_parent(e as u32, u32::MAX);
                        let eext = self.nodes[e].id;
                        if autopsy::has_target(eext) {
                            autopsy::note_seen(eext as u32, u32::MAX, 0, re, f32::INFINITY);
                            autopsy::res_inc(eext as u32);
                        }
                    }
                    *seeded += 1;
                };
                if let Some(ids) = &gf_x1.ids {
                    for &e in ids.iter() {
                        if seeded >= want { break; }
                        seed_one(e as usize, &mut candidates, &mut results,
                                 visited, gen, &mut cert, &mut seeded);
                    }
                } else {
                    // CHEAP variant: ep's top-(K-1) layer-0 neighbor ring
                    // (same edge source as the walk — lightfoot when armed).
                    let ledges: &[u32] = match (&self.lightfoot, self.ypt3.as_ref()) {
                        (Some(l), _) => l.edges(ep),
                        (None, Some(y)) => y.edges(ep),
                        (None, None) => self.edges_of(level, ep),
                    };
                    for &e in ledges.iter() {
                        if seeded >= want { break; }
                        seed_one(e as usize, &mut candidates, &mut results,
                                 visited, gen, &mut cert, &mut seeded);
                    }
                }
                if seeded < want {
                    eprintln!("[gf_x1] WARNING: requested {} extra entries, seeded only {}",
                        want, seeded);
                }
            }

            let mut pop_count = 0usize;
            // MOAT MX3 (block 28, prof-only): mid-walk signal instrumentation.
            // mx3_armed = trace (YP_MX3_LOG) or live-rule validation (YP_MX3_STOP).
            // Observer-only for the trace; the stop rule is a separate shrink-only
            // break evaluated at pop end. All locals dead unless armed.
            #[cfg(feature = "prof")]
            let mx3_armed = mx3::on() || mx3::stop::on();
            #[cfg(feature = "prof")]
            let mx3_trace = mx3::on();
            #[cfg(feature = "prof")]
            let mx3_min_pops: usize = std::env::var("YP_MX3_MINPOPS")
                .ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            #[cfg(feature = "prof")]
            let mut mx3_admits = 0u32;
            #[cfg(feature = "prof")]
            let mut mx3_evals = 0u64;
            #[cfg(feature = "prof")]
            let mut mx3_vt_admits = 0u32;
            #[cfg(feature = "prof")]
            let mut mx3_vt_heap = 0u32;
            #[cfg(feature = "prof")]
            let mx3_k: usize = match mx3::stop::rule() {
                mx3::stop::Rule::AdmitRate(k, _) => k.clamp(1, 16),
                _ => 16,
            };
            #[cfg(feature = "prof")]
            let mut mx3_ring = [0u32; 16];
            #[cfg(feature = "prof")]
            let mut mx3_ring_len = 0usize;
            let dpw = dualpop_width();
            let mut step_words = [0u64; 4];
            // DUAL-POP (b27): 'walk labels the step loop so the per-pop
            // `break`s (terminal pop, MX3 rule stop, MX1b certificate stop)
            // and the batch path's `continue` unwind a width-W step exactly
            // as the sequential walk unwinds one pop. OFF (dpw==1) pops one
            // word per step — the original structure.
            'walk: while !candidates.is_empty() {
                // Pop the step's set FIRST and freeze it: top-W at step start,
                // processed in pop order REGARDLESS of admissions during the
                // step (the sequential walk's guarantee — a candidate admitted
                // better than v does not displace v; v is still expanded next).
                let mut step_n = 0usize;
                while step_n < dpw {
                    if candidates.is_empty() { break; }
                    #[cfg(feature = "prof")]
                    {
                        let tpp = poplog::now();
                        step_words[step_n] = prof::timed(&prof::POP_NS, || candidates.pop());
                        poplog::acct(poplog::POP, tpp);
                    }
                    #[cfg(not(feature = "prof"))]
                    { step_words[step_n] = candidates.pop(); }
                    step_n += 1;
                }
                if step_n == 0 { break; }
                if dualpop_pushback() {
                    // Guard diagnostic: expand only the step's best pop; the
                    // runner-ups go BACK into the heap and re-compete with
                    // new admissions — sequential semantics, batched pops.
                    if step_n > 1 {
                        for wi in 1..step_n {
                            candidates.push(step_words[wi]);
                        }
                    }
                    step_n = 1;
                } else if dpw >= 2 {
                    // Issue ALL W record loads BEFORE the first expansion.
                    // No explicit prefetch needed: these are DEMAND LOADS —
                    // the CPU's memory-level parallelism keeps them in flight
                    // while expansion 1 runs its preamble. (A pop that turns
                    // out terminal never loads its record in the sequential
                    // walk; a wasted load here is timing-only, unobservable
                    // in results/counters.) Prof-trace note: EVT/MX3 read
                    // candidates.peek() per pop, so their frontier column for
                    // a step's 2nd..Wth pops reflects the frozen step set,
                    // not the sequential stream — observation-only logs, no
                    // effect on the walk.
                    let y3e = if level == 0 { self.ypt3.as_ref() } else { None };
                    let lfe = if level == 0 { self.lightfoot.as_ref() } else { None };
                    for wi in 0..step_n {
                        let idx = unpack_node(step_words[wi]) as usize;
                        let e: &[u32] = match (lfe, y3e) {
                            (Some(l), _) => l.edges(idx),
                            (None, Some(y)) => y.edges(idx),
                            (None, None) => self.edges_of(level, idx),
                        };
                        if let Some(&w0) = e.first() {
                            std::hint::black_box(w0);
                        }
                        // Fused-record arm: also touch block 0's first word —
                        // the record's code bytes live past the edge table.
                        if let Some(y) = y3e {
                            if y.nblocks(idx) > 0 {
                                if let Some(&b0) = y.block_raw(idx, 0).first() {
                                    std::hint::black_box(b0);
                                }
                            }
                        }
                    }
                }
                for _si in 0..step_n {
                let cword = step_words[_si];
                let cd = unpack_key(cword);
                let cidx = unpack_node(cword);
                // MX1 (block 27): capture the post-pop / pre-expansion key state
                // for the EVT certificate trace. Pure observation (prof+YP_EVT_LOG
                // only); every value is read, nothing is pushed or skipped.
                #[cfg(feature = "prof")]
                let mut evt_pop = evt::begin_pop(cd,
                    candidates.peek().map(unpack_key),
                    unpack_key(results.peek().unwrap()), results.len());
                // BUILDER BLOCK 26 (CLASS-1, cfg yp_burn): publish-on-pop —
                // ONE Relaxed atomic store into the SPSC ring (see burn.rs).
                // Placed BEFORE the terminal-pop break so burners get the
                // maximum lead; walker logic is otherwise untouched and the
                // walk result stays bit-identical (burners only READ).
                // Unarmed cost: one relaxed load + predictable branch (~1ns).
                // Compiled out entirely without the feature.
                #[cfg(feature = "yp_burn")]
                let bseq = crate::burn::publish(cidx);
                #[cfg(feature = "prof")]
                prof::bump(&prof::POPS, 1);
                pop_count += 1;
                #[cfg(feature = "prof")]
                let t0pre = prof::now();
                #[cfg(feature = "prof")]
                let tpl_pre = poplog::now();
                // MOAT M2: the sweeper takes its OWN per-pop timestamp when
                // armed (YP_SWEEP_LOG) — it must not require YP_PROF=1, which
                // would enable the whole phase-timer apparatus in a timed
                // gate run (the ~2x-codegen lesson). Zero cost when disarmed.
                #[cfg(feature = "prof")]
                let t0sw = if sweep::on() { Some(std::time::Instant::now()) } else { None };
                // gf_mr1 S1: per-pop full-cost record — own clock + record
                // reset (armed on YP_POPLOG only; observation-only).
                #[cfg(feature = "prof")]
                let t0pl = poplog::begin_pop();
                // BLOCK 13 (SWEEPER): the popped node's tcoloc block byte-range
                // [off*3072, off[n+1]*3072) — the address the page-warmth
                // analysis keys on. u64::MAX sentinel when no tcoloc block.
                #[cfg(feature = "prof")]
                let (sw_o0, sw_o1): (u64, u64) = if let (Some(l), 0) = (&self.lightfoot, level) {
                    // LIGHTFOOT: the popped node's fixed edge-row byte range
                    // (the address the page-warmth analysis keys on).
                    ((cidx as u64) * (l.k as u64) * 4, (cidx as u64 + 1) * (l.k as u64) * 4)
                } else {
                    match (&self.tcoloc, level) {
                    (Some(tc), 0) => {
                        let i = cidx as usize;
                        ((tc.off[i] as u64) * tc.blk as u64,
                         (tc.off[i + 1] as u64) * tc.blk as u64)
                    }
                    _ => (u64::MAX, u64::MAX),
                    }
                };
                if poptrace_enabled() && pop_count <= 40 {
                    eprintln!("[trace] pop#{} node={} key={:+.4} q={:.0} results={}/{} worst={:+.4} queue={}",
                        pop_count, cidx, cd, qq.nr_q, results.len(), ef,
                        results.peek().map(unpack_key).unwrap_or(f32::NAN), candidates.len());
                }
                if results.len() >= ef && cd > unpack_key(results.peek().unwrap()) {
                    // MX1 (block 27): the TERMINAL break pop IS logged (it is the
                    // actual walk end; ma stays at the no-admission sentinel).
                    #[cfg(feature = "prof")]
                    evt::log(evt_pop, pop_count, cidx);
                    // MOAT MX3: the terminal pop is also a trace row (walk end).
                    #[cfg(feature = "prof")]
                    if mx3_trace {
                        mx3::log_pop(pop_count, results.len(), ef,
                            unpack_key(results.peek().unwrap()),
                            candidates.peek().map(unpack_key), 0, mx3_evals, 0,
                            mx3_vt_heap);
                    }
                    break 'walk;
                }
                #[cfg(feature = "autopsy")]
                {
                    // GLASSFOOT X0: expanding-pop record. theta is the
                    // results-worst AFTER this pop passed the terminal check
                    // and BEFORE its expansion — exactly the worst0 the pop's
                    // first admission block will read.
                    let pext = match autopsy::parent_of(cidx) {
                        Some(pl) if pl != u32::MAX => self.nodes[pl as usize].id as u32,
                        _ => u32::MAX, // search entry node (or pre-autopsy admit)
                    };
                    autopsy::note_pop(pop_count, self.nodes[cidx as usize].id as u32,
                        pext, cd, unpack_key(results.peek().unwrap()), results.len());
                }
                // SUNBIRD Stage-1 DELIVERY REPLAY (gf_sb, cfg autopsy):
                // stall-fired certified-escape detours. ARMED only when
                // YP_SB_ESCAPE_TABLE is set; the OFF guard (feature compiled,
                // env unset) must equal the champion counters bit-exactly.
                // Semantics: sb module doc (honest admission = the sweep's
                // exact res_ok/cand_ok predicates; honest continuation — the
                // walk proceeds v -> ... -> t through v's normal expansion).
                #[cfg(feature = "autopsy")]
                {
                    if sb::armed() {
                        let th_now = unpack_key(results.peek().unwrap());
                        if sb::note_theta(th_now) {
                            if let Some(list) = sb::escapes(cidx) {
                                let tau = Self::explore_tau();
                                let worst0 = th_now;
                                let len0 = results.len();
                                let mut nres = 0usize;
                                for &(v, ring) in &list {
                                    let v = v as usize;
                                    if v >= self.nodes.len() || visited[v] == gen {
                                        continue;
                                    }
                                    let rk = self.key(v, qq);
                                    let cur = len0 + nres;
                                    let res_ok = cur < ef || rk < worst0;
                                    let cand_ok = cur < ef || rk < worst0 + tau;
                                    if !res_ok && !cand_ok { continue; }                                    // real-theta certification (P40/MX1b slack)
                                    let cert_rt = match self.rv.as_ref() {
                                        Some(rv) => {
                                            let e = prune_m() * PRUNE_EPS0 * rv[v]
                                                * self.k_inv[v] * qq.nr_q;
                                            let bm = (th_now - rk) - e;
                                            if bm >= prune_m() * e { 1 } else { 0 }
                                        }
                                        None => -1,
                                    };
                                    let vext = self.nodes[v].id;
                                    if cand_ok {
                                        candidates.push(pack_key(rk, v as u32));
                                        autopsy::set_parent(v as u32, cidx);
                                        visited[v] = gen;
                                        sb::FIRE_CAND.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    }
                                    if res_ok {
                                        results.push(pack_key(rk, v as u32));
                                        nres += 1;
                                        if let Some(c) = cert.as_mut() {
                                            c.note_admit(rk);
                                        }
                                        sb::FIRE_RES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                        if sb::note_delivery(vext) && sb::trunc() {
                                            sb::TRUNC_STOPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                            // Oracle-B truncation: every gt10
                                            // target delivered — stop the walk.
                                            // MR0: textual len-based eviction
                                            // (identical pops on the Heap arm).
                                            while results.len() > ef {
                                                results.pop();
                                            }
                                            break 'walk;
                                        }
                                    }
                                    sb::FIRES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    sb::FIRE_CERT_RT.fetch_add(
                                        if cert_rt == 1 { 1 } else { 0 }, std::sync::atomic::Ordering::Relaxed);
                                    if std::env::var("YP_SB_FIRE_LOG").is_ok() {
                                        let qi = sb::current_qi();
                                        sb::log_fire(&format!(
                                            "{},{},{},{},{},{:.4},{:.4},{},{},{}",
                                            qi, pop_count, self.nodes[cidx as usize].id,
                                            vext, ring, th_now, rk,
                                            cand_ok as u8, res_ok as u8, cert_rt));
                                    }
                                }
                                // MR0: textual len-based eviction (identical
                                // pops on the Heap arm).
                                while results.len() > ef {
                                    results.pop();
                                }
                            }
                        }
                    }
                }
                #[cfg(feature = "prof")]
                {
                    mx3_admits = 0;
                    mx3_vt_admits = 0;
                }
                // BUILDER BLOCK 9 (YPT3): with fused records attached, the
                // layer-0 edge slice comes from the record (same edge bytes
                // as the CSR — the guard is hops/evals bit-identical); upper
                // layers keep the CSR. Default (ypt3 unset): unchanged path.
                let y3 = if level == 0 { self.ypt3.as_ref() } else { None };
                // LIGHTFOOT (b27): flat edge array. When armed it is the
                // layer-0 edge source — the gate attaches it INSTEAD of ypt3
                // (the two layouts never coexist; YP_YPT3 is ignored).
                // GF_P2: the layer-0 edge source — colocated array when armed
                // (YP_P2_COLOC), else the Lightfoot flat edge array. The
                // LfRef exposes the same fixed-row edge interface either way.
                let lf = if level == 0 { self.lf_ref() } else { None };
                let cedges: &[u32] = match (lf, y3) {
                    (Some(l), _) => l.edges(cidx as usize),
                    (None, Some(y)) => y.edges(cidx as usize),
                    (None, None) => self.edges_of(level, cidx as usize),
                };
                if hops_enabled() {
                    crate::float_hnsw::HOPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    // EDGE_HOPS is accounted AFTER edge processing (below):
                    // pruned edges never enter the walk, so evals = deg - pruned.
                }
                if !cedges.is_empty() {
                    unsafe { prefetch(cedges.as_ptr()) };
                }
                // Scalar-path code prefetch: only meaningful when the batch kernel
                // is NOT doing the reads (tcoloc unset). In the tcoloc batch path
                // the codes come from tc.blocks — prefetching self.codes here was a
                // dead write (the wrong array) for every pop since layer 1.
                if self.tcoloc.is_none() && self.ypt3.is_none() {
                    // GLASSFOOT G1: address the SAME array the gather scores
                    // (packed codes, or the flat M4 array when armed) — a
                    // prefetch of the other layout would warm dead bytes.
                    let (carr, cstride) = self.code_array();
                    for &to in cedges.iter().take(4) {
                        unsafe { prefetch(carr.as_ptr().add(to as usize * cstride)) };
                    }
                }
                // P40 (block 7): NGT-qg triangle-bound edge pruning (env
                // YP_PRUNE=1 AND a v5 edge-q section AND 2-bit r_v bounds).
                // Gate off => `prune` false => zero reads, walk bit-identical.
                let prune_on = prune_enabled();
                let mut prune = prune_on && level < self.edge_q.len()
                    && !self.edge_q[level].is_empty();
                if prune_on && !prune {
                    prune_warn("YP_PRUNE=1 but the loaded graph has no v5 edge-distance section (not a v5 file)");
                }
                if prune && self.rv.is_none() {
                    prune_warn("YP_PRUNE=1 but 1-bit mode has no r_v (est-error eps unavailable)");
                    prune = false;
                }
                let qb: &[u8] = if prune {
                    let l = &self.edge_q[level];
                    let s = self.csr[level].off[cidx as usize] as usize;
                    let e = self.csr[level].off[cidx as usize + 1] as usize;
                    &l[s..e]
                } else { &[] };
                // KEY-SPACE BASIS, made explicit (the walk keys are est_L2 in
                // raw-L2 basis: key = ||q-x||^2 - ||q||^2). The triangle bound
                // needs TRUE squared L2 on both sides, so nr_q^2 is added back
                // to BOTH du and f. EST-KEY SOUNDNESS: ||q-v|| >= sqrt(du) -
                // sqrt(d(u,v)) is MONOTONE INCREASING in sqrt(du), so the safe
                // direction is a LOWER du: exact_key(u) >= cd - eps_u (eps is
                // the band's two-sided |est-exact| bound), hence
                //   du_cons = max(0, cd - eps_u) + nr_q^2.
                // (cd + eps_u — a plausible-looking "conservative" choice —
                // OVERSTATES du and prunes sound candidates: UNSOUND.)
                // eps_u = PRUNE_M*eps0*(rv/sv)*2*nr*nr_q = PRUNE_M*eps0*rv*k_inv*nr_q
                // — the SAME per-candidate slack the YP_BAND certifier banks.
                // Quantizer side: qlut[b] = sqrt(b*scale+scale) >= sqrt(d(u,v))
                // (rq2_edgebytes guarantee, verified over all E edges).
                // t = sqrt(du_cons) - qlut[b]; t > 0 && t*t >= f + nr_q^2 =>
                // ||q-v||^2 >= f => v cannot be in the results top-ef: skip it
                // with NO visited-mark, NO eval, NO admission. The tcoloc block
                // of the POPPED node is still read (its codes were fetched for
                // the surviving lanes anyway) — the saving is downstream pops.
                let nq2 = qq.nr_q * qq.nr_q;
                let (sdu, f_l2, mut npruned) = if prune && results.len() >= prune_floor() {
                    let u = cidx as usize;
                    let eps_u = prune_m() * PRUNE_EPS0 * self.rv.as_ref().unwrap()[u]
                        * self.k_inv[u] * qq.nr_q;
                    let du = (cd - eps_u).max(0.0) + nq2;
                    let f = unpack_key(results.peek().unwrap()) + nq2;
                    (du.sqrt(), f, 0u64)
                } else {
                    (0.0f32, f32::INFINITY, 0u64)
                };
                let qlut = &self.edge_q_lut;
                // Layer-1 YPT2 batch path (spec §5.1): score all lanes of all
                // blocks with the NEON kernel, then admit verbatim. Guards:
                // level 0 only, 2-bit mode, optimistic-lambda off (spread 0 at
                // m==1 so k == rk, but belt-and-braces per spec §5.3).
                // BUILDER BLOCK 23 (D2): 1-bit batch arm — m==1, no levels;
                // blocks from a YPT1 1536B tcoloc OR a SIZE-DIAL v3 record at
                // a 1-bit lane width; the kernel consumes (qp, sum_qp) directly
                // from the query prep (no table build needed at 1 bit; sub-48B
                // lanes get the permuted qp + stored-dims-only sum_qp from
                // prep — see set_sub_rank).
                // SIZE-DIAL 1b: the 1-bit arm accepts any v3 1-bit record
                // width (24/32/40/48B — sub-1-bit lanes are dim-subsampled
                // codes with the SAME block layout at lane_bytes*32 bytes).
                let y3_lb1 = y3.map(|y| y.version == 3
                        && matches!(y.lane_bytes, 24 | 32 | 40 | 48))
                    .unwrap_or(false);
                // LIGHTFOOT (b27): 2-bit gather arm — the flat edge array is
                // attached AND the 2-bit query prep exists. In any other
                // engine mode the flat array still serves EDGES (exact
                // layout, load-time tripwire) but scoring falls through to
                // the ordinary dispatch; set_lightfoot prints the loud note.
                // CODEC DUEL 1.5b (b27): two more flat-layout scoring arms —
                //   lf_pq: PQ4-ADC engine (pq_gather8 over 48B nibble rows)
                //   lf1b:  1-bit engine (rq1_gather8 over 48B sign-bit rows —
                //          arm A of REGISTRY_CODEC_20261020; sub-48B 1-bit
                //          rows ride the same dispatcher at their width)
                let lf_pq = lf.is_some() && self.pq.is_some();
                let lf1b = lf.is_some() && self.pq.is_none()
                    && self.m == 1 && self.levels.is_none();
                let lf2b = lf.is_some() && self.pq.is_none() && qq.prep2.is_some();
                // GLASSFOOT G3 (gf_c): (c) edge-row prefetch on candidates-
                // heap insert (glass graph_po). Resolved once per pop; the
                // per-admission cost when disarmed is one bool test.
                let pfgraph = pfgraph_on() && lf.is_some();
                let bit1 = self.m == 1 && self.levels.is_none()
                    && !lf2b && !lf1b && !lf_pq
                    && (y3_lb1
                        || self.tcoloc.as_ref().map(|t| t.blk == 1536).unwrap_or(false));
                let batch = level == 0
                    && self.lambda == 0.0
                    && (qq.prep2.is_some() || bit1 || lf1b || lf_pq)
                    && (self.tcoloc.is_some() || y3.is_some()
                        || lf2b || lf1b || lf_pq);
                // BLOCK 15: bytes actually read from tcoloc blocks this pop
                // (3072 per non-skipped block; 0 for visited-skipped blocks
                // under YP_VSKIP=1) — fed to the sweeper CSV's fetched_bytes.
                let mut fetched_bytes = 0u64;
                if batch {
                    let tc = self.tcoloc.as_ref();
                    // D2: prep2 is 2-bit-only; the 1-bit arm reads (qp, sum_qp)
                    // straight off the query. Unwrapped only on the 2-bit path.
                    let prep_opt = qq.prep2.as_ref();
                    let deg = cedges.len();
                    let tau = Self::explore_tau();
                    // GF_P1 P3: bound-certified lane screen hoist. Default
                    // build, runtime-gated (YP_GF_SCREEN>0); OFF = one env
                    // read + a false branch per pop. Fires only on the lf2b
                    // champion arm with a FULL results pool (the admit-all
                    // early walk is left untouched — the B15 lesson) and is
                    // conservative by construction: results' worst key is
                    // non-increasing over the walk, so the pop-entry worst0
                    // bounds every later block-entry gate of this pop.
                    // GF_P2B: never screen under the 1-bit estimator (bands
                    // are 2-bit-calibrated — the loud disarm warning below).
                    let gfscr = gf_p1::armed() && lf2b && prep_opt.is_some()
                        && results.len() >= ef && !crate::gf_p2b::gf_p2_1bit();
                    if gf_p1::armed() && (!lf2b || prep_opt.is_none()) {
                        gf_p1::disarm_warn(
                            "YP_GF_SCREEN armed outside the lf2b+prep2 champion arm");
                    }
                    // GF_P2B (phase 2): the P3 screen bands are 2-bit-calibrated
                    // (max-UCB over the rq2 per-group tables). Under YP_P2_1BIT
                    // the estimator is the sign dot — the bands are UNSOUND.
                    // Hard-disarm with a loud banner rather than silently score
                    // a mixed walk (the gate runs the screen OFF on both arms).
                    if gf_p1::armed() && crate::gf_p2b::gf_p2_1bit() {
                        gf_p1::disarm_warn(
                            "YP_GF_SCREEN + YP_P2_1BIT: screen bands are 2-bit-calibrated — UNSOUND for the 1-bit estimator");
                    }
                    #[cfg(feature = "prof")]
                    if gfscr && (gf_p1::z() > 0.0) {
                        // stat band: calibrate the suffix sigma once (first
                        // query's tables — labeled; the offline replay
                        // recomputes exact per-run sigmas).
                        let pre = prep_opt.unwrap();
                        let (ccar, ccst) = self.code_array();
                        gf_p1::calib_sig(pre, ccar, ccar.len() / ccst.max(1), ccst,
                            pre.groups);
                    }
                    let gfscr_pre = if gfscr { prep_opt } else { None };
                    let gfscr_worst0 = if gfscr {
                        unpack_key(results.peek().unwrap())
                    } else { 0.0 };
                    let gfscr_z = gf_p1::z();
                    let gfscr_sub = if gfscr {
                        let p = gfscr_pre.unwrap();
                        gf_p1::suffix_ub(p, p.groups)
                    } else { 0.0 };
                    let gfscr_mn = if gfscr && gfscr_z > 0.0 {
                        gf_p1::mn_prefix(gfscr_pre.unwrap())
                    } else { 0.0 };
                    let (gfscr_carr, gfscr_cstride) = if gfscr {
                        self.code_array()
                    } else { (&[][..], 0) };
                    #[cfg(feature = "prof")]
                    prof::add(&prof::PREAMBLE_NS, t0pre);
                    #[cfg(feature = "prof")]
                    poplog::acct(poplog::PRE, tpl_pre);
                    #[cfg(feature = "prof")]
                    let t0blk = prof::now();
                    #[cfg(feature = "prof")]
                    let tpl_blk = poplog::now();
                    // LIGHTFOOT: the fixed K x u32 edge row is read on EVERY
                    // pop — including chunks whose scoring vskip skips (pass A
                    // must see the edges to mark visited). The champion arm's
                    // record-edge bytes are not counted separately (they live
                    // inside the fused record), so counting the row here is
                    // the conservative, symmetric-enough accounting; gathered
                    // code bytes are added per non-skipped chunk below.
                    if lf2b { fetched_bytes += (lf.map(|l| l.k()).unwrap_or(64) as u64) * 4; }
                    // YPT3: block count comes from the record's deg (the
                    // fused blocks are indexed per-node, no global off table).
                    // CODEC DUEL 1.5b: the flat-layout arms (lf1b/lf_pq, like
                    // lf2b) chunk the popped node's edge row by 32 — no
                    // tcoloc/record block table exists for them.
                    let nblk = if lf2b || lf1b || lf_pq {
                        deg.div_ceil(32)
                    } else {
                        match y3 {
                            Some(y) => y.nblocks(cidx as usize),
                            None => (tc.unwrap().off[cidx as usize + 1] - tc.unwrap().off[cidx as usize]) as usize,
                        }
                    };
                    for b in 0..nblk {
                        // NOTE (2026-10-17): block-entry 3KB prefetch was TESTED
                        // here (24 prfm before the kernel) = +3.4% noise, NOT kept.
                        // BLOCK 15 restructure: pass A (demand sweep) runs BEFORE
                        // the block fetch. If every lane is already visited (and
                        // P40 prunes nothing), the block body is dead demand —
                        // pass 1 would discard every dot. With YP_VSKIP=1 the
                        // fetch + kernel are skipped (BIT-IDENTICAL, see
                        // vskip_enabled docs); pass A still applies the prune and
                        // visited marks in the original order so all counters and
                        // heap state evolve exactly as before. With nlive>0 the
                        // kernel runs unchanged over all 32 lanes (dots for
                        // pad/visited lanes computed and discarded exactly as
                        // before) and pass B ranks only the live lanes — the
                        // live list is lane-ascending, so rk values, sort input
                        // order, and admits are identical.
                        let mut live: [u32; 32] = [0; 32];
                        let mut nlive = 0usize;
                        for lane in 0..(deg - 32 * b).min(32) {
                            let t = cedges[32 * b + lane] as usize;
                            if prune {
                                // P40: triangle-bound prune BEFORE the
                                // visited-mark / eval / admission (unchanged).
                                let tt = sdu - qlut[qb[32 * b + lane] as usize];
                                if tt > 0.0 && tt * tt >= f_l2 {
                                    npruned += 1;
                                    continue;
                                }
                            }
                            // GF_P1 P3: certified screen BEFORE the
                            // visited-mark / eval / admission (the prune's
                            // own position and order). ACT skips ride the
                            // EDGE_HOPS "evals that fed the walk"
                            // convention as PRUNED; shadow counts only.
                            if gfscr && visited[t] != gen {
                                gf_p1::CONSIDERED.fetch_add(1,
                                    std::sync::atomic::Ordering::Relaxed);
                                let ki = self.k_inv[t] * qq.nr_q;
                                if ki > 0.0 {
                                    let dthr_c = (self.nr2[t]
                                        - (gfscr_worst0 + tau)) / ki;
                                    if dthr_c.is_finite() {
                                        let p = gfscr_pre.unwrap();
                                        let pre = gf_p1::prefix(p,
                                            gfscr_carr, gfscr_cstride, t);
                                        let ub = if gfscr_z > 0.0 {
                                            let (sm, ss) = gf_p1::calib_sig(
                                                p, gfscr_carr, gfscr_cstride,
                                                gfscr_carr.len() / gfscr_cstride.max(1),
                                                p.groups);
                                            pre + gfscr_mn + sm
                                                + gfscr_z as f64 * ss
                                        } else {
                                            pre + gfscr_sub
                                        };
                                        if ub < dthr_c as f64 {
                                            gf_p1::CERT_SKIP.fetch_add(1,
                                                std::sync::atomic::Ordering::Relaxed);
                                            if gf_p1::shadow() {
                                                // count-only: lane keeps its
                                                // visited-mark + eval + admit
                                            } else {
                                                gf_p1::ACT_SKIP.fetch_add(1,
                                                    std::sync::atomic::Ordering::Relaxed);
                                                npruned += 1;
                                                continue;
                                            }
                                        }
                                    }
                                }
                            }
                            if visited[t] != gen {
                                visited[t] = gen;
                                live[nlive] = lane as u32;
                                nlive += 1;
                            }
                        }
                        let skip_blk = nlive == 0 && vskip_enabled()
                            && !debug_batch_enabled();
                        if skip_blk {
                            fetched_bytes += 0;
                            VSKIP_BLOCKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if !VSKIP_BANNER.swap(true, std::sync::atomic::Ordering::Relaxed) {
                                eprintln!("[yp-vskip] ARMED: visited-only block skip fired (pop_count={pop_count})");
                            }
                            continue;
                        }
                        let tc_blk = y3.map(|y| y.lane_bytes * 32)
                            .or_else(|| tc.map(|t| t.blk)).unwrap_or(3072);
                        if !lf2b { fetched_bytes += tc_blk as u64; }
                        let mut dots = [0f32; 32];
                        // YPT3: block bytes come from the SAME fused record as
                        // the edges (builder-verified byte-identical to the
                        // YPT2 block for this node); YPT2/YPT1: standalone file.
                        // block2: the 2-bit block view, kept for the prof-only
                        // hdrprobe prefix instrumentation (2-bit units; the
                        // 1-bit arm skips hdrprobe entirely).
                        let mut block2: Option<&[u8; 3072]> = None;
                        if lf_pq {
                            // CODEC DUEL 1.5b arm B: PQ4-ADC gather — the live
                            // lanes in chunks of 8 from the flat [N,48] nibble
                            // pack, scored by crown's adc8 gather-ADC kernels
                            // against the per-query LUT (prep). Chunk padding
                            // duplicates a live lane; the duplicate's dot is
                            // discarded (the pad-lane class, unobservable).
                            let lut = qq.pq_lut.as_deref()
                                .expect("lightfoot PQ arm needs the prep LUT");
                            fetched_bytes += (nlive as u64) * 48;
                            let mut ci = 0usize;
                            while ci < nlive {
                                let cnt = (nlive - ci).min(8);
                                let mut docs8 = [0u32; 8];
                                for j in 0..cnt {
                                    docs8[j] = cedges[32 * b + live[ci + j] as usize];
                                }
                                let mut d8 = [0f32; 8];
                                unsafe { pq_gather8(&self.codes, lut, &docs8, &mut d8) };
                                for j in 0..cnt {
                                    dots[live[ci + j] as usize] = d8[j];
                                }
                                ci += cnt;
                            }
                        } else if lf1b {
                            // CODEC DUEL 1.5b arm A: 1-bit RaBitQ gather — the
                            // rq1_batch32 estimator over gathered 48B sign-bit
                            // rows (chunk-of-8, pad discarded; the sub-width
                            // 1-bit lanes ride rq1_gather8_disp at row width).
                            let row_b = self.row_bytes();
                            fetched_bytes += (nlive as u64) * (row_b as u64);
                            let mut ci = 0usize;
                            while ci < nlive {
                                let cnt = (nlive - ci).min(8);
                                let mut docs8 = [0u32; 8];
                                for j in 0..cnt {
                                    docs8[j] = cedges[32 * b + live[ci + j] as usize];
                                }
                                let mut d8 = [0f32; 8];
                                unsafe { rq1_gather8_disp(row_b, &self.codes,
                                    &qq.qp, qq.sum_qp[0], &docs8, &mut d8, self.d) };
                                for j in 0..cnt {
                                    dots[live[ci + j] as usize] = d8[j];
                                }
                                ci += cnt;
                            }
                        } else if lf2b {
                            // LIGHTFOOT (b27): gather-score the live lanes in
                            // chunks of 8 from the flat [N,96] codes array —
                            // glass's exact eval pattern on our estimator.
                            // Chunk padding duplicates a live lane; the
                            // duplicate's dot is discarded (the batch kernel's
                            // pad-lane class, unobservable by construction).
                            // GLASSFOOT G1 (gf_a): with the flat 64B-stride
                            // array armed (YP_GF_FLAT=1) the SAME gather reads
                            // the M4-stride array at row stride 64 (content-
                            // identical rows, tripwire-verified at attach) —
                            // one whole cache line per vertex.
                            let prep = prep_opt.expect("lightfoot 2-bit requires prep2");
                            let (carr, cstride) = self.code_array();
                            // GF_P2: the colocated code line is 64B (M4) even
                            // though the kernel row stride is 320B (edges+code
                            // in one row) — account the TOUCHED line (64B/lane),
                            // not the whole row. gf_flat stride IS its line
                            // (64B) and packed row_bytes IS its line (32B), so
                            // only the coloc stride over-counts.
                            let code_line = if self.gf_p2_coloc.is_some() {
                                crate::gf_p2::CODE_LINE
                            } else { cstride };
                            fetched_bytes += (nlive as u64) * (code_line as u64);
                            // GLASSFOOT G3 (gf_c): pop-time neighbor-code
                            // prefetch — glass M1/SearchImpl2 on the flat
                            // chassis (THE hinge cell; DESIGN §3 L2).
                            //   po = 0 (default, YP_GF_PFPO=0): the chunk
                            //   loop is TEXTUALLY the pre-G3 gather —
                            //   bit-identical, zero new behavior.
                            //   po > 0: (a) the block's unvisited neighbors
                            //   are STAGED (id order) into the 64B-aligned
                            //   GfEdgeBuf before scoring; (b) while scoring
                            //   staged lane j, the ONE 64B code line (the
                            //   whole M4 record) of staged lane j+po is
                            //   prefetched — pipelined across the staged
                            //   scan. Fixed-width flat rows: NO off[] load
                            //   per issue (R1 cause (a) designed out); every
                            //   staged lane is scored THIS pop: ~100%
                            //   consumption (R1 cause (b) designed out).
                            // Both are side-effect-free: docs8 values, chunk
                            // order, and every counter evolve exactly as the
                            // unstaged path (YP_DUMP_RES FNV per-query
                            // pairing is the arbiter at every po arm).
                            let po = self.gf_po();
                            let mut edge_buf = GfEdgeBuf([0u32; 32]);
                            if po > 0 {
                                for j in 0..nlive {
                                    edge_buf.0[j] = cedges[32 * b + live[j] as usize];
                                }
                            }
                            // gf_mr1 S1: kernel-eval timing for the champion
                            // arm (lf2b gather8s chunk loop — the OTHER kernel
                            // arms carry their own poplog timers).
                            #[cfg(feature = "prof")]
                            let gsw = gfsw::on();
                            #[cfg(feature = "prof")]
                            let tkl8 = poplog::now();
                            let mut ci = 0usize;
                            while ci < nlive {
                                let cnt = (nlive - ci).min(8);
                                let mut docs8 = [0u32; 8];
                                #[cfg(feature = "prof")]
                                let tc0 = if gsw { Some(std::time::Instant::now()) } else { None };
                                if po > 0 {
                                    for j in 0..cnt {
                                        docs8[j] = edge_buf.0[ci + j];
                                    }
                                    // (b) code-line prefetch, po staged-lanes
                                    // ahead of the gather, 1 line per lane.
                                    let hi = (ci + po + cnt).min(nlive);
                                    for j in (ci + po)..hi {
                                        unsafe {
                                            prefetch(carr.as_ptr()
                                                .add(edge_buf.0[j] as usize * cstride))
                                        };
                                    }
                                } else {
                                    for j in 0..cnt {
                                        docs8[j] = cedges[32 * b + live[ci + j] as usize];
                                    }
                                }
                                let mut d8 = [0f32; 8];
                                // GF_P2B (phase 2, gf-p2b-v1): YP_P2_1BIT=1
                                // scores the block with the 1-bit sign dot on
                                // the SAME code_array (stride-aware; signs
                                // extracted in-kernel — SAME payload bytes read,
                                // so on-chassis fetched bytes are unchanged).
                                // The admission rank formula is untouched;
                                // key() (entry/tail) runs the identical sign
                                // dot — one estimator in the walk. DEFAULT
                                // OFF = the rq2_gather8s call, bit-identical.
                                if crate::gf_p2b::gf_p2_1bit() {
                                    unsafe { crate::gf_p2::gf_p2_bit1_dot8(
                                        carr, &qq.qp, qq.sum_qp[0],
                                        &docs8, &mut d8, self.d, cstride) };
                                } else {
                                let gg = prep.groups; // NATIVEd: row bytes = d/4
                                unsafe { rq2_gather8s(&prep.tables[..gg * 64],
                                    &prep.scales[..gg], prep.sum_mn,
                                    carr, &docs8, &mut d8, gg, cstride) };
                                }
                                for j in 0..cnt {
                                    dots[live[ci + j] as usize] = d8[j];
                                }
                                #[cfg(feature = "prof")]
                                gfsw::log(pop_count, b as u64, (ci / 8) as u64,
                                    if po > 0 && ci >= po { 1u8 } else { 0u8 },
                                    tc0, nlive as u64);
                                ci += cnt;
                            }
                            #[cfg(feature = "prof")]
                            poplog::acct(poplog::KEVAL, tkl8);
                        } else if bit1 {
                            // YPT3 sub-48B/48B: block bytes from the fused
                            // record at the record's lane width; YPT1 tcoloc:
                            // the standalone 1536B block (48B lanes).
                            let (block, lb): (&[u8], usize) = match y3 {
                                Some(y) if y3_lb1 =>
                                    (y.block_raw(cidx as usize, b), y.lane_bytes),
                                _ => {
                                    let tc = tc.expect("YPT1 tcoloc");
                                    let base = (tc.off[cidx as usize] as usize + b) * 1536;
                                    (&tc.blocks[base..base + 1536], 48)
                                }
                            };
                            #[cfg(feature = "prof")]
                            {
                                let tkl = poplog::now();
                                prof::timed(&prof::EVAL_NS, || unsafe {
                                    rq1_batch32_disp(lb, block, &qq.qp, qq.sum_qp[0], &mut dots, self.d) });
                                poplog::acct(poplog::KEVAL, tkl);
                            }
                            #[cfg(not(feature = "prof"))]
                            unsafe { rq1_batch32_disp(lb, block, &qq.qp, qq.sum_qp[0], &mut dots, self.d) };
                        } else {
                        let prep = prep_opt.expect("2-bit batch requires prep2");
                        if let Some(y) = y3 {
                            if y.version == 3 && y.lane_bytes == 64 {
                                // SIZE-DIAL 64B row: 2048B block + width
                                // dispatcher kernel (NEON aarch64; scalar on
                                // x86 — RUNS-UNTESTED label inside).
                                let raw = y.block_raw(cidx as usize, b);
                                unsafe { rq2_batch32_disp(64,
                                    &prep.tables[..64 * 64], &prep.scales[..64],
                                    prep.sum_mn, raw, &mut dots) };
                            } else {
                            let block: &[u8; 3072] = y.block(cidx as usize, b);
                            block2 = Some(block);
                            #[cfg(feature = "prof")]
                            {
                                let tkl = poplog::now();
                                prof::timed(&prof::EVAL_NS, || unsafe { rq2_batch32(&prep.tables, &prep.scales, prep.sum_mn, block, &mut dots) });
                                poplog::acct(poplog::KEVAL, tkl);
                            }
                            #[cfg(not(feature = "prof"))]
                            unsafe { rq2_batch32(&prep.tables, &prep.scales, prep.sum_mn, block, &mut dots) };
                            }
                        } else {
                        let block: &[u8; 3072] = {
                            let tc = tc.unwrap();
                            let base = (tc.off[cidx as usize] as usize + b) * 3072;
                            tc.blocks[base..base + 3072]
                                .try_into().expect("YPT2 block size")
                        };
                        block2 = Some(block);
                        #[cfg(feature = "prof")]
                        {
                            let tkl = poplog::now();
                            prof::timed(&prof::EVAL_NS, || unsafe { rq2_batch32(&prep.tables, &prep.scales, prep.sum_mn, block, &mut dots) });
                            poplog::acct(poplog::KEVAL, tkl);
                        }
                        #[cfg(not(feature = "prof"))]
                        unsafe { rq2_batch32(&prep.tables, &prep.scales, prep.sum_mn, block, &mut dots) };
                        }
                        }
                        #[cfg(feature = "prof")]
                        prof::bump(&prof::BLOCKS, 1);
                        #[cfg(feature = "prof")]
                        poplog::nblk();
                        // Track A step 2 (council spec Q2): deferred batch admission.
                        // Pass 1 — visited-check + rank all lanes up front so the
                        // random visited/nr2/k_inv loads issue back-to-back (OoO
                        // overlap) instead of serializing on heap pushes; Pass 2 —
                        // ascending sort; Pass 3 — single admit sweep with early
                        // break; results eviction deferred to block end.
                        // SEMANTIC DELTA (tau=0 ⇒ strictly looser, only-more-
                        // exploration): admission within a block uses the block-
                        // ENTRY `worst0`; the pre-change code evicted mid-block,
                        // so its `worst` could DROP during the block. Post-change
                        // therefore admits a few nodes per block that pre-change
                        // rejected (rk in [worst_mid, worst0)): recall can only
                        // rise; eval count may rise a few % (guard: ≤5% vs
                        // 607,740 baseline edge_evals @ ef2048).
                        let mut adm: [(f32, u32); 32] = [(f32::NAN, 0); 32];
                        let mut nad = 0usize;
                        // BLOCK 15 probe scaffolding (prof-only): worst0/tau are
                        // block-entry values — the heap is untouched by pass 1,
                        // so reading them here equals the post-pass-1 values.
                        #[cfg(feature = "prof")]
                        let worst0_pre = unpack_key(results.peek().unwrap());
                        #[cfg(feature = "prof")]
                        hdrprobe::begin_block(worst0_pre, tau, qq.nr_q,
                            results.len() as f32,
                            (deg - 32 * b).min(32) as f32, pop_count as f32,
                            deg as f32, b as f32);
                        // GF_P1 P3: per-lane prefix probe row (lf2b arm; the
                        // flat-array prefix layout — hdrprobe's block-major
                        // layout does not exist in this arm).
                        #[cfg(feature = "prof")]
                        if lf2b && gf_p1probe::enabled() {
                            gf_p1probe::begin_block(worst0_pre, tau, qq.nr_q,
                                results.len() as f32,
                                (deg - 32 * b).min(32) as f32, pop_count as f32,
                                deg as f32, b as f32);
                            if b == 0 {
                                let pr = prep_opt.unwrap();
                                gf_p1probe::note_meta(pr.groups, pr.sum_mn,
                                    &pr.scales, &pr.mn);
                            }
                        }
                        #[cfg(feature = "prof")]
                        let t0v = prof::now();
                        #[cfg(feature = "prof")]
                        let tpl_v = poplog::now();
                        // Pass B: rank the live lanes only (see pass A above).
                        // MOAT M2 (fused-record v2): when the attached YPT3
                        // file is version 2, each 3072B code block is followed
                        // by a 256B lane-metadata unit — 32 x (f32 nr2,
                        // f32 k_inv) verbatim copies of the engine-formula
                        // values for the lane's neighbor (pads duplicate lane
                        // 0's neighbor). Reading them from the record we just
                        // fetched removes the two random per-admitted-lane
                        // loads into the ~11MB nr2/k_inv arrays. The match is
                        // hoisted out of the lane loop (branch per block, not
                        // per lane). LAYOUT-ONLY substitution: the stored
                        // values are bit-identical copies, so rk, sort order,
                        // admits, and every counter evolve exactly as the
                        // array path (builder rq2_ypt5 + the set_ypt3
                        // metadata tripwire are the enforcement).
                        let fused_meta: Option<&[[f32; 2]; 32]> = match y3 {
                            Some(y) if y.version >= 2 => Some(y.lane_meta(cidx as usize, b)),
                            _ => None,
                        };
                        #[cfg(feature = "autopsy")]
                        // GLASSFOOT X0: block-entry results-worst for the seen
                        // events (the heap is untouched by pass B, so this
                        // equals the sweep's worst0 below).
                        let ap_worst0 = unpack_key(results.peek().unwrap());
                        for &lraw in live.iter().take(nlive) {
                            let lane = lraw as usize;
                            let t = cedges[32 * b + lane] as usize;
                            {
                                // dots[lane] IS the decoded dot: the per-group
                                // mn offsets are baked into the table
                                // quantization and restored by the kernel's
                                // sum_mn epilogue (dot = s*(u01+u23) offsets
                                // cancel exactly). Do NOT subtract sum_mn —
                                // that double-counts the offset (2026-10-16
                                // misdiagnosis, cost ~0.05-0.27 recall).
                                // MOAT M2: fused v2 records read the (nr2,
                                // k_inv) pair from the record's lane-metadata
                                // unit; every other layout keeps the engine
                                // arrays. Both arms compute the identical f32
                                // expression on bit-identical values.
                                let rk = match fused_meta {
                                    Some(meta) => {
                                        let [m2, ki2] = meta[lane];
                                        m2 - ki2 * (qq.nr_q * dots[lane])
                                    }
                                    None => self.nr2[t] - self.k_inv[t] * (qq.nr_q * dots[lane]),
                                };
                                // BLOCK 15 probe (prof-only): record dot, partial
                                // prefixes over the first G in {1,4,16,32} groups
                                // (= dims 4/16/64/128), and the admission
                                // thresholds in dot units. Pure observation.
                                // MOAT M2 scaffolding fix: the acc computation
                                // below feeds ONLY hdrprobe (documented as
                                // runtime-gated on YP_HDRPROBE_LOG); running it
                                // whenever the prof feature is compiled in adds
                                // ~32 table lookups per live lane to EVERY
                                // prof build, diluting paired deltas. Gate the
                                // whole block on the probe being actually armed.
                                #[cfg(feature = "prof")]
                                if !bit1 && lf2b && hdrprobe::enabled() {
                                    let prep = prep_opt.expect("hdrprobe is 2-bit-only");
                                    let block = block2.expect("hdrprobe needs the 2-bit block");
                                    const GB: [usize; 4] = [1, 4, 16, 32];
                                    let mut acc = [0f32; 4];
                                    let mut mnacc = [0f32; 4];
                                    for g in 0..32 {
                                        let c = block[g * 32 + lane];
                                        let tb = &prep.tables[g * 64..g * 64 + 64];
                                        let i01 = (c >> 4) as usize;
                                        let i23 = (c & 15) as usize;
                                        let u01 = (((tb[i01] as u16) << 4)
                                            | (tb[16 + i01] as u16)) as f32;
                                        let u23 = (((tb[32 + i23] as u16) << 4)
                                            | (tb[48 + i23] as u16)) as f32;
                                        let v = prep.scales[g] * (u01 + u23);
                                        for bb in 0..4 {
                                            if g < GB[bb] {
                                                acc[bb] += v;
                                                mnacc[bb] += prep.mn[g];
                                            }
                                        }
                                    }
                                    let ki = self.k_inv[t] * qq.nr_q;
                                    let dthr = |thr: f32| if ki > 0.0 {
                                        (self.nr2[t] - thr) / ki
                                    } else {
                                        f32::NEG_INFINITY
                                    };
                                    hdrprobe::lane(dots[lane],
                                        acc[0] + 2.0 * mnacc[0],
                                        acc[1] + 2.0 * mnacc[1],
                                        acc[2] + 2.0 * mnacc[2],
                                        acc[3] + 2.0 * mnacc[3],
                                        dthr(worst0_pre + tau),
                                        dthr(worst0_pre),
                                        lane as f32);
                                }
                                // GF_P1 P3: lf2b prefix probe lane — prefixes
                                // read from the flat code array at the lane's
                                // own row (t*cstride+g), G in {4,8,16,24}
                                // groups, dot-comparable (+2*mn convention).
                                #[cfg(feature = "prof")]
                                if lf2b && gf_p1probe::enabled() {
                                    let prep = prep_opt.expect("gf_p1probe needs prep2");
                                    let (carr, cstride) = self.code_array();
                                    const GB: [usize; 4] = [4, 8, 16, 24];
                                    let mut acc = [0f32; 4];
                                    let mut mnacc = [0f32; 4];
                                    let base = t * cstride;
                                    for g in 0..24 {
                                        let c = carr[base + g];
                                        let tb = &prep.tables[g * 64..g * 64 + 64];
                                        let i01 = (c >> 4) as usize;
                                        let i23 = (c & 15) as usize;
                                        let u01 = (((tb[i01] as u16) << 4)
                                            | tb[16 + i01] as u16) as f32;
                                        let u23 = (((tb[32 + i23] as u16) << 4)
                                            | tb[48 + i23] as u16) as f32;
                                        let v = prep.scales[g] * (u01 + u23);
                                        for bb in 0..4 {
                                            if g < GB[bb] {
                                                acc[bb] += v;
                                                mnacc[bb] += prep.mn[g];
                                            }
                                        }
                                    }
                                    let ki = self.k_inv[t] * qq.nr_q;
                                    let dthr = |thr: f32| if ki > 0.0 {
                                        (self.nr2[t] - thr) / ki
                                    } else {
                                        f32::NEG_INFINITY
                                    };
                                    gf_p1probe::lane(dots[lane],
                                        acc[0] + 2.0 * mnacc[0],
                                        acc[1] + 2.0 * mnacc[1],
                                        acc[2] + 2.0 * mnacc[2],
                                        acc[3] + 2.0 * mnacc[3],
                                        dthr(worst0_pre + tau),
                                        dthr(worst0_pre),
                                        lane as f32);
                                }
                                if debug_batch_enabled() && pop_count <= 3 && lane < 3 {
                                    let lv0 = self.levels.as_ref().map(|l| l[0]).unwrap_or(0.0);
                                    let sum_mn = qq.prep2.as_ref().map(|pr| pr.sum_mn).unwrap_or(qq.sum_qp[0]);
                                    eprintln!("[dbatch] pop#{pop_count} lane{lane} t={t} dot_est={:+.6} sum_mn={:+.6} rk={:+.6} scalar_key={:+.6} qp0={:+.6} lv0={:+.6} nr2={:+.4} k_inv={:+.4}",
                                        dots[lane], sum_mn, rk, self.key(t, qq),
                                        qq.qp[0], lv0, self.nr2[t], self.k_inv[t]);
                                }
                                adm[nad] = (rk, t as u32);
                                nad += 1;
                                #[cfg(feature = "autopsy")]
                                if autopsy::has_target(self.nodes[t as usize].id) {
                                    // GLASSFOOT X0: first (only) evaluation of
                                    // a gt10 target as a live lane of this
                                    // block.
                                    autopsy::note_seen(self.nodes[t as usize].id as u32,
                                        self.nodes[cidx as usize].id as u32, pop_count, rk, ap_worst0);
                                }
                            }
                        }
                        #[cfg(feature = "prof")]
                        prof::add(&prof::VISIT_NS, t0v);
                        #[cfg(feature = "prof")]
                        poplog::acct(poplog::VISIT, tpl_v);
                        #[cfg(feature = "prof")]
                        let t0s = prof::now();
                        #[cfg(feature = "prof")]
                        let tpl_s = poplog::now();
                        adm[..nad].sort_unstable_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
                        #[cfg(feature = "prof")]
                        prof::add(&prof::SORT_NS, t0s);
                        #[cfg(feature = "prof")]
                        poplog::acct(poplog::SORT, tpl_s);
                        #[cfg(feature = "prof")]
                        let t0a = prof::now();
                        #[cfg(feature = "prof")]
                        let tpl_a = poplog::now();
                        let len0 = results.len();
                        let worst0 = unpack_key(results.peek().unwrap());
                        let mut nres = 0usize;
                        for &(rk, t) in adm.iter().take(nad) {
                            let cur = len0 + nres;
                            let res_ok = cur < ef || rk < worst0;
                            let cand_ok = cur < ef || rk < worst0 + tau;
                            #[cfg(feature = "autopsy")]
                            if autopsy::has_target(self.nodes[t as usize].id) {
                                // GLASSFOOT X0: the sweep's EXACT admission
                                // predicates for a gt10 target at this moment
                                // (placed before the ascending break so the
                                // boundary candidate is recorded too).
                                autopsy::note_admit(self.nodes[t as usize].id as u32,
                                    self.nodes[cidx as usize].id as u32, pop_count, rk, worst0,
                                    cand_ok, res_ok);
                            }
                            if !res_ok && !cand_ok { break; } // ascending keys ⇒ monotone
                            if cand_ok {
                                candidates.push(pack_key(rk, t));
                                #[cfg(feature = "prof")]
                                poplog::cand();
                                #[cfg(feature = "autopsy")]
                                autopsy::set_parent(t, cidx);
                                // GLASSFOOT G3 (gf_c): (c) the admitted
                                // candidate's Lightfoot edge-row HEAD LINE
                                // (row = k u32; k64 -> 256B = 4 lines, head
                                // only — see pfgraph_on docs).
                                if pfgraph {
                                    if let Some(l) = lf {
                                        unsafe { prefetch(l.row(t as usize).as_ptr()) };
                                    }
                                }
                            }
                            if res_ok {
                                results.push(pack_key(rk, t));
                                nres += 1;
                                #[cfg(feature = "prof")]
                                poplog::res();
                                #[cfg(feature = "autopsy")]
                                if autopsy::has_target(self.nodes[t as usize].id) {
                                    autopsy::res_inc(self.nodes[t as usize].id as u32);
                                }
                                if let Some(c) = cert.as_mut() {
                                    c.note_admit(rk);
                                }
                                #[cfg(feature = "prof")]
                                evt::note_admit(&mut evt_pop, rk);
                                #[cfg(feature = "prof")]
                                if mx3_armed {
                                    mx3_admits += 1;
                                    // EXTERNAL id space (the gate's answer
                                    // dump is nodes[idx].id, not the local
                                    // graph index — GOrder relabel).
                                    if mx3::vtop_has(self.nodes[t as usize].id as u32) {
                                        mx3_vt_admits += 1;
                                        mx3_vt_heap += 1;
                                    }
                                }
                            }
                        }
                        // Lazy eviction: excess pops once per block (≪32, often 0)
                        // instead of one dependent sift-down per admitted lane.
                        // MOAT MX3: eviction words are inspected (answer-set
                        // membership) — the MX1 naive trap was ignoring eviction.
                        // MR0 (gf_mr0): textual `while len > ef` form — on the
                        // Heap arm this pops the identical multiset in the
                        // identical order (post-sweep len == len0+nres exactly:
                        // every res_ok push pairs with one nres increment), so
                        // OFF stays bit-identical; on the TopEf arm it evicts
                        // the WORST keys (textbook top-ef semantics).
                        while results.len() > ef {
                            let ev = results.pop();
                            #[cfg(feature = "autopsy")]
                            {
                                let eid = self.nodes[unpack_node(ev) as usize].id;
                                if autopsy::has_target(eid) {
                                    autopsy::res_dec(eid as u32);
                                }
                            }
                            #[cfg(feature = "prof")]
                            if mx3_armed
                                && mx3::vtop_has(self.nodes[unpack_node(ev) as usize].id as u32) {
                                mx3_vt_heap -= 1;
                            }
                        }
                        #[cfg(feature = "prof")]
                        prof::add(&prof::ADMIT_NS, t0a);
                        #[cfg(feature = "prof")]
                        poplog::acct(poplog::ADMIT, tpl_a);
                    }
                    #[cfg(feature = "prof")]
                    prof::add(&prof::EVAL_NS, t0blk);
                    #[cfg(feature = "prof")]
                    poplog::acct(poplog::EVLOOP, tpl_blk);
                    #[cfg(all(feature = "prof", feature = "yp_burn"))]
                    sweep::log(pop_count, cidx, sw_o0, sw_o1, t0sw, fetched_bytes, bseq as u64);
                    #[cfg(all(feature = "prof", not(feature = "yp_burn")))]
                    sweep::log(pop_count, cidx, sw_o0, sw_o1, t0sw, fetched_bytes, 0);
                    // gf_mr1 S1: close the per-pop full-cost record (heap sizes
                    // are the LIVE lengths at pop end).
                    #[cfg(feature = "prof")]
                    poplog::end_pop(pop_count, cidx, sw_o0, sw_o1, fetched_bytes,
                        candidates.len(), results.len(), t0pl);
                    #[cfg(feature = "prof")]
                    evt::log(evt_pop, pop_count, cidx);
                    // P40 accounting: evals that fed the walk = deg - pruned.
                    if hops_enabled() {
                        crate::float_hnsw::EDGE_HOPS.fetch_add(
                            cedges.len() as u64 - npruned, std::sync::atomic::Ordering::Relaxed);
                    }
                    if npruned > 0 {
                        crate::float_hnsw::PRUNED_EDGES.fetch_add(npruned,
                            std::sync::atomic::Ordering::Relaxed);
                    }
                    // MOAT MX3 (block 28, prof-only): per-pop trace row + live
                    // rule-stop check (shrink-only; validation runs only).
                    #[cfg(feature = "prof")]
                    if mx3_armed {
                        mx3_evals += cedges.len() as u64 - npruned as u64;
                        if mx3_ring_len < mx3_k {
                            mx3_ring[mx3_ring_len] = mx3_admits;
                            mx3_ring_len += 1;
                        } else {
                            mx3_ring.copy_within(1..mx3_k, 0);
                            mx3_ring[mx3_k - 1] = mx3_admits;
                        }
                        let worst_now = unpack_key(results.peek().unwrap());
                        let frontier_now = candidates.peek().map(unpack_key);
                        let margin = frontier_now.map(|f| f - worst_now)
                            .unwrap_or(f32::INFINITY);
                        if mx3_trace {
                            mx3::log_pop(pop_count, results.len(), ef, worst_now,
                                frontier_now, mx3_admits, mx3_evals, mx3_vt_admits,
                                mx3_vt_heap);
                        }
                        if mx3::stop::on() && pop_count >= mx3_min_pops
                            && mx3::stop::fire(results.len() as f32 / ef as f32,
                                margin, &mx3_ring[..mx3_ring_len]) {
                            mx3::stop::note_stop();
                            eprintln!("=== [yp-mx3] RULE STOP q-pop#{} band_fill={:.3} margin={:+.4} ===",
                                pop_count, results.len() as f32 / ef as f32, margin);
                            break 'walk;
                        }
                    }
                    // MOAT MX1b: certificate check AFTER this pop's admissions,
                    // BEFORE the next expansion (max every 16 pops — amortized
                    // full-frontier scan; see estop module doc).
                    if let Some(c) = cert.as_mut() {
                        if c.maybe_stop(pop_count, candidates.live(),
                            self.rv.as_deref().unwrap_or(&[]), &self.k_inv,
                            &self.estop_emax, qq.nr_q) {
                            break 'walk;
                        }
                    }
                    continue 'walk; // skip the scalar per-edge loop
                }
                let tau = Self::explore_tau();
                #[cfg(feature = "prof")]
                prof::add(&prof::PREAMBLE_NS, t0pre);
                #[cfg(feature = "prof")]
                poplog::acct(poplog::PRE, tpl_pre);
                #[cfg(feature = "prof")]
                let t0sc = prof::now();
                #[cfg(feature = "prof")]
                let tpl_sc = poplog::now();
                for (ei, &to) in cedges.iter().enumerate() {
                    let t = to as usize;
                    if prune {
                        // P40: triangle-bound prune BEFORE the visited-mark /
                        // eval / admission (same test as the batch path).
                        let tt = sdu - qlut[qb[ei] as usize];
                        if tt > 0.0 && tt * tt >= f_l2 {
                            npruned += 1;
                            continue;
                        }
                    }
                    if visited[t] != gen {
                        visited[t] = gen;
                        let k = self.key(t, qq);
                        let rk = self.rank_key_of(t, qq);
                        // NGT-qg style epsilon-exploration (council: NGT's documented
                        // mechanism): the CANDIDATES queue gets loose admission
                        // (k < worst + tau) so the frontier survives key plateaus;
                        // the RESULTS heap stays STRICT top-ef (k < worst only).
                        // Without this, the single-entry vamana walk starves once
                        // results fill (verified 2026-10-16: queue empties, 0.83
                        // recall at ef1024; ef=65535 unstarves to 0.998 at 168k
                        // evals — 10x the mature engines' cost).
                        let worst = unpack_key(results.peek().unwrap());
                        #[cfg(feature = "autopsy")]
                        if autopsy::has_target(self.nodes[t].id) {
                            // GLASSFOOT X0 (scalar-path twin of the batch
                            // pass-B/sweep hooks; the champion gf arm runs the
                            // batch path — this keeps the trace honest if the
                            // scalar path ever fires).
                            autopsy::note_admit(self.nodes[t].id as u32,
                                self.nodes[cidx as usize].id as u32, pop_count, rk, worst,
                                results.len() < ef || rk < worst + tau,
                                results.len() < ef || rk < worst);
                        }
                        if results.len() < ef || rk < worst + tau {
                            candidates.push(pack_key(k, to));
                            #[cfg(feature = "prof")]
                            poplog::cand();
                            #[cfg(feature = "autopsy")]
                            autopsy::set_parent(to, cidx);
                            // GLASSFOOT G3 (gf_c): (c) scalar-path twin of
                            // the batch admission edge-row prefetch.
                            if pfgraph {
                                if let Some(l) = lf {
                                    unsafe { prefetch(l.row(to as usize).as_ptr()) };
                                }
                            }
                        }
                        if results.len() < ef || rk < worst {
                            results.push(pack_key(rk, to));
                            #[cfg(feature = "prof")]
                            poplog::res();
                            #[cfg(feature = "autopsy")]
                            if autopsy::has_target(self.nodes[t].id) {
                                autopsy::res_inc(self.nodes[t].id as u32);
                            }
                            if results.len() > ef {
                                let ev = results.pop();
                                #[cfg(feature = "autopsy")]
                                {
                                    let eid = self.nodes[unpack_node(ev) as usize].id;
                                    if autopsy::has_target(eid) {
                                        autopsy::res_dec(eid as u32);
                                    }
                                }
                                #[cfg(feature = "prof")]
                                if mx3_armed
                                    && mx3::vtop_has(self.nodes[unpack_node(ev) as usize].id as u32) {
                                    mx3_vt_heap -= 1;
                                }
                            }
                            if let Some(c) = cert.as_mut() {
                                c.note_admit(rk);
                            }
                            #[cfg(feature = "prof")]
                            evt::note_admit(&mut evt_pop, rk);
                            #[cfg(feature = "prof")]
                            if mx3_armed {
                                mx3_admits += 1;
                                if mx3::vtop_has(self.nodes[to as usize].id as u32) {
                                    mx3_vt_admits += 1;
                                    mx3_vt_heap += 1;
                                }
                            }
                        }
                    }
                }
                #[cfg(feature = "prof")]
                prof::add(&prof::SCALAR_NS, t0sc);
                #[cfg(feature = "prof")]
                poplog::acct(poplog::SCALAR, tpl_sc);
                #[cfg(feature = "prof")]
                #[cfg(all(feature = "prof", feature = "yp_burn"))]
                sweep::log(pop_count, cidx, sw_o0, sw_o1, t0sw, fetched_bytes, bseq as u64);
                #[cfg(all(feature = "prof", not(feature = "yp_burn")))]
                sweep::log(pop_count, cidx, sw_o0, sw_o1, t0sw, fetched_bytes, 0);
                // gf_mr1 S1: close the per-pop record (scalar path).
                #[cfg(feature = "prof")]
                poplog::end_pop(pop_count, cidx, sw_o0, sw_o1, fetched_bytes,
                    candidates.len(), results.len(), t0pl);
                #[cfg(feature = "prof")]
                evt::log(evt_pop, pop_count, cidx);
                // P40 accounting: evals that fed the walk = deg - pruned.
                if hops_enabled() {
                    crate::float_hnsw::EDGE_HOPS.fetch_add(
                        cedges.len() as u64 - npruned, std::sync::atomic::Ordering::Relaxed);
                }
                if npruned > 0 {
                    crate::float_hnsw::PRUNED_EDGES.fetch_add(npruned,
                        std::sync::atomic::Ordering::Relaxed);
                }
                // MOAT MX3 (block 28, prof-only): scalar-path trace row +
                // rule-stop check (same contract as the batch path above).
                #[cfg(feature = "prof")]
                if mx3_armed {
                    mx3_evals += cedges.len() as u64 - npruned as u64;
                    if mx3_ring_len < mx3_k {
                        mx3_ring[mx3_ring_len] = mx3_admits;
                        mx3_ring_len += 1;
                    } else {
                        mx3_ring.copy_within(1..mx3_k, 0);
                        mx3_ring[mx3_k - 1] = mx3_admits;
                    }
                    let worst_now = unpack_key(results.peek().unwrap());
                    let frontier_now = candidates.peek().map(unpack_key);
                    let margin = frontier_now.map(|f| f - worst_now)
                        .unwrap_or(f32::INFINITY);
                    if mx3_trace {
                        mx3::log_pop(pop_count, results.len(), ef, worst_now,
                            frontier_now, mx3_admits, mx3_evals, mx3_vt_admits,
                            mx3_vt_heap);
                    }
                    if mx3::stop::on() && pop_count >= mx3_min_pops
                        && mx3::stop::fire(results.len() as f32 / ef as f32,
                            margin, &mx3_ring[..mx3_ring_len]) {
                        mx3::stop::note_stop();
                        eprintln!("=== [yp-mx3] RULE STOP q-pop#{} band_fill={:.3} margin={:+.4} ===",
                            pop_count, results.len() as f32 / ef as f32, margin);
                        break 'walk;
                    }
                }
                // MOAT MX1b: certificate check AFTER this pop's admissions,
                // BEFORE the next expansion (max every 16 pops).
                if let Some(c) = cert.as_mut() {
                    if c.maybe_stop(pop_count, candidates.live(),
                        self.rv.as_deref().unwrap_or(&[]), &self.k_inv,
                        &self.estop_emax, qq.nr_q) {
                        break 'walk;
                    }
                }
                } // for _si — end of this step's expansions (DUAL-POP width W)
            } // 'walk: step loop
            #[cfg(feature = "autopsy")]
            autopsy::note_term(unpack_key(results.peek().unwrap()), results.len(),
                results.nth_best(500).unwrap_or(f32::INFINITY));

            let mut out: Vec<(usize, f32)> = Vec::with_capacity(results.len());
            #[cfg(feature = "prof")]
            let tdpl = poplog::now();
            #[cfg(feature = "prof")]
            prof::timed(&prof::DRAIN_NS, || {
                while !results.is_empty() {
                    let w = results.pop();
                    out.push((unpack_node(w) as usize, unpack_key(w)));
                }
            });
            #[cfg(feature = "prof")]
            poplog::set_drain(tdpl);
            #[cfg(not(feature = "prof"))]
            while !results.is_empty() {
                let w = results.pop();
                out.push((unpack_node(w) as usize, unpack_key(w)));
            }
            // MinHeap4 pops ASCENDING keys (best first) — same drain order as
            // the old reversed-Fk BinaryHeap (a .reverse() here would emit the
            // WORST k first and recall reads 0.0000, YP_DEBUG_RES-verified
            // 2026-10-16). MR0 (gf_mr0): under YP_MR_TOPK=1 (TopEf) the drain
            // pops DESCENDING (worst first) — harmless, because every consumer
            // routes through search(), which re-sorts the merged pool ascending
            // before dedup/truncate (verified: gate recall basis is the sorted
            // verified band, not the drain order).
            out
        }
    }

    /// RULING H STAGE 2' (2026-11-10): K=2 interleaved pair search (rescue
    /// round; R1/R2 instrumentation inside sc_core::walk_int_pair). None for
    /// unsupported compositions — callers fall back to sequential search().
    pub fn search_k2(&self, qq_a: &RqQuery, qq_b: &RqQuery, k: usize)
        -> Option<(Vec<(u64, f32)>, Vec<(u64, f32)>)>
    {
        if k == 0 || self.nodes.is_empty() || !sc_core::on() {
            return None;
        }
        // 2026-11-11 council fix (hot-path seat P1): the pair walk must refuse
        // the SAME compositions search() refuses. Without this, YP_INTERLEAVE=1
        // + any armed unsupported flag silently ignores that flag (recall
        // shifts, no disarm note) or panics (prep2 unwrap / SC2 2-bit expect)
        // exactly where K=1 gives a loud fallback. Refusing -> None makes the
        // gate's existing fallback to search() fire, loud by construction.
        if sc_core::unsupported_reason(self, qq_a, 0).is_some() {
            return None;
        }
        let (out_a, out_b) = sc_core::walk_int_pair(self, qq_a, qq_b, k)?;
        // search()-contract post-processing (THE Stage-2/2' divergence root:
        // search() sorts by key ascending + dedups by node + truncates to k
        // before id-mapping — consumers (gate RESDUMP, band) expect exactly
        // that shape. The raw walk drain is worst-first, unsorted, unfilled.)
        let post = |mut v: Vec<(usize, f32)>| {
            v.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            v.dedup_by_key(|e| e.0);
            v.truncate(k);
            v.into_iter().map(|(idx, key)| (self.nodes[idx].id, key)).collect::<Vec<_>>()
        };
        Some((post(out_a), post(out_b)))
    }

    /// Full search: greedy over upper layers, beam at layer 0.
    /// YP_SEEDS>1: multi-seed scout — search_layer from S evenly-spaced entry
    /// nodes, merged by rank key. (2026-10-16: single-entry basin exhausts at
    /// ~1.5k evals while the mature engines explore ~16k — this knob tests the
    /// exploration-volume hypothesis before designing proper seed selection.)
    /// Returns (node id, est_L2 key) ascending.
    pub fn search(&self, qq: &RqQuery, k: usize) -> Vec<(u64, f32)> {
        if k == 0 || self.nodes.is_empty() {
            return Vec::new();
        }
        let ef = self.ef_search.max(k);
        let seeds = seeds_count();
        let n = self.nodes.len();
        let mut all: Vec<(usize, f32)> = Vec::new();
        for s in 0..seeds {
            let ep = match self.enter_point {
                Some(e) if s == 0 => e,
                _ => (s * n / seeds).min(n - 1),
            };
            let mut curr = ep;
            for l in (1..self.csr.len()).rev() {
                curr = self.greedy_closest(curr, l, qq);
            }
            let mut res = self.search_layer(curr, 0, qq, ef);
            all.append(&mut res);
        }
        // seeds re-visit each other's nodes (fresh epoch per search_layer call)
        // — dedupe by node idx keeping the best key BEFORE truncating, else the
        // merged pool is duplicate-polluted and recall collapses (found 2026-10-16:
        // every id appeared seeds-many times; seeds=8 recall 0.77 -> 0.14).
        all.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        all.dedup_by_key(|e| e.0);
        all.truncate(k);
        all.into_iter().map(|(idx, k)| (self.nodes[idx].id, k)).collect()
    }
}

// ---------------------------------------------------------------------------
// MR0 (gf_mr0) heap property tests — Match-Rivals Arm 0 gate substrate.
// Campaign heap-test precedent: randomized differential test of the heap
// variants against a BTreeMap multiset model over 1M ops, plus the specific
// invariants the walk relies on:
//   MinHeap4: pop order ASCENDING; peek == min at all times.
//   TopEf:    pop order DESCENDING; peek == max at all times; evict-to-cap
//             (push freely, pop while len > cap) leaves EXACTLY the cap
//             smallest pushed keys (the textbook top-ef set); drain contents
//             are multiset-identical to the model at every step.
// Packed words are arbitrary u64s here — the order is the u64 total order,
// same as the walk's packed (rank-key << 32 | node) words (rq_sort_key is
// order-preserving, so this covers the real key space incl. tiebreaks).
// ---------------------------------------------------------------------------
#[cfg(test)]
mod gf_mr0_heap_tests {
    use super::{MinHeap4, TopEf};
    use std::collections::BTreeMap;

    /// Deterministic LCG (Numerical Recipes constants) — reproducible runs.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 11
        }
    }

    /// Multiset model over u64.
    struct Model {
        m: BTreeMap<u64, usize>,
        len: usize,
    }
    impl Model {
        fn new() -> Self {
            Model { m: BTreeMap::new(), len: 0 }
        }
        fn push(&mut self, v: u64) {
            *self.m.entry(v).or_insert(0) += 1;
            self.len += 1;
        }
        fn pop_min(&mut self) -> Option<u64> {
            let (k, c) = self.m.iter().next().map(|(k, c)| (*k, *c))?;
            self.dec(k, c);
            Some(k)
        }
        fn pop_max(&mut self) -> Option<u64> {
            let (k, c) = self.m.iter().next_back().map(|(k, c)| (*k, *c))?;
            self.dec(k, c);
            Some(k)
        }
        fn dec(&mut self, k: u64, c: usize) {
            if c <= 1 {
                self.m.remove(&k);
            } else {
                self.m.insert(k, c - 1);
            }
            self.len -= 1;
        }
        fn min(&self) -> Option<u64> {
            self.m.keys().next().copied()
        }
        fn max(&self) -> Option<u64> {
            self.m.keys().next_back().copied()
        }
        /// The `cap` smallest keys currently held (the textbook top-ef set).
        fn cap_smallest(&self, cap: usize) -> Vec<u64> {
            let mut out = Vec::new();
            for (&k, &c) in self.m.iter() {
                for _ in 0..c {
                    if out.len() >= cap {
                        return out;
                    }
                    out.push(k);
                }
            }
            out
        }
    }

    const OPS: usize = 1_000_000;

    #[test]
    fn minheap4_monotonic_1m_ops_vs_model() {
        let mut rng = Rng(0x5eed_0001);
        let mut h = MinHeap4::with_capacity(64);
        let mut model = Model::new();
        let mut pops = 0usize;
        for _ in 0..OPS {
            // push with p=2/3, pop with p=1/3 (when nonempty) — keeps the
            // heap deep (mirrors the walk's admission-heavy ratio ~18:1).
            let r = rng.next() % 3;
            if r != 0 || h.is_empty() {
                let v = rng.next() % 10_000; // small key space => heavy ties
                h.push(v);
                model.push(v);
                assert_eq!(h.len(), model.len);
                assert_eq!(h.peek(), model.min(), "peek must be the MIN");
            } else {
                let v = h.pop();
                let mv = model.pop_min().unwrap();
                assert_eq!(v, mv, "pop must yield the MIN");
                pops += 1;
            }
        }
        assert!(pops > 100_000, "test must exercise pops meaningfully ({pops})");
        // Final drain: full ascending order, multiset-exact.
        let mut last = u64::MIN;
        while !h.is_empty() {
            let v = h.pop();
            assert!(v >= last);
            last = v;
            assert_eq!(Some(v), model.pop_min());
        }
        assert_eq!(model.len, 0);
    }

    #[test]
    fn topef_monotonic_1m_ops_vs_model() {
        let mut rng = Rng(0x5eed_0002);
        let mut h = TopEf::with_capacity(64);
        let mut model = Model::new();
        let mut pops = 0usize;
        for _ in 0..OPS {
            let r = rng.next() % 3;
            if r != 0 || h.is_empty() {
                let v = rng.next() % 10_000;
                h.push(v);
                model.push(v);
                assert_eq!(h.len(), model.len);
                assert_eq!(h.peek(), model.max(), "peek must be the WORST (max)");
            } else {
                let v = h.pop();
                let mv = model.pop_max().unwrap();
                assert_eq!(v, mv, "pop must yield the WORST (max)");
                pops += 1;
            }
        }
        assert!(pops > 100_000, "test must exercise pops meaningfully ({pops})");
        let mut last = u64::MAX;
        while !h.is_empty() {
            let v = h.pop();
            assert!(v <= last);
            last = v;
            assert_eq!(Some(v), model.pop_max());
        }
        assert_eq!(model.len, 0);
    }

    /// The exact walk protocol on the results pool: batches of pushes
    /// (a block's admissions) followed by evict-to-cap, with peek checked
    /// against the model's max at every boundary; at evict-to-cap the
    /// surviving multiset must be EXACTLY the cap smallest keys ever pushed
    /// (still-live), i.e. the textbook top-ef set with worst-eviction.
    #[test]
    fn topef_capacity_worst_eviction_walk_protocol() {
        let mut rng = Rng(0x5eed_0003);
        for &cap in &[1usize, 2, 7, 64, 512] {
            let mut h = TopEf::with_capacity(cap);
            let mut live: BTreeMap<u64, usize> = BTreeMap::new(); // still-in-heap multiset
            let mut live_len = 0usize;
            let mut total_admitted = 0usize;
            for _round in 0..20_000 {
                // A block: 0..=32 pushes with keys already passing admission.
                let nad = (rng.next() % 33) as usize;
                for _ in 0..nad {
                    let v = rng.next() % 1_000;
                    h.push(v);
                    *live.entry(v).or_insert(0) += 1;
                    live_len += 1;
                    total_admitted += 1;
                }
                // Lazy eviction at block end (the walk's textual form).
                while h.len() > cap {
                    let ev = h.pop();
                    let c = live.get_mut(&ev).unwrap();
                *c -= 1;
                    if *c == 0 {
                        live.remove(&ev);
                    }
                    live_len -= 1;
                }
                assert_eq!(h.len(), live_len);
                assert!(h.len() <= cap, "capacity ef must bound the set");
                // peek == worst == model max.
                let model_max = live.keys().next_back().copied();
                assert_eq!(h.peek(), model_max, "peek must be the WORST (cap={cap})");
                // The live multiset must be exactly the cap smallest of all
                // admitted-minus-evicted — equivalently: nothing in the heap
                // exceeds anything evictable; verify the heap holds exactly
                // the `min(total_admitted, cap)` smallest LIVE keys by
                // draining and comparing (cheap at these caps).
                if _round % 5_000 == 4_999 {
                    let mut drained = Vec::new();
                    while !h.is_empty() {
                        drained.push(h.pop());
                    }
                    // drained is descending; the live multiset must equal the
                    // smallest `live_len` keys of the admission stream — but
                    // since eviction always removes the current max, the
                    // invariant that pins semantics is:
                    //   for every evicted key e and every surviving key s: e >= s
                    // enforced incrementally by construction; here verify the
                    // drained multiset == live multiset.
                    let mut live_sorted: Vec<u64> = live
                        .iter()
                        .flat_map(|(&k, &c)| std::iter::repeat(k).take(c))
                        .collect();
                    live_sorted.sort_unstable();
                    let mut drained_sorted = drained.clone();
                    drained_sorted.sort_unstable();
                    assert_eq!(drained_sorted, live_sorted, "heap contents multiset-exact (cap={cap})");
                    // Rebuild for the next rounds.
                    for v in drained {
                        h.push(v);
                    }
                }
            }
            assert!(total_admitted > 100_000);
        }
    }

    /// Worst-eviction pin: push a known set, overflow it, and check the
    /// survivors are exactly the ef smallest — the property the whole Arm-0
    /// surgery stands on (small-ef results must hold the BEST keys, not the
    /// first admits).
    #[test]
    fn topef_worst_eviction_exact_set() {
        let cap = 8;
        let mut h = TopEf::with_capacity(cap);
        let keys: [u64; 20] = [5, 1, 9, 3, 7, 2, 8, 4, 6, 0, 10, 15, 11, 19, 14, 12, 17, 13, 16, 18];
        for &k in &keys {
            h.push(k);
            while h.len() > cap {
                h.pop();
            }
        }
        let mut surv: Vec<u64> = Vec::new();
        while !h.is_empty() {
            surv.push(h.pop());
        }
        surv.sort_unstable();
        assert_eq!(surv, vec![0, 1, 2, 3, 4, 5, 6, 7], "must keep the ef BEST keys");
    }
}

// ---------------------------------------------------------------------------
// MR3 (gf_mr3) sorted-pool property tests — Match-Rivals Stage 3 gate
// substrate. Campaign heap-test precedent (gf_mr0_heap_tests): randomized
// differential tests against a BTreeMap multiset model over 1M ops, plus the
// structure-equivalence property the bit-identity gate stands on:
//   MrPool == TopEf (same live multiset / same worst key / same length at
//   EVERY protocol boundary, for both eviction styles the walk textually
//   uses), and the pyglass checked-bit invariants of the peek/advance drain.
// Packed words are arbitrary u64s — the order is the u64 total order, same
// as the walk's packed (rank-key << 32 | node) words (ids < 2^31 here,
// matching the checked-bit role of the top id bit).
// ---------------------------------------------------------------------------
#[cfg(test)]
mod gf_mr3_pool_tests {
    use super::{mr_pack, MrPool, TopEf, MR_CHECKED, MR_ID_MASK};
    use std::collections::BTreeMap;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 11
        }
    }

    /// Model: the live multiset with MrPool's reject/replace discipline —
    /// the `cap` smallest of the push stream, maintained incrementally.
    struct CapModel {
        m: BTreeMap<u64, usize>,
        len: usize, // TOTAL count (duplicates included) — capacity binds it
        cap: usize,
    }
    impl CapModel {
        fn new(cap: usize) -> Self {
            CapModel { m: BTreeMap::new(), len: 0, cap }
        }
        /// Mirror of MrPool::push (reject when live-full and v >= max).
        fn push(&mut self, v: u64) {
            if self.len == self.cap && (self.len == 0 || v >= *self.m.keys().next_back().unwrap()) {
                return;
            }
            *self.m.entry(v).or_insert(0) += 1;
            self.len += 1;
            if self.len > self.cap {
                self.pop_max();
            }
        }
        fn pop_max(&mut self) -> Option<u64> {
            let (k, c) = self.m.iter().next_back().map(|(k, c)| (*k, *c))?;
            if c <= 1 {
                self.m.remove(&k);
            } else {
                self.m.insert(k, c - 1);
            }
            self.len -= 1;
            Some(k)
        }
        fn pop_min(&mut self) -> Option<u64> {
            let (k, c) = self.m.iter().next().map(|(k, c)| (*k, *c))?;
            if c <= 1 {
                self.m.remove(&k);
            } else {
                self.m.insert(k, c - 1);
            }
            self.len -= 1;
            Some(k)
        }
        fn max(&self) -> Option<u64> {
            self.m.keys().next_back().copied()
        }
        fn len(&self) -> usize {
            self.len
        }
        fn is_empty(&self) -> bool {
            self.m.is_empty()
        }
        /// The live multiset, ascending (for multiset-exact drain checks).
        fn entries(&self) -> Vec<u64> {
            self.m.iter()
                .flat_map(|(&k, &c)| std::iter::repeat(k).take(c))
                .collect()
        }
    }

    /// A random packed word with id < 2^31 (the checked-bit role of the top
    /// id bit forbids ids >= 2^31). `tie_key` forces heavy key collisions.
    fn word(rng: &mut Rng, tie_key: u64) -> u64 {
        let key = if tie_key > 0 { rng.next() % tie_key } else { rng.next() };
        let id = (rng.next() as u32) & (MR_ID_MASK as u32);
        (key << 32) | id as u64
    }

    const OPS: usize = 1_000_000;

    #[test]
    fn mrpool_1m_ops_vs_model_capacity_bound_and_worst_key() {
        for &cap in &[1usize, 2, 7, 64, 512] {
            let mut rng = Rng(0xd00d_0000 + cap as u64);
            let mut p = MrPool::with_capacity(cap);
            let mut model = CapModel::new(cap);
            let mut popped = 0usize;
            for _ in 0..OPS {
                // 3/4 pushes, 1/4 worst-pops (when nonempty) — the worst-pop
                // is the DRAIN op (pop() = take the last = the WORST), the
                // only pop the results role ever performs.
                if rng.next() % 4 != 0 || p.is_empty() {
                    let v = word(&mut rng, 10_000); // small key space => heavy ties
                    p.push(v);
                    model.push(v);
                    assert!(p.len() <= cap, "capacity ef must bound the set (cap={cap})");
                    assert_eq!(p.len(), model.len(), "len must track the model (cap={cap})");
                    assert_eq!(p.peek(), model.max(), "peek must be the WORST (cap={cap})");
                } else {
                    let v = p.pop();
                    let mv = model.pop_max().unwrap();
                    assert_eq!(v, mv, "pop must yield the WORST (descending drain)");
                    popped += 1;
                }
            }
            assert!(popped > 10_000, "worst-pops must be exercised meaningfully ({popped})");
            // Final drain: DESCENDING order (the TopEf-drain-matching
            // contract), multiset-exact.
            let mut last = u64::MAX;
            while !p.is_empty() {
                let v = p.pop();
                assert!(v <= last, "drain must be descending (cap={cap})");
                last = v;
                assert_eq!(Some(v), model.pop_max());
            }
            assert!(model.is_empty());
        }
    }

    #[test]
    fn mrpool_topef_structure_equivalence_1m_ops() {
        // THE bit-identity substrate: identical op streams through TopEf and
        // MrPool, in BOTH eviction styles the walk textually uses — lazy
        // evict-to-cap at block end (batch path) and immediate evict after
        // each push (scalar path). After EVERY push the live multiset, the
        // worst key, and the length must agree.
        for &cap in &[1usize, 2, 7, 64, 512] {
            for &immediate in &[false, true] {
                let mut rng = Rng(0xbabe_0000 + cap as u64 * 2 + immediate as u64);
                let mut flat = MrPool::with_capacity(cap);
                let mut heap = TopEf::with_capacity(cap);
                let mut live: BTreeMap<u64, usize> = BTreeMap::new();
                let mut live_len = 0usize;
                for _round in 0..50_000 {
                    let nad = (rng.next() % 33) as usize; // a sweep block: 0..=32 pushes
                    for _ in 0..nad {
                        let v = word(&mut rng, 1_000);
                        flat.push(v);
                        heap.push(v);
                        *live.entry(v).or_insert(0) += 1;
                        live_len += 1;
                        if immediate && heap.len() > cap {
                            heap.pop();
                        }
                        // The textual lazy-evict loop (batch path).
                        while heap.len() > cap {
                            heap.pop();
                        }
                        // Structure equivalence at every push prefix:
                        assert_eq!(flat.len(), heap.len(),
                            "len agreement (cap={cap}, immediate={immediate})");
                        assert_eq!(flat.peek(), heap.peek(),
                            "worst-key agreement (cap={cap}, immediate={immediate})");
                        // Capacity: the flat pool never exceeds ef.
                        assert!(flat.len() <= cap);
                    }
                    // Multiset agreement at the block boundary: drain both
                    // and compare against the model's cap-smallest survivors.
                    // (The eviction styles above leave heap at <= cap; the
                    // survivors must be exactly min(live_len, cap) smallest.)
                    let mut want: Vec<u64> = live.iter()
                        .flat_map(|(&k, &c)| std::iter::repeat(k).take(c))
                        .collect();
                    want.sort_unstable();
                    want.truncate(cap.min(live_len));
                    let mut got_flat: Vec<u64> = Vec::new();
                    while !flat.is_empty() {
                        got_flat.push(flat.pop());
                    }
                    let mut got_heap: Vec<u64> = Vec::new();
                    while !heap.is_empty() {
                        got_heap.push(heap.pop());
                    }
                    // Both drains are DESCENDING (TopEf pops max; MrPool takes
                    // the last) — the sequences must be IDENTICAL, and equal
                    // to the survivors reversed (the drain-order contract
                    // that keeps the gate's band tie order bit-identical).
                    assert_eq!(got_flat, got_heap,
                        "flat drain == heap drain sequence (cap={cap}, immediate={immediate})");
                    let mut want_rev = want.clone();
                    want_rev.reverse();
                    assert_eq!(got_flat, want_rev,
                        "drain == survivors reversed (cap={cap}, immediate={immediate})");
                    // Rebuild both from the survivors for the next rounds.
                    for &v in &want {
                        flat.push(v);
                        heap.push(v);
                    }
                    // live: drop everything beyond the survivors — the
                    // streaming-top-k invariant means all later pushes only
                    // ever displaced the current survivors.
                    live.clear();
                    for &v in &want {
                        *live.entry(v).or_insert(0) += 1;
                    }
                    live_len = want.len();
                }
            }
        }
    }

    /// The exact walk protocol on the results pool (TopEf-arm twin of
    /// gf_mr0_heap_tests::topef_capacity_worst_eviction_walk_protocol):
    /// batches of pushes, lazy evict-to-cap, peek == model max at every
    /// boundary, survivors == the cap smallest admitted.
    #[test]
    fn mrpool_walk_protocol_capacity_worst_eviction() {
        let mut rng = Rng(0x5eed_00d3);
        for &cap in &[1usize, 2, 7, 64, 512] {
            let mut p = MrPool::with_capacity(cap);
            // The reject/replace model — the flat pool self-evicts inside
            // push, so the model must too (the TopEf twin instead drives
            // evictions through the textual pop loop).
            let mut model = CapModel::new(cap);
            let mut total_admitted = 0usize;
            for _round in 0..20_000 {
                let nad = (rng.next() % 33) as usize;
                for _ in 0..nad {
                    let v = rng.next() % 1_000;
                    p.push(v);
                    model.push(v);
                    total_admitted += 1;
                }
                // Textual lazy eviction (a no-op on this arm — the pool never
                // exceeds cap — but the walk keeps the loop, so the test keeps
                // it too and asserts it does not fire).
                let before = p.len();
                while p.len() > cap {
                    p.pop();
                }
                assert_eq!(p.len(), before, "lazy-evict loop must be a no-op on the flat arm");
                assert!(p.len() <= cap, "capacity ef must bound the set");
                assert_eq!(p.len(), model.len(), "len must track the model (cap={cap})");
                assert_eq!(p.peek(), model.max(), "peek must be the WORST (cap={cap})");
                if _round % 5_000 == 4_999 {
                    let mut drained = Vec::new();
                    while !p.is_empty() {
                        drained.push(p.pop());
                    }
                    let mut want_rev = model.entries();
                    want_rev.reverse();
                    assert_eq!(drained, want_rev,
                        "flat pool drains descending + multiset-exact (cap={cap})");
                    // Rebuild the pool from the survivors for the next
                    // rounds (the model still holds exactly that multiset).
                    for &v in &drained {
                        p.push(v);
                    }
                }
            }
            assert!(total_admitted > 100_000);
        }
    }

    /// Worst-eviction pin, TopEf-arm twin: push a known set through the
    /// REJECT/replace discipline and check the survivors are exactly the
    /// ef smallest — the property the Arm-0 semantics stand on.
    #[test]
    fn mrpool_worst_eviction_exact_set() {
        let cap = 8;
        let mut p = MrPool::with_capacity(cap);
        let keys: [u64; 20] = [5, 1, 9, 3, 7, 2, 8, 4, 6, 0, 10, 15, 11, 19, 14, 12, 17, 13, 16, 18];
        for &k in &keys {
            p.push(k << 32); // ids all 0 — key-order discipline is what's tested
        }
        let mut surv: Vec<u64> = Vec::new();
        while !p.is_empty() {
            surv.push(p.pop() >> 32); // descending drain (the TopEf-matching contract)
        }
        surv.sort_unstable();
        assert_eq!(surv, vec![0, 1, 2, 3, 4, 5, 6, 7], "must keep the ef BEST keys");
    }

    /// The pyglass checked-bit invariants of the peek/advance pop_front:
    /// popped entries carry the top id bit; the cursor advances over checked
    /// runs; the mask recovers the node id; live entries never carry the bit.
    #[test]
    fn mrpool_checked_bit_invariants() {
        let mut p = MrPool::with_capacity(16);
        // Distinct ids 0..12 under a shared key — pure checked-bit exercise.
        for id in 0..12u32 {
            p.push((7u64 << 32) | id as u64);
        }
        assert_eq!(p.len(), 12);
        // Walk-phase entries must never carry the checked bit.
        for i in 0..p.size {
            assert_eq!(p.data[i].id & MR_CHECKED, 0, "live entries are unchecked");
        }
        // pop_front 5: each returns the FRONT word, marks checked, advances.
        for expect_id in 0..5u32 {
            let w = p.pop_front();
            assert_eq!(w & MR_ID_MASK as u64, expect_id as u64, "front = best = id {expect_id}");
        }
        assert_eq!(p.len(), 7);
        assert_eq!(p.cur, 5);
        // The checked prefix carries the bit; the live region does not.
        for i in 0..p.cur {
            assert_ne!(p.data[i].id & MR_CHECKED, 0, "checked prefix carries the bit");
            assert_eq!((p.data[i].id & MR_ID_MASK) as u32 as u64, i as u64,
                "mask recovers the node id");
        }
        for i in p.cur..p.size {
            assert_eq!(p.data[i].id & MR_CHECKED, 0, "live region unchecked");
        }
        // The live region is sorted ascending; the checked prefix is sorted
        // ascending on its own; the FULL array is NOT (a late better admit
        // lands ahead of popped entries — the R1 live-region-only lesson).
        for i in p.cur + 1..p.size {
            assert!(mr_pack(p.data[i]) >= mr_pack(p.data[i - 1]), "live region sorted");
        }
        for i in 1..p.cur {
            assert!(mr_pack(p.data[i]) >= mr_pack(p.data[i - 1]), "checked prefix sorted");
        }
        // Push mid-drain (defensive — the walk never does): inserts land in
        // the LIVE region only, never into the checked prefix.
        p.push((1u64 << 32) | 100u64);
        assert_eq!(p.len(), 8);
        assert_eq!(p.data[p.cur].id & MR_ID_MASK, 100, "new best lands at the live front");
        assert_eq!(p.data[p.cur].id & MR_CHECKED, 0, "and is unchecked");
        // pop_front the rest: ascending, ids recovered, then empty (the
        // full-drain reset fires on the last pop_front).
        let mut last = u64::MIN;
        let mut seen = 0usize;
        while !p.is_empty() {
            let w = p.pop_front();
            assert!(w >= last, "pop_front stays ascending even after a mid-drain push");
            last = w;
            seen += 1;
        }
        assert_eq!(seen, 8);
        assert_eq!(p.cur, 0, "full drain resets the cursor");
        assert_eq!(p.size, 0, "full drain resets the size");
        assert!(p.is_empty());
        // peek on an empty pool is None (the drain loop's stop condition).
        assert_eq!(p.peek(), None);
    }
}
