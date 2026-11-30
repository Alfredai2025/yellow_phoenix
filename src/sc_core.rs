// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer
//
// sc_core.rs — SUNBIRD-CORE (Track A, SPEED PLAN v1 ledger ~20:5x / podium
// directive ~21:0x; design memo session-log agent-4plxutn4 2026-10-24,
// banked DESIGN_SUNBIRD_CORE_20261024.md). Stage SC0: the staged batch eval
// loop — the wholesale layer-0 walk replacement, env-gated YP_CORE=1,
// DEFAULT OFF = champion bit-exact by construction.
//
// PATTERN PROVENANCE (the legal rule): the STAGING DISCIPLINE is studied from
// pyglass's SearchImpl2 (zilliztech/pyglass, MIT, "Copyright (c) 2023 zh
// Wang", graph_searcher.hpp:196-224 @ d2296ec — pop u, copy u's whole edge
// row into a stack buffer, mark visited AT STAGE TIME, then an eval loop with
// ZERO per-lane visited checks). REIMPLEMENTED FRESH on our chunked-kernel
// chassis — no code copied; the admission/pool/kernel machinery is our own
// (MinHeap4/TopEf, rq2_gather8s, the deferred-admission block sweep).
//
// SC0 SEMANTIC CONTRACT (the gate): the staged loop must reproduce the
// champion batch path BIT-EXACTLY (counters + per-query RESDUMP FNV), with
// the walk delta coming from loop/branch structure only:
//   * ONE sequential stage pass over the popped node's lfed row: unvisited
//     neighbors are copied to edge_buf AND visited-marked at stage time
//     (champion pass A per 32-block; identical eval set, identical order).
//   * Admissions stay PER 32-BLOCK with the block-entry worst0 freeze and
//     lazy end-of-block eviction (the champion's deferred-admission sweep) —
//     the results/candidates pool evolution is the champion's, so pops /
//     edge_evals / recall are bit-identical. The vskip bookkeeping counter
//     (VSKIP_BLOCKS) is reproduced for the printed counters line.
//   * The kernel consumes the staged ids in chunks of 8 (rq2_gather8s,
//     our own body, unchanged) with docs8 zero-pad exactly as the champion.
//   * po-prefetch (YP_GF_PFPO>0): the designed ramp — edge_buf[0..po] before
//     the block loop, edge_buf[ci+po..] inside it (side-effect-free hints;
//     100% consumption by construction). po=0 (gate default) = no prefetches.
//   * EDGE_HOPS accounting verbatim: expanding pops add deg, terminal pops
//     add nothing (the champion's HOPS increment sits AFTER the terminal
//     check — order preserved here).
//
// SUPPORTED CONFIG (anything else → loud one-shot note + champion fallback,
// the disarm_warn convention): layer 0, 2-bit mode (4 levels + prep2),
// LIGHTFOOT edge array (no YPT3/tcoloc/P2-coloc), no P40 prune, no P3
// screen, no 1-bit estimator, no MX1b cert, no dual-pop, no replica, no
// multi-entry, no exact-f32 debug walk, no prof probes (prof builds:
// YP_POPLOG/sweeps/etc. fall back so poplog rows always 1:1 the walk).
// YP_MR_TOPK / YP_MR_POOL both ride through ResPool unchanged; YP_VSKIP,
// YP_GF_PFPO, YP_GF_PFGRAPH, YP_COUNT_HOPS honored verbatim.

#![allow(dead_code)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;

use super::estop;
use super::gf_p1;
use crate::gf_p2b;
use super::gf_x1_entries;
use super::dualpop_pushback;
use super::dualpop_width;
use super::hops_enabled;
use super::poptrace_enabled;
use super::pack_key;
use super::pfgraph_on;
use super::prune_enabled;
use super::prefetch;
use super::replica_on;
use super::rq2_gather8s;
use super::unpack_key;
use super::unpack_node;
use super::vskip_enabled;
use super::MinHeap4;
use super::Rabitq;
use super::ResPool;
use super::RqQuery;
use super::VSKIP_BANNER;
use super::VSKIP_BLOCKS;

/// YP_CORE env gate (process-static; one read per query when checked by the
/// dispatch — zero per-pop cost). DEFAULT OFF (any value other than 1/2).
///   1 = SC0 staged loop, f32 keys (bit-exactness contract vs champion)
///   2 = SC2 int-key walk (scalar int dot, i32 accumulators, order-
///       preserving u32 heap words, per-lane divide deleted, band OFF)
///   3 = SC2-c int-key walk with the BATCH INT SIMD DOT kernel (SC2-c)
///   4 = SC2-d FUSED-ROW fork: the walk's per-lane eval reads the code +
///       NR2/NR constants from the fused 320B .sc2rows row (one row touch
///       instead of code-line + scattered sidecar-array touches). THE FORK:
///       paired gate vs YP_CORE=3; WIN keeps the board-band ceiling alive,
///       PARITY (colocation kill precedent) restates the ceiling ~3-4x.
///       Default OFF = YP_CORE=3 behavior bit-identical.
///   5 = RAW-DOT walk (SC2-e, 2026-10-25, protocol gf_rd-v1, pre-reg ledger
///       ~14:2x): the B7 law (est==exact keys -> bit-identical walks)
///       predicts the walk is KEY-BLIND, so the per-lane K epilogue
///       (K_i = NR2_i - round(gamma*NR_i*dot_int), an f64 op per lane) is
///       dropped from the eval loop: admissions/ranking ride the RAW dot_int
///       (order-preserving ku of -dot_int; the rivals' zero-per-lane-math
///       metabolism). Everything else is the mode-4 chassis verbatim (kernel,
///       fused rows, po ramp, block sweep, eviction). The tau margin is
///       translated once per query to dot units via the corpus-median NR
///       slope (tau=0, the gate default, is translation-invariant). The
///       results pool exits rank-re-keyed: the final <=ef nodes' dots are
///       recomputed (O(ef)/query, NOT the eval loop) through the unchanged
///       k_of, so the gate's certified band machinery (anchor + eps in rank
///       units) is untouched — only the pool COMPOSITION differs from mode 4.
pub fn on() -> bool {
    mode() != 0
}

pub fn mode() -> u8 {
    static M: OnceLock<u8> = OnceLock::new();
    *M.get_or_init(|| std::env::var("YP_CORE").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// Engagement counters (printed once at process exit via atexit): proof the
/// staged loop actually ran — the no-op trap guard for a bit-exactness gate
/// where ON is REQUIRED to equal OFF in counters.
pub static SC0_STAGED_POPS: AtomicU64 = AtomicU64::new(0);
pub static SC0_STAGED_BLOCKS: AtomicU64 = AtomicU64::new(0);
pub static SC0_STAGED_LANES: AtomicU64 = AtomicU64::new(0);
// SC2-a engagement + measurement counters. The PROF pair walks the same
// walk-basis marginal-per-eval gate the council re-cut (R1): the regression
// slope of per-pop eval-section ns over staged-lane count, measured inside
// the pops that matter (full-expansion class = nstaged > 0; zero-admit pops
// tracked separately). Armed by YP_SC2_PROF=1 (default OFF — zero per-pop
// cost, the SC0 bit-exactness guards are timing-independent but the timing
// guard G5 compares walk_p50, so prof stays opt-in).
pub static SC2_INT_POPS: AtomicU64 = AtomicU64::new(0);
pub static SC2_INT_EVALS: AtomicU64 = AtomicU64::new(0);
pub static SC2_PROF_ON: AtomicBool = AtomicBool::new(false);
pub static SC2_PROF_NPOP: AtomicU64 = AtomicU64::new(0);   // nstaged>0 pops
pub static SC2_PROF_SUM_N: AtomicU64 = AtomicU64::new(0);
pub static SC2_PROF_SUM_T: AtomicU64 = AtomicU64::new(0);  // ns, eval section
pub static SC2_PROF_SUM_TN: AtomicU64 = AtomicU64::new(0);
pub static SC2_PROF_SUM_N2: AtomicU64 = AtomicU64::new(0);
pub static SC2_PROF_SUM_T0: AtomicU64 = AtomicU64::new(0); // zero-admit class
pub static SC2_PROF_CNT_T0: AtomicU64 = AtomicU64::new(0);
pub static SC2_PROF_SUM_STAGE: AtomicU64 = AtomicU64::new(0); // stage-only ns
pub static SC2_PROF_SUM_BLOCK: AtomicU64 = AtomicU64::new(0); // eval+sort+sweep ns
pub static SC2_PROF_SUM_WALK: AtomicU64 = AtomicU64::new(0);  // whole-walk ns
pub static SC2_PROF_SUM_SKEL: AtomicU64 = AtomicU64::new(0); // pop skeleton (pop..stage start)
// RULING M LANE M2 STAGE 1 (2026-11-11): drain-path attribution timers.
// Flag-gated (YP_DRAIN_PROF, default OFF = zero behavioral change). Two
// timer pairs per staged block: (a) around the per-lane key computation
// (k_of / raw ku_of — the R1 'div' candidate), (b) around the admission
// sweep + heap pushes + over-ef truncate (the R2 'drain' candidate).
// Instrumentation ONLY — never values, never order, never keys (Law 3).
pub static DRAIN_PROF_SUM_KEY: AtomicU64 = AtomicU64::new(0);  // ns, key computation
pub static DRAIN_PROF_SUM_ADM: AtomicU64 = AtomicU64::new(0);  // ns, admission sweep+push+truncate
pub static DRAIN_PROF_CNT_BLK: AtomicU64 = AtomicU64::new(0);  // staged blocks timed
static ATEXIT_REG: AtomicBool = AtomicBool::new(false);
static ARMED_BANNER: AtomicBool = AtomicBool::new(false);
// 2026-11-11 council fix (hot-path seat P1): the two disarm notes below had
// gated on ARMED_BANNER, which dispatch() already swaps for every mode's
// armed banner BEFORE any walk runs — so both notes were UNREACHABLE and
// their advertised fallbacks happened silently. Each note now owns its bool.
static SC2C_BANNER: AtomicBool = AtomicBool::new(false);
static GFSE_BANNER: AtomicBool = AtomicBool::new(false);

fn prof_on() -> bool {
    static P: OnceLock<bool> = OnceLock::new();
    *P.get_or_init(|| std::env::var("YP_SC2_PROF").map(|v| v == "1").unwrap_or(false))
}

fn audit_on() -> bool {
    static A: OnceLock<bool> = OnceLock::new();
    *A.get_or_init(|| std::env::var("YP_SC2_AUDIT").map(|v| v == "1").unwrap_or(false))
}

/// RULING M LANE M2 STAGE 1 (2026-11-11): drain-path attribution (see the
/// DRAIN_PROF_* statics). OnceLock env hoist — same pattern as prof_on().
fn drain_prof_on() -> bool {
    static D: OnceLock<bool> = OnceLock::new();
    *D.get_or_init(|| std::env::var("YP_DRAIN_PROF").map(|v| v == "1").unwrap_or(false))
}

/// GF_SE (protocol gf-se-v1, CELL #3, pre-reg ledger 2026-10-25 ~21:5x): the
/// sorted-edge early-exit cap D (YP_GF_SED, default 0 = OFF = champion
/// verbatim). Rows sorted strongest-first by the build-time cached edge
/// distance (gf_se_build, the _sorted.lfed) make row position == edge rank:
/// positions >= D are the row's weakest edges. LOCKED RULE (pre-reg): FIXED-D
/// — the mark-all visited discipline is the champion's (tail edges stay
/// visited-marked at stage time), only the EVALUATION truncates: lanes at
/// positions >= D are not staged into edge_buf and no seg entries exist past
/// position D, so the kernel never sees them. The E-consecutive-non-admits
/// alternative was rejected at pre-reg lock (one rule, no fishing).
fn se_cap() -> usize {
    static D: OnceLock<usize> = OnceLock::new();
    *D.get_or_init(|| std::env::var("YP_GF_SED").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

// ---- RULING F WRAPPER POOL (2026-11-10): allocation-only reuse, flag-gated.
// Amendment F-3 scope: EXACTLY the listed sites; Law 3 supreme (allocation,
// reuse, hoisting ONLY — never values, never order, never keys). Council
// conditions: C1 pools are thread_local (no global static); C2/C3 clear or
// full-overwrite at checkout, unconditional; C4 ON/OFF paired bit-identity at
// both ef cells before any claim. YP_WRAP_POOL=1 arms; default OFF = today's
// behavior byte-for-byte. Slice 2 (MinHeap4/ResPool backing) DEFERRED by user
// ruling F-4 — :525 `out` is the function's RETURN value (ownership leaves the
// poolable scope) and stays fresh by construction, documented.
fn wrap_pool_on() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("YP_WRAP_POOL").map(|v| v == "1").unwrap_or(false))
}
fn sc2_bump() -> i32 {
    static B: OnceLock<i32> = OnceLock::new();
    *B.get_or_init(|| std::env::var("YP_SC2_P_BUMP").ok().and_then(|v| v.parse::<i32>().ok()).unwrap_or(0))
}
thread_local! {
    static SP_BUFS: std::cell::RefCell<(Vec<i16>, Vec<i16>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    static INT_BUFS: std::cell::RefCell<(Vec<u32>, Vec<usize>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    static WALK_BUFS: std::cell::RefCell<(Vec<u32>, Vec<usize>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    // RULING F SLICE 2: the two walk-entry pools (MinHeap4 + ResPool),
    // reused via the two allocation-only clear() methods in rabitq.rs.
    static ENTRY_BUFS: std::cell::RefCell<(MinHeap4, ResPool)> = std::cell::RefCell::new((MinHeap4::with_capacity(0), ResPool::with_capacity(0)));
}

fn register_atexit() {
    if ATEXIT_REG.swap(true, Ordering::Relaxed) {
        return;
    }
    unsafe {
        libc::atexit(report);
    }
}

extern "C" fn report() {
    let pops = SC0_STAGED_POPS.load(Ordering::Relaxed);
    eprintln!("[sc_core] STAGED WALK SUMMARY: pops={} blocks={} lanes={} (YP_CORE engaged; \
               OFF-default binary prints nothing here)",
        pops,
        SC0_STAGED_BLOCKS.load(Ordering::Relaxed),
        SC0_STAGED_LANES.load(Ordering::Relaxed));
    if SC2_INT_POPS.load(Ordering::Relaxed) > 0 {
        eprintln!("[sc2] INT-KEY WALK SUMMARY: pops={} evals={}",
            SC2_INT_POPS.load(Ordering::Relaxed), SC2_INT_EVALS.load(Ordering::Relaxed));
    }
    if prof_on() {
        let (np, sn, st, stn, sn2) = (
            SC2_PROF_NPOP.load(Ordering::Relaxed) as f64,
            SC2_PROF_SUM_N.load(Ordering::Relaxed) as f64,
            SC2_PROF_SUM_T.load(Ordering::Relaxed) as f64,
            SC2_PROF_SUM_TN.load(Ordering::Relaxed) as f64,
            SC2_PROF_SUM_N2.load(Ordering::Relaxed) as f64);
        let den = np * sn2 - sn * sn;
        if den > 0.0 {
            // least-squares slope: marginal ns per staged lane (the
            // full-expansion stratum), intercept = fixed per-pop cost.
            let slope = (np * stn - sn * st) / den;
            let icept = (st - slope * sn) / np;
            eprintln!("[sc2-prof] full-expansion stratum: pops={np:.0} lanes={sn:.0} \
                        marginal_per_eval={slope:.1}ns fixed_per_pop={icept:.0}ns (M3 SCOUT*, Xeon=M3/2.4)");
        }
        let (t0, c0) = (SC2_PROF_SUM_T0.load(Ordering::Relaxed) as f64,
                        SC2_PROF_CNT_T0.load(Ordering::Relaxed) as f64);
        if c0 > 0.0 {
            eprintln!("[sc2-prof] zero-admit class: pops={c0:.0} mean={:.0}ns",
                t0 / c0);
        }
        eprintln!("[sc2-prof] section sums: stage={}ms blocks={}ms walk={}ms skel={}ms (all pops incl warmup, process totals)",
            SC2_PROF_SUM_STAGE.load(Ordering::Relaxed) / 1_000_000,
            SC2_PROF_SUM_BLOCK.load(Ordering::Relaxed) / 1_000_000,
            SC2_PROF_SUM_WALK.load(Ordering::Relaxed) / 1_000_000,
            SC2_PROF_SUM_SKEL.load(Ordering::Relaxed) / 1_000_000);
    }
    // RULING M M2-1: drain attribution summary (own flag, own print — same
    // independence lesson as the audit summary above).
    if drain_prof_on() {
        let nb = DRAIN_PROF_CNT_BLK.load(Ordering::Relaxed).max(1) as f64;
        eprintln!("[drain-prof] per staged block (ns): key={:.0} adm={:.0} | totals: key={}ms adm={}ms blocks={} (timer overhead INCLUDED — SCOUT class; timing runs must NOT arm this flag)",
            DRAIN_PROF_SUM_KEY.load(Ordering::Relaxed) as f64 / nb,
            DRAIN_PROF_SUM_ADM.load(Ordering::Relaxed) as f64 / nb,
            DRAIN_PROF_SUM_KEY.load(Ordering::Relaxed) / 1_000_000,
            DRAIN_PROF_SUM_ADM.load(Ordering::Relaxed) / 1_000_000,
            DRAIN_PROF_CNT_BLK.load(Ordering::Relaxed));
    }
    // audit summary prints whenever the audit actually ran — NOT gated
    // behind YP_SC2_PROF (found 2026-10-25: B_audit ran with AUDIT=1 but
    // PROF unset and the summary vanished; the counters are independent).
    if SC2_AUDIT_CNT.load(Ordering::Relaxed) > 0 {
        let mx = f64::from_bits(SC2_AUDIT_MAX.load(Ordering::Relaxed));
        let sm = *SC2_AUDIT_SUM.lock().unwrap();
        let ct = SC2_AUDIT_CNT.load(Ordering::Relaxed);
        eprintln!("[sc2-audit] |K*DELTA_ref - rank_f32|: max={mx:.6} mean={:.6} rank units over {ct} evals \
                   (deterministic-bound ratio max={:.4})",
            sm / ct as f64, f64::from_bits(SC2_AUDIT_WBOUND.load(Ordering::Relaxed)));
    }
}

fn disarm_note(reason: &str) {
    static NOTED: AtomicBool = AtomicBool::new(false);
    if !NOTED.swap(true, Ordering::Relaxed) {
        eprintln!("[sc_core] YP_CORE=1 but config unsupported ({reason}) — \
                   falling back to the champion walk (bit-exact, staged loop NOT engaged)");
    }
}

/// Support check: None = staged walk may run; Some(reason) = fall back loud.
/// Engine-side facts are process-static; query-side facts (prep2) are checked
/// per call. Everything here is a OnceLock env read or a field test.
pub(crate) fn unsupported_reason(e: &Rabitq, qq: &RqQuery, level: usize) -> Option<&'static str> {
    if level != 0 { return Some("upper layer (layer-0 only at SC0)") }
    if replica_on() { return Some("YP_REPLICA=1 (FlatPool arm)") }
    if e.exact.is_some() { return Some("YP_F32_WALK exact-debug walk") }
    if e.pq.is_some() { return Some("PQ codec arm") }
    if e.levels.as_ref().map(|l| l.len()) != Some(4) { return Some("not 2-bit mode (4 levels)") }
    if qq.prep2.is_none() { return Some("no 2-bit query prep (prep2)") }
    if e.lambda != 0.0 { return Some("optimistic-lambda walk") }
    if e.ypt3.is_some() { return Some("YPT3 fused records attached") }
    if e.tcoloc.is_some() { return Some("YPT2 tcoloc attached") }
    if e.lightfoot.is_none() { return Some("no LIGHTFOOT edge array (the staged arm's edge source)") }
    if e.gf_p2_coloc.is_some() { return Some("YP_P2_COLOC colocated array attached") }
    if prune_enabled() { return Some("YP_PRUNE=1 (P40 edge pruning)") }
    if gf_p1::armed() { return Some("YP_GF_SCREEN armed (P3 lane screen)") }
    if gf_p2b::gf_p2_1bit() { return Some("YP_P2_1BIT=1 (1-bit estimator)") }
    if estop::margin().is_some() { return Some("YP_EARLY_STOP armed (MX1b certificate)") }
    if dualpop_width() != 1 || dualpop_pushback() { return Some("YP_DUALPOP armed") }
    if gf_x1_entries().k > 1 { return Some("YP_GF_ENTRIES multi-entry seeding") }
    #[cfg(feature = "prof")]
    {
        // Prof-build probes are wired into the champion body; the staged
        // walk must not run with any of them armed (poplog rows would no
        // longer 1:1 the walk — the gf_mr1 S1 contract).
        for var in ["YP_POPLOG", "YP_POPLOG_SAMPLE", "YP_SWEEP_LOG", "YP_GF_PFLOG",
                    "YP_GFP1_PROBE", "YP_HDRPROBE_LOG", "YP_MX3_LOG", "YP_MX3_STOP",
                    "YP_EVT_LOG", "YP_PROF"] {
            if std::env::var(var).map(|v| !v.is_empty()).unwrap_or(false) {
                return Some("prof probe armed");
            }
        }
    }
    None
}

/// Dispatch: Some(out) = the staged walk ran; None = fall through to the
/// champion body (loud note once per process).
pub fn dispatch(e: &Rabitq, ep: usize, level: usize, qq: &RqQuery, ef: usize,
                visited: &mut [u32], gen: u32) -> Option<Vec<(usize, f32)>> {
    if let Some(reason) = unsupported_reason(e, qq, level) {
        disarm_note(reason);
        return None;
    }
    register_atexit();
    let m = mode();
    if m == 3 {
        if !ARMED_BANNER.swap(true, Ordering::Relaxed) {
            eprintln!("[sc_core] ARMED: SUNBIRD-CORE SC2 int-key walk (SC2-c: BATCH INT SIMD DOT \
                       kernel over the staged chunks, i32 accumulators, order-preserving u32 keys, \
                       band OFF, YP_CORE=3)");
        }
        return Some(walk_int(e, ep, qq, ef, visited, gen, true, None, false));
    }
    if m == 4 {
        // SC2-d: the fused-row fork. rows_fused() loads + tripwires the
        // .sc2rows file ONCE (loud); a load/tripwire failure falls back to
        // the sidecar path (= YP_CORE=3 behavior, bit-identical), never
        // silently — the kill protocol is "don't arm YP_CORE=4".
        let rows = rows_fused(e);
        if !ARMED_BANNER.swap(true, Ordering::Relaxed) {
            eprintln!("[sc_core] ARMED: SUNBIRD-CORE SC2-d FUSED-ROW fork (per-lane eval reads \
                       the 320B .sc2rows row: code + NR2/NR resident, sidecar arrays untouched, \
                       band OFF, YP_CORE=4{})",
                if rows.is_some() { "" } else { " — FUSED ROWS UNAVAILABLE, sidecar fallback (= mode 3)" });
        }
        return Some(walk_int(e, ep, qq, ef, visited, gen, true, rows, false));
    }
    if m == 5 {
        // SC2-e RAW-DOT (gf_rd-v1): the mode-4 fused-row chassis with the
        // per-lane K epilogue dropped — admissions/ranking on RAW dot_int.
        // Kill protocol per pre-reg: recall >= 0.9425 @ef128+ef64 AND a walk
        // win, else the epilogue is load-bearing and the mode stays OFF.
        let rows = rows_fused(e);
        if !ARMED_BANNER.swap(true, Ordering::Relaxed) {
            eprintln!("[sc_core] ARMED: RAW-DOT walk (SC2-e: admission/ranking on RAW dot_int, \
                       per-lane K epilogue dropped from the eval loop, results pool exits \
                       rank-re-keyed for the certified band, band OFF, YP_CORE=5{})",
                if rows.is_some() { "" } else { " — FUSED ROWS UNAVAILABLE, sidecar fallback (= mode 3 residence)" });
        }
        return Some(walk_int(e, ep, qq, ef, visited, gen, true, rows, true));
    }
    if m == 2 {
        if !ARMED_BANNER.swap(true, Ordering::Relaxed) {
            eprintln!("[sc_core] ARMED: SUNBIRD-CORE SC2 int-key walk (SC2-a: scalar int dot, \
                       i32 accumulators, order-preserving u32 keys, per-lane divide deleted, \
                       band OFF, YP_CORE=2)");
        }
        return Some(walk_int(e, ep, qq, ef, visited, gen, false, None, false));
    }
    if !ARMED_BANNER.swap(true, Ordering::Relaxed) {
        eprintln!("[sc_core] ARMED: SUNBIRD-CORE staged batch eval loop (SC0 skeleton, \
                   f32 estimator, per-32-block deferred admission, YP_CORE=1)");
    }
    Some(walk(e, ep, qq, ef, visited, gen))
}

/// The staged walk. Bit-exactness contract: every pool operation, counter,
/// and key expression below is textually identical to the champion batch
/// path (rabitq.rs search_layer_body, lf2b arm) — only the lane plumbing
/// changed (whole-row stage into edge_buf, no per-lane checks in the eval
/// loop).
fn walk(e: &Rabitq, ep: usize, qq: &RqQuery, ef: usize,
        visited: &mut [u32], gen: u32) -> Vec<(usize, f32)> {
    // RULING F SLICE 2: same pooled-entry discipline as walk_int.
    let pooled_entries = wrap_pool_on();
    let (mut candidates, mut results) = if pooled_entries {
        let (mut c, mut r) = ENTRY_BUFS.with(|p| p.replace((MinHeap4::with_capacity(0), ResPool::with_capacity(0))));
        c.clear(); r.clear();
        (c, r)
    } else {
        (MinHeap4::with_capacity(ef), ResPool::with_capacity(ef))
    };
    let d0 = e.key(ep, qq);
    let r0 = e.rank_key_of(ep, qq);
    candidates.push(pack_key(d0, ep as u32));
    results.push(pack_key(r0, ep as u32));
    visited[ep] = gen;

    let tau = Rabitq::explore_tau();
    let hop_on = hops_enabled();
    let vskip_on = vskip_enabled();
    let lf = e.lightfoot.as_ref().unwrap();
    let lf_k = lf.k;
    let prep = qq.prep2.as_ref().unwrap();
    let gg = prep.groups;
    let (carr, cstride) = e.code_array();
    let po = e.gf_po();
    let pfgraph = pfgraph_on(); // lf.is_some() guaranteed by the support check

    // Stage scratch: one row is at most lf_k wide (LfEdges rows are fixed
    // k u32s trimmed at the first u32::MAX — a structural bound).
    // RULING F SLICE 3: same pooled discipline as walk_int (C1/C3).
    let max_blk = lf_k.div_ceil(32);
    let (mut edge_buf, mut seg) = if wrap_pool_on() {
        let (mut eb, mut sg) = WALK_BUFS.with(|p| p.replace((Vec::new(), Vec::new())));
        eb.clear(); sg.clear();
        (eb, sg)
    } else {
        (Vec::with_capacity(lf_k), Vec::with_capacity(max_blk))
    };

    let mut pop_count = 0usize;
    let prof = prof_on();
    'walk: while !candidates.is_empty() {
        let cword = candidates.pop();
        let cd = unpack_key(cword);
        let cidx = unpack_node(cword);
        pop_count += 1;
        // TERMINAL CHECK FIRST — the champion's HOPS increment sits after
        // it, so a terminal pop accounts nothing (pops/edge_evals anchors).
        if results.len() >= ef && cd > unpack_key(results.peek().unwrap()) {
            break 'walk;
        }
        if hop_on {
            crate::float_hnsw::HOPS.fetch_add(1, Ordering::Relaxed);
        }
        // 2026-11-11 (council mechanism seat): per-pop stderr trace moved
        // OUT of the YP_COUNT_HOPS gate into YP_POPTRACE — eprintln costs
        // ~9-25us/line on the walk critical path (4.3x walk slowdown when
        // coupled; "timing-sick Mac" episode 2026-11-10). Counters stay.
        if poptrace_enabled() && pop_count <= 40 {
            eprintln!("[trace] pop#{} node={} key={:+.4} q={:.0} results={}/{} worst={:+.4} queue={}",
                pop_count, cidx, cd, qq.nr_q, results.len(), ef,
                results.peek().map(unpack_key).unwrap_or(f32::NAN), candidates.len());
        }
        let cedges: &[u32] = lf.edges(cidx as usize);
        if !cedges.is_empty() {
            unsafe { prefetch(cedges.as_ptr()) };
        }
        // Scalar-path twin of the champion's head-of-row code prefetch
        // (tcoloc/ypt3 are structurally absent here — same hint class).
        for &to in cedges.iter().take(4) {
            unsafe { prefetch(carr.as_ptr().add(to as usize * cstride)) };
        }
        let deg = cedges.len();

        let t_prof = if prof { Some(std::time::Instant::now()) } else { None };
        let t_stage = if prof { Some(std::time::Instant::now()) } else { None };
        // ---- STAGE (the A2 payload): ONE sequential pass over the row;
        // unvisited neighbors staged in row order, visited-marked AT STAGE
        // TIME. No visited checks exist below this line.
        edge_buf.clear();
        seg.clear();
        for (pos, &to) in cedges.iter().enumerate() {
            let t = to as usize;
            if visited[t] != gen {
                visited[t] = gen;
                edge_buf.push(to);
            }
            if pos % 32 == 31 || pos + 1 == deg {
                seg.push(edge_buf.len());
            }
        }
        let nstaged = edge_buf.len();
        if let Some(ts) = t_stage {
            SC2_PROF_SUM_STAGE.fetch_add(ts.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let t_blocks = if prof { Some(std::time::Instant::now()) } else { None };
        SC0_STAGED_POPS.fetch_add(1, Ordering::Relaxed);
        SC0_STAGED_LANES.fetch_add(nstaged as u64, Ordering::Relaxed);

        // Prefetch ramp: the first po staged lanes' code lines before the
        // eval loop (po=0 default → nothing, bit-identical to no-prefetch).
        if po > 0 {
            for &id in edge_buf.iter().take(po) {
                unsafe { prefetch(carr.as_ptr().add(id as usize * cstride)) };
            }
        }

        // ---- EVAL + ADMISSION, per 32-block of the ORIGINAL row (the
        // champion's block structure: kernel over the block's staged lanes,
        // ascending sort, worst0-frozen sweep, lazy block-end eviction).
        let mut seg_start = 0usize;
        for &seg_end in &seg {
            if seg_end == seg_start {
                // All-visited block: the champion's vskip arm (kernel not
                // run — dots were discarded there too, unobservable). The
                // counter is reproduced so the printed counters line matches.
                if vskip_on {
                    VSKIP_BLOCKS.fetch_add(1, Ordering::Relaxed);
                    if !VSKIP_BANNER.swap(true, Ordering::Relaxed) {
                        eprintln!("[yp-vskip] ARMED: visited-only block skip fired (pop_count={pop_count})");
                    }
                }
                continue;
            }
            let mut adm: [(f32, u32); 32] = [(0.0, 0); 32];
            let mut nad = 0usize;
            let mut ci = seg_start;
            while ci < seg_end {
                let cnt = (seg_end - ci).min(8);
                let mut docs8 = [0u32; 8]; // zero-pad lanes = doc 0, discarded
                docs8[..cnt].copy_from_slice(&edge_buf[ci..ci + cnt]);
                if po > 0 {
                    let hi = (ci + po + cnt).min(nstaged);
                    for j in (ci + po)..hi {
                        unsafe { prefetch(carr.as_ptr().add(edge_buf[j] as usize * cstride)) };
                    }
                }
                let mut d8 = [0f32; 8];
                unsafe {
                    rq2_gather8s(&prep.tables[..gg * 64], &prep.scales[..gg],
                        prep.sum_mn, carr, &docs8, &mut d8, gg, cstride)
                };
                for j in 0..cnt {
                    let t = docs8[j] as usize;
                    // KEY EXPRESSION IDENTICAL TO THE CHAMPION PASS-B.
                    let rk = e.nr2[t] - e.k_inv[t] * (qq.nr_q * d8[j]);
                    adm[nad] = (rk, docs8[j]);
                    nad += 1;
                }
                ci += cnt;
            }
            SC0_STAGED_BLOCKS.fetch_add(1, Ordering::Relaxed);
            // Build #1 Step A (2026-10-27): per-block admission sort REMOVED.
            // The sweep below is per-item gated (res_ok/cand_ok) and the
            // results/candidates heaps are total-ordered (pack_key), so the
            // admitted SETS are gather-order-independent; the ascending sort
            // only fed the monotone break. Break removed with it (it would
            // be incorrect without ascending order). Step A acceptance =
            // tripwire counters 1340058/42243887/103215 exact (user ruling).
            let len0 = results.len();
            let worst0 = unpack_key(results.peek().unwrap());
            let mut nres = 0usize;
            for &(rk, t) in adm.iter().take(nad) {
                let cur = len0 + nres;
                let res_ok = cur < ef || rk < worst0;
                let cand_ok = cur < ef || rk < worst0 + tau;
                if cand_ok {
                    candidates.push(pack_key(rk, t));
                    if pfgraph {
                        unsafe { prefetch(lf.row(t as usize).as_ptr()) };
                    }
                }
                if res_ok {
                    results.push(pack_key(rk, t));
                    nres += 1;
                }
            }
            while results.len() > ef {
                results.pop();
            }
            seg_start = seg_end;
        }
        if let Some(tb) = t_blocks {
            SC2_PROF_SUM_BLOCK.fetch_add(tb.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        // P40 accounting verbatim (npruned = 0 in the supported config).
        if hop_on {
            crate::float_hnsw::EDGE_HOPS.fetch_add(deg as u64, Ordering::Relaxed);
        }
        if let (Some(t0), true) = (t_prof, prof) {
            let ns = t0.elapsed().as_nanos() as u64;
            if nstaged > 0 {
                SC2_PROF_NPOP.fetch_add(1, Ordering::Relaxed);
                SC2_PROF_SUM_N.fetch_add(nstaged as u64, Ordering::Relaxed);
                SC2_PROF_SUM_T.fetch_add(ns, Ordering::Relaxed);
                SC2_PROF_SUM_TN.fetch_add(ns * nstaged as u64, Ordering::Relaxed);
                SC2_PROF_SUM_N2.fetch_add((nstaged as u64) * (nstaged as u64), Ordering::Relaxed);
            } else {
                SC2_PROF_SUM_T0.fetch_add(ns, Ordering::Relaxed);
                SC2_PROF_CNT_T0.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    let mut out: Vec<(usize, f32)> = Vec::with_capacity(results.len());
    while !results.is_empty() {
        let w = results.pop();
        out.push((unpack_node(w) as usize, unpack_key(w)));
    }
    // RULING F SLICE 3: return the stage scratch to its thread_local pool.
    if wrap_pool_on() {
        WALK_BUFS.with(|p| { *p.borrow_mut() = (edge_buf, seg); });
    }
    if pooled_entries {
        ENTRY_BUFS.with(|p| { *p.borrow_mut() = (candidates, results); });
    }
    // RULING H Stage 2' R1-extension: one-shot finish dump (debug only) —
    // the drained (id, key-bits) stream of the FIRST finished walk per
    // process; K1 control vs K2 partner A settles set-vs-order.
    if k2_debug() && !K2_FIN_DONE.swap(true, Ordering::Relaxed) {
        for &(id, k) in &out {
            eprintln!("[k2fin] {id} {:08x}", k.to_bits());
        }
    }
    out
}


// ==================== SC2-a: INT KEYS ON THE SCALAR INT DOT ====================
// (council R6: keys land BEFORE the SIMD kernel and the band re-base; the
// MINIMUM win = keys + fused row, scalar dot, band OFF. SC2-b band / SC2-c
// kernel / SC2-d fused-row deployment build on this chassis.)
//
// FROZEN ALGEBRA (SC2_0_SPEC — identical formulas in gf_sc2_build.rs; the
// builder's manifest FNVs and the DERIVED FNVs printed at first dispatch are
// the cross-boundary consistency gate, T4 class):
//   L = {-34,-10,10,34} (s=8, asserted), SCALE_REF = 2^SC2_E_REF (this
//   corpus: 2^7, data-derived by the builder from the rank-span bound;
//   re-derived here per query with a loud prep assert), DELTA_k = 2^-10.
//   NR2_i = round(nr2_i * SCALE_REF)              (offline i32, cached)
//   NR_i  = max(1, round(k_inv_i * 2^10))         (offline i32, R4 clamp)
//   gamma = nr_q * 2^(e_ref - 10 - s - P)         (f64, per query)
//   K_i   = NR2_i - round(gamma * NR_i * dot_int) (f64 reconstruction, R2)
//   dot_int = sum_g (T01[g][b>>4] + T23[g][b&15])  (i32 accumulator, R5)
// Heap word = (order-preserving u32 of K) << 32 | node, where
//   ku(K) = (K as u32) ^ 0x8000_0000  — ascending ku == ascending K, ties
// break by node id ascending through the low word: byte-for-byte the
// champion's pack_key tie discipline (council §1.3, intra-walk proven).
// The per-lane f32 DIVIDE is gone: res_ok = ku < W0ku; cand_ok =
// ku < W0ku + TAU_int (one u32 saturating add per block, council §1.5).
// CROSS-WALK equivalence is FALSE by design (council §1.3): ties are created,
// never reversed; the champion comparison rides the EMPIRICAL gates (recall
// >= champion - 0.002 @ef128, evals creep <= +5%), never a bit-identity
// claim. NaN-free by construction (paper point).

const SC2_S_BITS: i32 = 8;
const SC2_E_REF: i32 = 7;     // SCALE_REF = 2^7 = 128 (this corpus — builder-manifest value)
const SC2_DELTA_K_EXP: i32 = 10;

pub static SC2_AUDIT_MAX: AtomicU64 = AtomicU64::new(0);
pub static SC2_AUDIT_CNT: AtomicU64 = AtomicU64::new(0);
pub static SC2_AUDIT_WBOUND: AtomicU64 = AtomicU64::new(0);
// f64 accumulators behind a Mutex — single-threaded walk, audit-only.
pub static SC2_AUDIT_SUM: std::sync::Mutex<f64> = std::sync::Mutex::new(0.0);

struct Sc2Derived {
    nr2: Vec<i32>,
    nr: Vec<i32>,
    nr_med: i32,         // median NR (the raw-dot tau translation slope anchor)
    scale: f64,          // 2^SC2_E_REF
    nr2_max: f64,        // cached source maxes (the per-query headroom assert
    k_inv_max: f64,      // must NOT re-scan 2x4MB per query — measured ~1ms
    max_abs_lv: f64,     // cold-cache per query at nq100, the bimodal killer)
    fnv_nr2: u64,
    fnv_nr: u64,
    clamps: u64,
}

static DERIVED: OnceLock<Sc2Derived> = OnceLock::new();

fn fnv_i32(v: &[i32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in v {
        for b in x.to_le_bytes() { h ^= b as u64; h = h.wrapping_mul(0x100_0000_01b3); }
    }
    h
}

/// Offline int arrays, derived in-engine at first dispatch from the engine's
/// OWN nr2/k_inv (zero new file dependencies at SC2-a; the builder's files
/// are the SC2-d substrate + the manifest FNV cross-check). Loud asserts:
/// R4 clamp count, i32 headroom, level freeze.
fn derived(e: &Rabitq) -> &'static Sc2Derived {
    DERIVED.get_or_init(|| {
        let n = e.nr.len();
        let scale = (1i64 << SC2_E_REF) as f64;
        let mut clamps = 0u64;
        let mut nr2 = Vec::with_capacity(n);
        let mut nr = Vec::with_capacity(n);
        for i in 0..n {
            let a = (e.nr2[i] as f64 * scale).round() as i64;
            let b = ((e.k_inv[i] as f64 * (1i64 << SC2_DELTA_K_EXP) as f64).round() as i64).max(1);
            if ((e.k_inv[i] as f64 * (1i64 << SC2_DELTA_K_EXP) as f64).round() as i64) < 1 { clamps += 1; }
            assert!(a.abs() < (1 << 30) && b < (1 << 30), "SC2 derived headroom");
            nr2.push(a as i32);
            nr.push(b as i32);
        }
        let mut nr_sorted = nr.clone();
        nr_sorted.sort_unstable();
        let nr_med = nr_sorted[n / 2];
        let d = Sc2Derived {
            fnv_nr2: fnv_i32(&nr2), fnv_nr: fnv_i32(&nr), nr_med,
            nr2_max: e.nr2.iter().map(|&v| (v as f64).abs()).fold(0.0f64, f64::max),
            k_inv_max: e.k_inv.iter().map(|&v| (v as f64).abs()).fold(0.0f64, f64::max),
            max_abs_lv: e.levels.as_ref().unwrap().iter().map(|&v| (v as f64).abs()).fold(0.0f64, f64::max),
            nr2, nr, scale, clamps };
        eprintln!("[sc2] DERIVED nr2 fnv={:016x} nr fnv={:016x} (manifest cross-check, T4 class) \
                   clamps_fired={} scale=2^{}",
            d.fnv_nr2, d.fnv_nr, d.clamps, SC2_E_REF);
        d
    })
}

/// Per-query int prep: exact-int pair tables (SC1 layout/algebra verbatim —
// the table FILL differs from RqPrep, the gather structure is identical),
// P by the SC1 loop (plus the YP_SC2_P_BUMP kill-path knob), gamma, and the
/// per-query headroom assert (the runtime safety net for SCALE_REF).
pub(crate) struct Sc2QPrep {
    pub(crate) t01: Vec<i16>,
    pub(crate) t23: Vec<i16>,
    pub(crate) gamma: f64,
    tau_int: u32,
    scale: f64,
    p_sel: i32,
    l1_abs: f64,
}

fn sc2_prep(e: &Rabitq, qq: &RqQuery, gg: usize, tau: f32, bump: i32, dmax: &(f64, f64, f64)) -> Sc2QPrep {
    sc2_prep_into(e, qq, gg, tau, bump, dmax, vec![0i16; gg * 16], vec![0i16; gg * 16])
}

// RULING F SLICE 1: identical arithmetic to sc2_prep, filling OWNED buffers
// (pooled under YP_WRAP_POOL — the caller checks out thread_local Vecs, moves
// them in here, and takes them back from the returned struct after the walk).
// Unconditional clear+zero-resize at entry (council condition C3) — the fill
// loop below overwrites every element anyway; the resize reproduces the
// original vec![0i16; gg*16] state exactly.
fn sc2_prep_into(e: &Rabitq, qq: &RqQuery, gg: usize, tau: f32, bump: i32, dmax: &(f64, f64, f64),
                 mut t01: Vec<i16>, mut t23: Vec<i16>) -> Sc2QPrep {
    let d = e.d;
    let lv = e.levels.as_ref().expect("SC2 is 2-bit-only");
    let (nr2_max, k_inv_max, max_abs_lv) = *dmax;
    let mut lint = [0i32; 4];
    for c in 0..4 { lint[c] = (lv[c] as f64 * (1i64 << SC2_S_BITS) as f64).round() as i32; }
    assert_eq!(lint, [-34, -10, 10, 34], "frozen L mismatch");
    let abs_l: [i32; 4] = [lint[0].abs(), lint[1].abs(), lint[2].abs(), lint[3].abs()];
    let max_abs_l = *abs_l.iter().max().unwrap();
    let qp = &qq.qp[..d];
    let dd = gg * 4; // scored dims (the kernel's group count x 4)
    let l1_abs: f64 = qp[..dd].iter().map(|&v| (v as f64).abs()).sum();
    let max_qp = qp[..dd].iter().map(|&v| v.abs()).fold(0f32, f32::max) as f64;
    let mut psel: i32 = 1;
    for p in 1..=12i32 {
        let term_q = (1u64 << (p - 1).max(0)) as f64 * l1_abs;
        let bal_ok = term_q <= dd as f64 * max_abs_l as f64 / 2.0;
        let qpq_max = (max_qp * (1u64 << p) as f64 + 0.5).ceil();
        let fit_ok = 2.0 * max_abs_l as f64 * qpq_max <= i16::MAX as f64;
        if bal_ok && fit_ok { psel = p; } else { break; }
    }
    psel += bump; // kill-path knob (raise P once on recall miss)
    let scale = (1i64 << SC2_E_REF) as f64;
    // per-query headroom assert (the SCALE_REF safety net): the rank-span
    // bound with THIS query's nr_q must fit i32 with margin. Maxes are the
    // CACHED load-time values (re-scanning 2x4MB here measured ~1ms cold per
    // query — the bimodal p50 killer, found by section timing 2026-10-25).
    let rank_span = nr2_max + 2.0 * k_inv_max * (qq.nr_q as f64) * max_abs_lv * (dd as f64).sqrt();
    assert!(rank_span * scale < (1u64 << 31) as f64,
        "SC2 SCALE_REF=2^{} headroom exceeded by this query set (nr_q={}) — re-derive SCALE_REF",
        SC2_E_REF, qq.nr_q);
    let gamma = qq.nr_q as f64 * 2f64.powi(SC2_E_REF - SC2_DELTA_K_EXP - SC2_S_BITS - psel);
    let tau_int = ((tau as f64) * scale).ceil().max(0.0) as u32;
    let sc = (1i64 << psel) as f64;
    let mut qpq = vec![0i32; dd];
    for j in 0..dd { qpq[j] = (qp[j] as f64 * sc).round() as i32; }
    t01.clear(); t01.resize(gg * 16, 0);
    t23.clear(); t23.resize(gg * 16, 0);
    for g in 0..gg {
        for ci in 0..4 { for cj in 0..4 {
            let a01 = lint[ci] * qpq[4 * g] + lint[cj] * qpq[4 * g + 1];
            let a23 = lint[ci] * qpq[4 * g + 2] + lint[cj] * qpq[4 * g + 3];
            assert!(a01.abs() <= i16::MAX as i32 && a23.abs() <= i16::MAX as i32, "SC2 table overflow");
            t01[g * 16 + (ci << 2) + cj] = a01 as i16;
            t23[g * 16 + (ci << 2) + cj] = a23 as i16;
        }}
    }
    Sc2QPrep { t01, t23, gamma, tau_int, scale, p_sel: psel, l1_abs }
}

#[inline(always)]
pub(crate) fn dot_int_row(carr: &[u8], off: usize, gg: usize, t01: &[i16], t23: &[i16]) -> i32 {
    // i32 accumulator (R5): 32 groups x |t| <= 17408 => <= 2^19.3, i16-exact
    // tables, single fixed-point sum (no per-group scales, no sum_mn).
    let mut di = 0i32;
    for g in 0..gg {
        let b = carr[off + g] as usize;
        di += t01[g * 16 + (b >> 4)] as i32 + t23[g * 16 + (b & 15)] as i32;
    }
    di
}

// ==================== SC2-d: the fused 320B .sc2rows substrate ====================
// Row format (FROZEN in SC2_0_SPEC_20261025.md, built by gf_sc2_build):
//   file hdr 64B: [0..5]"YPSC2" [5..8]ver(0,0,1) [8..16]n u64 [16..20]k u32
//                 [20..24]row_bytes u32 [24..32]deg_total u64 [32..40]edge FNV
//   per-row 320B: [0..256) 64 x u32 edges (u32::MAX-pad, LFED-class)
//                 [256..288) 32B 2-bit code  (== packed codes, T3)
//                 [288..292) NR2_i i32 / [292..296) NR_i i32 / [296..300) R_i i32
//                 [300..304) nr_i f32 / [304..320) 16B zero pad (T5)
// The walk's per-lane payload (code+NR2+NR) is exactly ONE 64B record line.
pub struct Sc2Rows {
    buf: Vec<u8>,     // owned allocation; the FILE IMAGE starts at `data_off`,
    data_off: usize,  // which is 64B-aligned (T6: record lines never straddle)
    n: usize,
}

impl Sc2Rows {
    pub const HDR: usize = 64;
    pub const ROW_BYTES: usize = 320;
    pub const REC_OFF: usize = 256;
    const NR2_OFF: usize = Self::REC_OFF + 32; // 288
    const NR_OFF: usize = Self::REC_OFF + 36;  // 292

    /// 64B-aligned base of the mapped file image.
    #[inline(always)]
    fn aligned(&self) -> &[u8] { &self.buf[self.data_off..] }

    /// The code gather view: base == first row's record line, so
    /// `view[id*ROW_BYTES + g]` is row id's code byte g (the constants sit in
    /// the SAME 64B line at +32/+36 — one touch serves the whole eval).
    #[inline(always)]
    fn codes_view(&self) -> &[u8] {
        let a = self.aligned();
        &a[Self::HDR + Self::REC_OFF..Self::HDR + self.n * Self::ROW_BYTES]
    }

    /// Per-lane K-recon constants from the row record (SC2-d fused read).
    #[inline(always)]
    fn nr2_of(&self, t: usize) -> i32 {
        let o = Self::HDR + t * Self::ROW_BYTES + Self::NR2_OFF;
        i32::from_le_bytes(self.aligned()[o..o + 4].try_into().unwrap())
    }
    #[inline(always)]
    fn nr_of(&self, t: usize) -> i32 {
        let o = Self::HDR + t * Self::ROW_BYTES + Self::NR_OFF;
        i32::from_le_bytes(self.aligned()[o..o + 4].try_into().unwrap())
    }
}

/// The int K reconstruction, one expression, two residence modes (SC2-d):
/// the fused row's NR2/NR are T4-verified identical to the derived sidecar
/// arrays at load, so both arms compute the SAME integer arithmetic.
#[inline(always)]
pub(crate) fn k_of(t: usize, di: i32, sp: &Sc2QPrep, rows: Option<&Sc2Rows>,
        nr2v: &[i32], nrv: &[i32]) -> i64 {
    match rows {
        Some(r) => r.nr2_of(t) as i64
            - (sp.gamma * r.nr_of(t) as f64 * di as f64).round() as i64,
        None => nr2v[t] as i64 - (sp.gamma * nrv[t] as f64 * di as f64).round() as i64,
    }
}

static SC2_ROWS: OnceLock<Option<Sc2Rows>> = OnceLock::new();

/// Load + tripwire the fused rows (once per process). None (with a LOUD
/// note) = fused path unavailable; the caller falls back to the sidecar
/// arrays (= YP_CORE=3 behavior). The loader re-runs the builder's T1-T5 +
/// T7 from disk against the header/.done witnesses per SC2_0_SPEC §3, and
/// T4/T3 against the ENGINE's own arrays (the runtime cross-boundary class).
fn rows_fused(e: &Rabitq) -> Option<&'static Sc2Rows> {
    SC2_ROWS.get_or_init(|| match sc2_rows_load(e) {
        Ok(r) => Some(r),
        Err(why) => {
            eprintln!("[sc2d] FUSED ROWS DISARMED: {why} — sidecar fallback (= mode 3)");
            None
        }
    }).as_ref()
}

/// EAGER fused-row preload (FIXED_OVERHEAD_AUDIT 2026-11-07, item #1): the
/// 320MB .sc2rows substrate used to load LAZILY inside the FIRST search()
/// call (SC2_ROWS get_or_init at first dispatch), charging its one-time cost
/// to qi=0 inside the e2e timing clock (~22µs/query at nq=10000×reps2).
/// Call once after engine build, BEFORE any timing clock starts: dispatch()'s
/// get_or_init then finds the substrate hot, so the walk itself is unchanged
/// (same load, same tripwires, same Some/None fork). No-op unless the armed
/// mode actually reads fused rows (YP_CORE=4/5) — modes 1-3 never touch the
/// file and are not burdened with the eager read.
pub fn eager_load(e: &Rabitq) {
    let m = mode();
    if m == 4 || m == 5 {
        rows_fused(e);
    }
}

fn sc2_rows_load(e: &Rabitq) -> Result<Sc2Rows, String> {
    let t0 = std::time::Instant::now();
    let path = std::env::var("YP_SC2_ROWS").map_err(|_| "YP_SC2_ROWS env unset".to_string())?;
    // gf_p2 poisoned-raw hardening: .done required, byte size + rec FNV inside.
    let done = std::fs::read_to_string(format!("{path}.done"))
        .map_err(|err| format!("{path}.done missing: {err}"))?;
    let tok: Vec<&str> = done.split_whitespace().collect();
    if tok.len() != 3 || tok[0] != "gf-sc2-v1" {
        return Err(format!("{path}.done malformed: {done:?}"));
    }
    let done_len: u64 = tok[1].parse().map_err(|_| format!(".done len parse: {done:?}"))?;
    let done_rec: u64 = u64::from_str_radix(tok[2], 16).map_err(|_| format!(".done fnv parse: {done:?}"))?;;
    let raw = std::fs::read(&path).map_err(|err| format!("read {path}: {err}"))?;
    if raw.len() as u64 != done_len {
        return Err(format!("size {len} != .done {done_len}", len = raw.len()));
    }
    // 64B-aligned in-memory base (T6): over-allocate, copy to the alignment.
    // (buf keeps a <=63B alignment tail after the image; every accessor is
    // bounded by HDR + n*ROW_BYTES, so the tail is never read.)
    // SC4 (gf-sc4-v1, 2026-10-25): YP_THP=1 asks for FAULT-TIME THP on this
    // ANONYMOUS image — the madvise must precede the first fault (write) of
    // the pages: MADV_HUGEPAGE on an untouched anon range makes the fault
    // itself allocate 2MB pages (the C3 verdict ~23:2x: anon THP engages;
    // file-backed mmap never collapses — this array is the natural anon
    // vehicle, and it was NOT covered by thp_ranges()). Contents are
    // bit-identical either way (zeroed, then copied); the paired RESDUMP FNV
    // gate is the arbiter (side-effect-free by construction). Default path
    // (YP_THP unset) keeps the exact vec![0u8; ..] allocation of record.
    let cap = raw.len() + 64;
    let mut buf: Vec<u8> = if std::env::var("YP_THP").map(|v| v == "1").unwrap_or(false) {
        let mut b = Vec::<u8>::with_capacity(cap);
        let base = b.as_mut_ptr() as usize;
        // madvise BEFORE any touch of the pages; round the range up to the
        // 4K page boundary (malloc does not contract page alignment).
        const PAGE: usize = 4096;
        let start = (base + PAGE - 1) & !(PAGE - 1);
        super::thp_hugepage("sc2rows", start as *const u8, cap - (start - base));
        // SAFETY: `cap` bytes are allocated (capacity == cap for u8); the
        // write below initializes every byte before set_len claims them.
        unsafe { std::ptr::write_bytes(b.as_mut_ptr(), 0u8, cap) };
        unsafe { b.set_len(cap) };
        b
    } else {
        vec![0u8; cap]
    };
    let data_off = buf.as_ptr().align_offset(64);
    buf[data_off..data_off + raw.len()].copy_from_slice(&raw);
    let img_len = raw.len();
    drop(raw);
    let b = &buf[data_off..data_off + img_len];
    // T1: magic/version/geometry vs the ENGINE (n from the live engine).
    if b.len() < Sc2Rows::HDR || &b[0..5] != b"YPSC2" || b[7] != 1 {
        return Err("T1 FAIL: magic/version".to_string());
    }
    let n = u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
    let k = u32::from_le_bytes(b[16..20].try_into().unwrap()) as usize;
    let row_bytes = u32::from_le_bytes(b[20..24].try_into().unwrap()) as usize;
    let hdr_dt = u64::from_le_bytes(b[24..32].try_into().unwrap());
    let hdr_ef = u64::from_le_bytes(b[32..40].try_into().unwrap());
    if n != e.nr.len() || k != 64 || row_bytes != Sc2Rows::ROW_BYTES {
        return Err(format!("T1 FAIL: header n={n} k={k} row_bytes={row_bytes} vs engine n={}",
            e.nr.len()));
    }
    if b.len() != Sc2Rows::HDR + n * Sc2Rows::ROW_BYTES {
        return Err("T1 FAIL: byte size != HDR + n*320".to_string());
    }
    // T2: edge region FNV + deg_total + contiguous-pad, full disk recompute.
    let mut h2 = 0xcbf2_9ce4_8422_2325u64;
    let mut dt2 = 0u64;
    for i in 0..n {
        let base = Sc2Rows::HDR + i * Sc2Rows::ROW_BYTES;
        let er: &[u32] = unsafe {
            std::slice::from_raw_parts(b.as_ptr().add(base) as *const u32, k)
        };
        let deg = er.iter().position(|&x| x == u32::MAX).unwrap_or(k);
        if er[deg..].iter().any(|&x| x != u32::MAX) {
            return Err(format!("T2 FAIL: row {i} non-contiguous pad"));
        }
        for &x in &er[..deg] {
            dt2 += 1;
            for by in x.to_le_bytes() { h2 ^= by as u64; h2 = h2.wrapping_mul(0x100_0000_01b3); }
        }
    }
    if dt2 != hdr_dt || h2 != hdr_ef {
        return Err(format!("T2 FAIL: deg {dt2}!={hdr_dt} fnv {h2:016x}!={hdr_ef:016x}"));
    }
    // T3 + T4: 256 deterministic LCG-sampled rows vs the ENGINE's own arrays
    // (same LCG as the builder — identical samples every process).
    let (carr, cstride) = e.code_array();
    let scale = (1i64 << SC2_E_REF) as f64;
    let dref = scale;
    let rv = e.rv.as_ref().ok_or("T4: engine rv array missing")?;
    struct Lcg(u64);
    impl Lcg {
        fn next_n(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) as usize) % n
        }
    }
    let mut lcg = Lcg(0x9e3779b97f4a7c15);
    let mut bad = 0usize;
    for _ in 0..256 {
        let i = lcg.next_n(n);
        let base = Sc2Rows::HDR + i * Sc2Rows::ROW_BYTES;
        if b[base + Sc2Rows::REC_OFF..base + Sc2Rows::REC_OFF + 32] != carr[i * cstride..i * cstride + 32] {
            bad += 1;
        }
        let g = |o: usize| i32::from_le_bytes(
            b[base + Sc2Rows::REC_OFF + o..base + Sc2Rows::REC_OFF + o + 4].try_into().unwrap());
        let want_nr2 = (e.nr2[i] as f64 * scale).round() as i32;
        let want_nr = ((e.k_inv[i] as f64 * (1i64 << SC2_DELTA_K_EXP) as f64).round() as i64).max(1) as i32;
        let want_r = (super::PRUNE_EPS0 as f64 * rv[i] as f64 * e.k_inv[i] as f64 * dref).ceil() as i32;
        let want_nrf = f32::from_le_bytes(
            b[base + Sc2Rows::REC_OFF + 44..base + Sc2Rows::REC_OFF + 48].try_into().unwrap());
        if g(32) != want_nr2 || g(36) != want_nr || g(40) != want_r || want_nrf != e.nr[i] {
            bad += 1;
        }
    }
    if bad > 0 {
        return Err(format!("T3/T4 FAIL: {bad}/256 sampled rows mismatch the engine arrays"));
    }
    // T5: FULL-N zero-pad scan ([304..320) of every record).
    for i in 0..n {
        let o = Sc2Rows::HDR + i * Sc2Rows::ROW_BYTES + Sc2Rows::REC_OFF + 48;
        if b[o..o + 16].iter().any(|&x| x != 0) {
            return Err(format!("T5 FAIL: row {i} non-zero pad"));
        }
    }
    // T6: the aligned base (by construction) — assert, don't assume.
    if (buf.as_ptr() as usize + data_off) % 64 != 0 || (Sc2Rows::HDR + Sc2Rows::REC_OFF) % 64 != 0 {
        return Err("T6 FAIL: base/record alignment".to_string());
    }
    // T7: full record-region FNV vs the .done witness (cold re-read class).
    let mut rec_fnv = 0xcbf2_9ce4_8422_2325u64;
    for i in 0..n {
        let o = Sc2Rows::HDR + i * Sc2Rows::ROW_BYTES + Sc2Rows::REC_OFF;
        for &x in &b[o..o + 64] { rec_fnv ^= x as u64; rec_fnv = rec_fnv.wrapping_mul(0x100_0000_01b3); }
    }
    if rec_fnv != done_rec {
        return Err(format!("T7 FAIL: record-region fnv {rec_fnv:016x} != .done {done_rec:016x}"));
    }
    eprintln!("[sc2d] FUSED ROWS attached: {path} (n={n} rows x 320B, T1-T5+T7 PASS, \
               edge_fnv={h2:016x} deg_total={dt2}, rec_fnv={rec_fnv:016x}, load={:.0}ms)",
        t0.elapsed().as_millis());
    Ok(Sc2Rows { buf, data_off, n })
}

/// The SC2-a int-key walk. Structural mirror of the SC0 staged walk (same
/// stage discipline, same per-32-block deferred admission with the block-
/// entry worst0 freeze and lazy end-of-block eviction, same EDGE_HOPS order,
/// same vskip counter reproduction) — the keys, the dot, and the admission
/// compares are int. Band OFF (SC2-b). RESDUMP FNV gates are WITHIN the mode
/// (new-engine anchors; cross-walk bit-identity is NOT claimed, council R7).
// ==================== RULING H (2026-11-10): resumable-walk machinery ======
// Council-signed design (Desktop/INTERLEAVE_SEAM_DESIGN_20261110.txt, amended):
// wm_setup = the walk entry (verbatim), wm_step = ONE loop iteration (the loop
// body verbatim; st.-prefixed mutated names; process-global counters batch
// into per-query accumulators, burst-added at wm_finish -> totals identical;
// Sheriff amendment 1: K=2 uses PER-PARTNER visited buffers + gens, passed as
// wm_step params). K=1 (flag OFF) drives setup -> steps -> finish and is
// byte-equivalent to the pre-refactor walk_int by construction. YP_INTERLEAVE
// arrives in Stage 2; the driver is dispatch-level.
#[inline(always)]
fn ku_of(k: i64) -> u32 { ((k as i32) as u32) ^ 0x8000_0000 }

struct WmState {
    candidates: MinHeap4,
    results: ResPool,
    edge_buf: Vec<u32>,
    seg: Vec<usize>,
    pop_count: usize,
    t_walk0: Option<std::time::Instant>,
    done: bool,
    // per-query accumulators for EVERY process-global counter (Sheriff
    // amendment 3): burst-added at wm_finish -> totals bit-identical.
    g_hops: u64, g_ehops: u64, g_vskip: u64,
    g_spops: u64, g_lanes: u64, g_sblocks: u64,
    g_ipops: u64, g_ievals: u64,
    g_skel: u64, g_stage: u64, g_blk: u64,
    g_npop: u64, g_sn: u64, g_st: u64, g_stn: u64, g_sn2: u64,
    g_t0: u64, g_cnt0: u64, g_acnt: u64,
}

struct WmCtx<'a> {
    e: &'a Rabitq,
    qq: &'a RqQuery,
    rows: Option<&'a Sc2Rows>,
    carr: &'a [u8],
    cstride: usize,
    lf: &'a super::LfEdges,
    lf_k: usize,
    gg: usize,
    scale: f64,
    sp: Sc2QPrep,
    kprep: Option<super::sc2_kernel::Sc2SplitPrep>,
    po: usize,
    pfgraph: bool,
    raw_keys: bool,
    use_kernel: bool,
    kernel_ok: bool,
    tau_dot: u32,
    ef: usize,
    prof: bool,
    audit: bool,
    hop_on: bool,
    vskip_on: bool,
    lv: &'a [f32],
    pooled_sp: bool,
    pooled_entries: bool,
}

#[allow(clippy::too_many_arguments)]
fn wm_setup<'a>(e: &'a Rabitq, ep: usize, qq: &'a RqQuery, ef: usize, visited: &mut [u32], gen: u32,
            use_kernel: bool, rows: Option<&'a Sc2Rows>, raw_keys: bool) -> (WmCtx<'a>, WmState) {
    let dv = derived(e);
    let nr2v = &dv.nr2;
    let nrv = &dv.nr;
    let scale = dv.scale;
    // RULING F SLICE 2: the two entry pools checked out of the thread_local
    // pool (C1) and cleared unconditionally at checkout (C3) via the two
    // allocation-only clear() methods (rabitq.rs). Capacity reuse only —
    // every walk decision sees the same empty-pool state as with_capacity.
    let pooled_entries = wrap_pool_on();
    let (mut s_candidates, mut s_results) = if pooled_entries {
        let (mut c, mut r) = ENTRY_BUFS.with(|p| p.replace((MinHeap4::with_capacity(0), ResPool::with_capacity(0))));
        c.clear(); r.clear();
        (c, r)
    } else {
        (MinHeap4::with_capacity(ef), ResPool::with_capacity(ef))
    };
    let tau = Rabitq::explore_tau();
    let hop_on = hops_enabled();
    let vskip_on = vskip_enabled();
    let lf = e.lightfoot.as_ref().unwrap();
    let lf_k = lf.k;
    let prep2 = qq.prep2.as_ref().unwrap();
    let gg = prep2.groups;
    let (carr, cstride) = match rows {
        // SC2-d: the kernel/dot gathers the 32B code at REC_OFF of each 320B
        // row (the codes_view base IS the first row's record line, so
        // id*ROW_BYTES lands on the record: ONE 64B line carries code+NR2+
        // NR+R+nr — the whole per-lane payload, T6).
        Some(r) => (r.codes_view(), Sc2Rows::ROW_BYTES),
        None => e.code_array(),
    };
    let po = e.gf_po();
    let pfgraph = pfgraph_on();
    // RULING F SLICE 1: env hoist (OnceLock — env is process-static; the
    // per-query read vs cached read returns the same value, zero semantics).
    let bump = sc2_bump();
    // RULING F SLICE 1: Sc2QPrep's two table Vecs checked out of the
    // thread_local pool (C1), filled by the identical arithmetic (C3 clear at
    // entry inside sc2_prep_into), returned to the pool after the drain.
    let pooled_sp = wrap_pool_on();
    let (sp_t01, sp_t23) = if pooled_sp {
        SP_BUFS.with(|p| p.replace((Vec::new(), Vec::new())))
    } else {
        (Vec::new(), Vec::new())
    };
    let sp = sc2_prep_into(e, qq, gg, tau, bump, &(dv.nr2_max, dv.k_inv_max, dv.max_abs_lv),
                           sp_t01, sp_t23);
    let audit = audit_on();
    // SC2-c: the batch kernel needs gg % 16 == 0 (the 8x16 transpose tiles);
    // anything else falls back to the scalar dot per lane, loud once.
    let kernel_ok = use_kernel && gg % 16 == 0 && gg <= 64;
    if use_kernel && !kernel_ok && !SC2C_BANNER.swap(true, Ordering::Relaxed) {
        eprintln!("[sc2c] batch kernel unsupported for gg={gg} (need gg % 16 == 0, <= 64) — \
                   scalar int dot per lane");
    }
    let kprep = if kernel_ok {
        Some(super::sc2_kernel::build_split_prep(&sp.t01, &sp.t23, gg))
    } else {
        None
    };
    let lv = e.levels.as_ref().unwrap();
    let prof = prof_on();


    // GF_A3 (2026-10-25): the landmark-overlay entry — greedy descent on the
    // tiny coarse graph (YP_A3=1, default OFF) replaces the FIXED layer-0
    // entry with the landing landmark of the query's own basin. Overlay
    // evals are counted SEPARATELY (gf_a3 counters), never in pops/edge_evals;
    // the descent ns ride inside the walk clock (the walk-p50 delta is an
    // honest net). Tripwire failure = loud champion-entry fallback.
    let ep = if super::gf_a3::on() {
        match super::gf_a3::overlay(e) {
            Some(ov) => {
                let t_a3 = if prof { Some(std::time::Instant::now()) } else { None };
                let (lep, ev) = super::gf_a3::descent(ov, &sp, carr, cstride, gg,
                                                      rows, nr2v, nrv);
                super::gf_a3::A3_EVALS.fetch_add(ev, Ordering::Relaxed);
                super::gf_a3::A3_DESCENTS.fetch_add(1, Ordering::Relaxed);
                if let Some(t) = t_a3 {
                    super::gf_a3::A3_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                lep
            }
            None => ep,
        }
    } else { ep };

    // RAW-DOT (YP_CORE=5): the candidate-margin tau lives in K units;
    // translate ONCE per query to dot_int units via the query-level slope at
    // the corpus-median NR (the per-lane slope gamma*NR_i varies across norm
    // scales — the median is the representative; tau=0, the gate default, is
    // translation-invariant). The s_results-side compare rides the same raw
    // units, so only the candidate gate consumes tau_dot.
    let tau_dot = if raw_keys {
        (sp.tau_int as f64 / (sp.gamma * dv.nr_med as f64)).round().max(0.0) as u32
    } else {
        sp.tau_int
    };
    // Entry: ONE int key for both pools (in the supported config the
    // champion's candidate key == rank key; lambda/exact/pq are disarmed by
    // the support check).
    let eoff = ep * cstride;
    let di = dot_int_row(carr, eoff, gg, &sp.t01, &sp.t23);
    let ke = if raw_keys { -(di as i64) } else { k_of(ep, di, &sp, rows, nr2v, nrv) };
    let w0 = (ku_of(ke) as u64) << 32 | ep as u64;
    s_candidates.push(w0);
    s_results.push(w0);
    visited[ep] = gen;

    // RULING F SLICE 3: stage scratch checked out of the thread_local pool
    // (C1), cleared unconditionally at checkout (C3). Capacity reuse only —
    // the staged contents are rebuilt identically every row.
    let max_blk = lf_k.div_ceil(32);
    let (mut s_edge_buf, mut s_seg) = if wrap_pool_on() {
        let (mut eb, mut sg) = INT_BUFS.with(|p| p.replace((Vec::new(), Vec::new())));
        eb.clear(); sg.clear();
        (eb, sg)
    } else {
        (Vec::with_capacity(lf_k), Vec::with_capacity(max_blk))
    };
    (
        WmCtx {
            e, qq, rows, carr, cstride, lf, lf_k, gg, scale, sp, kprep, po, pfgraph,
            raw_keys, use_kernel, kernel_ok, tau_dot, ef, prof, audit, hop_on, vskip_on, lv,
            pooled_sp, pooled_entries,
        },
        WmState {
            candidates: s_candidates, results: s_results,
            edge_buf: s_edge_buf, seg: s_seg,
            pop_count: 0,
            t_walk0: if prof { Some(std::time::Instant::now()) } else { None },
            done: false,
            g_hops: 0, g_ehops: 0, g_vskip: 0,
            g_spops: 0, g_lanes: 0, g_sblocks: 0,
            g_ipops: 0, g_ievals: 0,
            g_skel: 0, g_stage: 0, g_blk: 0,
            g_npop: 0, g_sn: 0, g_st: 0, g_stn: 0, g_sn2: 0,
            g_t0: 0, g_cnt0: 0, g_acnt: 0,
        },
    )
}

/// ONE walk iteration (the loop body verbatim). `visited` is the CALLER's
/// buffer tagged with THIS query's `gen` (per-partner under K=2 — Sheriff
/// amendment 1).
#[allow(clippy::too_many_arguments)]
fn wm_step(ctx: &WmCtx, st: &mut WmState, visited: &mut [u32], gen: u32) {
    let WmCtx { e, qq, carr, cstride, lf, lv, .. } = ctx;
    let rows = ctx.rows;
    let gg = ctx.gg; let scale = ctx.scale; let cstride = ctx.cstride;
    let po = ctx.po; let pfgraph = ctx.pfgraph; let raw_keys = ctx.raw_keys;
    let kernel_ok = ctx.kernel_ok; let tau_dot = ctx.tau_dot; let ef = ctx.ef;
    let prof = ctx.prof; let audit = ctx.audit; let hop_on = ctx.hop_on; let vskip_on = ctx.vskip_on;
    let sp = &ctx.sp;
    let kprep = &ctx.kprep;
    let dv = derived(e);
    let nr2v = &dv.nr2;
    let nrv = &dv.nr;
        let t_pop0 = if prof { Some(std::time::Instant::now()) } else { None };
        let cword = st.candidates.pop();
        let cku = (cword >> 32) as u32;      // order-preserving K of the pop
        let cidx = unpack_node(cword);
        st.pop_count += 1;
        // TERMINAL CHECK FIRST (the champion's HOPS order: terminal pops
        // account nothing). Int compare in order-preserving space.
        if st.results.len() >= ef && cku > (st.results.peek().unwrap() >> 32) as u32 {
            { st.done = true; return; }
        }
        if hop_on {
            st.g_hops += 1;
        }
        // 2026-11-11 (council mechanism seat): same decoupling as the
        // walk_int copy above — trace under YP_POPTRACE, counters under
        // YP_COUNT_HOPS.
        if poptrace_enabled() && st.pop_count <= 40 {
            eprintln!("[trace] pop#{} node={} key={:+.4} q={:.0} results={}/{} worst={:+.4} queue={}",
                st.pop_count, cidx, ((cku ^ 0x8000_0000) as i32) as f64 / scale,
                qq.nr_q, st.results.len(), ef,
                st.results.peek().map(|w| ((w >> 32) as u32 ^ 0x8000_0000) as i32 as f64 / scale).unwrap_or(f64::NAN),
                st.candidates.len());
        }
        let cedges: &[u32] = lf.edges(cidx as usize);
        if !cedges.is_empty() {
            unsafe { prefetch(cedges.as_ptr()) };
        }
        for &to in cedges.iter().take(4) {
            unsafe { prefetch(carr.as_ptr().add(to as usize * cstride)) };
        }
        let deg = cedges.len();

        let t_prof = if prof { Some(std::time::Instant::now()) } else { None };
        let t_stage = if prof { Some(std::time::Instant::now()) } else { None };
        if let (Some(tp), true) = (t_pop0, prof) {
            st.g_skel += tp.elapsed().as_nanos() as u64;
        }

        // ---- STAGE: identical to SC0 (visited-mark at stage time, st.seg ends
        // per 32-block of the ORIGINAL row). GF_SE (YP_GF_SED>0): the sorted
        // row's positions >= cap are staged-marked but NOT evaluated (the
        // fixed-D early-exit); with cap=0 every condition below reduces to
        // the champion body textually.
        let sed = se_cap();
        if sed > 0 && !GFSE_BANNER.swap(true, Ordering::Relaxed) {
            eprintln!("[gf-se] ARMED: sorted-edge early-exit (YP_GF_SED={sed}: rows are sorted \
                       strongest-first by the cached edge distance — positions >= {sed} not \
                       evaluated; visited discipline mark-all = champion)");
        }
        st.edge_buf.clear();
        st.seg.clear();
        for (pos, &to) in cedges.iter().enumerate() {
            let t = to as usize;
            let capped = sed > 0 && pos >= sed;
            if visited[t] != gen {
                visited[t] = gen;
                if !capped {
                    st.edge_buf.push(to);
                }
            }
            if capped { continue; }
            if pos % 32 == 31 || pos + 1 == deg {
                st.seg.push(st.edge_buf.len());
            } else if sed > 0 && pos + 1 == sed {
                // the cap lands mid-block (D=20/24 < 32): close the final
                // partial block at exactly position D.
                st.seg.push(st.edge_buf.len());
            }
        }
        let nstaged = st.edge_buf.len();
        if let Some(ts) = t_stage {
            st.g_stage += ts.elapsed().as_nanos() as u64;
        }
        let t_blocks = if prof { Some(std::time::Instant::now()) } else { None };
        st.g_spops += 1;
        st.g_lanes += nstaged as u64;
        st.g_ipops += 1;
        st.g_ievals += nstaged as u64;

        if po > 0 {
            for &id in st.edge_buf.iter().take(po) {
                unsafe { prefetch(carr.as_ptr().add(id as usize * cstride)) };
            }
        }

        // ---- EVAL + ADMISSION per 32-block: int dot per staged lane, int
        // keys, ascending-u32 sort, worst0-frozen sweep, lazy eviction.
        // RULING M M2-1: drain attribution timer pairs (YP_DRAIN_PROF only).
        let dprof = drain_prof_on();
        let mut td_key = 0u64;
        let mut td_adm = 0u64;
        let mut seg_start = 0usize;
        for &seg_end in &st.seg {
            if seg_end == seg_start {
                if vskip_on {
                    st.g_vskip += 1;
                    if !VSKIP_BANNER.swap(true, Ordering::Relaxed) {
                        eprintln!("[yp-vskip] ARMED: visited-only block skip fired (pop_count={})", st.pop_count);
                    }
                }
                continue;
            }
            let mut adm: [(u32, u32); 32] = [(0, 0); 32]; // (ku, node)
            let mut nad = 0usize;
            let mut ci = seg_start;
            while ci < seg_end {
                let cnt = (seg_end - ci).min(8);
                let ids8 = &st.edge_buf[ci..ci + cnt];
                let mut di8 = [0i32; 8];
                if kernel_ok {
                    // SC2-c: the batch int SIMD dot consumes the chunk; the
                    // K reconstruction/admission below is unchanged (f64 recon
                    // per lane — R2 forbids f32).
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        super::sc2_kernel::dot_int_batch(
                            kprep.as_ref().unwrap(), carr, ids8, cstride, 0, gg, &mut di8);
                    }
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        super::sc2_kernel::dot_int_batch_x86(
                            kprep.as_ref().unwrap(), &sp.t01, &sp.t23,
                            carr, ids8, cstride, 0, gg, &mut di8);
                    }
                    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                    super::sc2_kernel::dot_int_rows_scalar(
                        carr, ids8, cstride, 0, gg, &sp.t01, &sp.t23, &mut di8);
                } else {
                    for (j, &id) in ids8.iter().enumerate() {
                        di8[j] = dot_int_row(carr, id as usize * cstride, gg, &sp.t01, &sp.t23);
                    }
                }
                for j in 0..cnt {
                let id = ids8[j];
                let t = id as usize;
                let di = di8[j];
                // RULING M M2-1: key-computation timer (pair inside the loop;
                // reads only — the measured code below is byte-unchanged).
                let tk0 = if dprof { Some(std::time::Instant::now()) } else { None };
                // RAW-DOT: the admission key IS the (negated, order-
                // preserving) int dot — zero per-lane math in the eval loop.
                let ku = if raw_keys {
                    ku_of(-(di as i64))
                } else {
                    ku_of(k_of(t, di, sp, rows, nr2v, nrv))
                };
                if let Some(tk) = tk0 { td_key += tk.elapsed().as_nanos() as u64; }
                if audit {
                    // calibration stays on the int-K scale (the audit quantity
                    // is |K*DELTA_ref - rank_f32| — recomputed here only when
                    // armed; the eval loop stays epilogue-free in raw mode).
                    let k = k_of(t, di, sp, rows, nr2v, nrv);
                    // the calibration quantity, live: |K*DELTA_ref - rank_f32|
                    // with rank_f32 = the champion batch key expression.
                    let mut dot_lv = 0f32;
                    let off = t * cstride;
                    for g in 0..gg {
                        let b = carr[off + g];
                        dot_lv += lv[((b >> 6) & 3) as usize] * qq.qp[g * 4]
                            + lv[((b >> 4) & 3) as usize] * qq.qp[g * 4 + 1]
                            + lv[((b >> 2) & 3) as usize] * qq.qp[g * 4 + 2]
                            + lv[(b & 3) as usize] * qq.qp[g * 4 + 3];
                    }
                    let rank_f32 = e.nr2[t] - e.k_inv[t] * (qq.nr_q * dot_lv);
                    let err = ((k as f64 / scale) - rank_f32 as f64).abs();
                    let cur_max = f64::from_bits(SC2_AUDIT_MAX.load(Ordering::Relaxed));
                    if err > cur_max {
                        SC2_AUDIT_MAX.store(f64::to_bits(err), Ordering::Relaxed);
                    }
                    // deterministic per-pair bound ratio (SC1 G3 class):
                    // bound = k_inv*nr_q*E_dot*2^-(s+P) + 2 rounding units.
                    let mut absum = 0i64;
                    for g in 0..gg {
                        absum += abs_byte_fast(carr[off + g] as usize, lv) as i64;
                    }
                    let e_dot = absum as f64 / 2.0
                        + (1u64 << (sp.p_sel - 1).max(0)) as f64 * sp.l1_abs;
                    let bound = (e.k_inv[t] as f64) * (qq.nr_q as f64) * e_dot
                        / (1i64 << (SC2_S_BITS + sp.p_sel)) as f64 + 2.0 / scale;
                    let ratio = err / bound;
                    let wr = f64::from_bits(SC2_AUDIT_WBOUND.load(Ordering::Relaxed));
                    if ratio > wr { SC2_AUDIT_WBOUND.store(f64::to_bits(ratio), Ordering::Relaxed); }
                    *SC2_AUDIT_SUM.lock().unwrap() += err;
                    st.g_acnt += 1;
                }
                adm[nad] = (ku, id);
                nad += 1;
                }
                ci += cnt;
            }
            st.g_sblocks += 1;
            // Build #1-real (2026-10-27): per-block admission sort REMOVED in
            // walk_int (the HOT int-key path, YP_CORE=2..5). Same proof as
            // Step A, STRONGER basis: keys are integer u64 total order (.cmp,
            // no NaN edge). The sweep is per-item gated (res_ok/cand_ok) and
            // st.results/st.candidates are total-order heaps, so admitted SETS are
            // gather-order-independent; the ascending sort only fed the
            // monotone break. Break removed with it (incorrect w/o order).
            // RULING M M2-1: admission-sweep timer (pair around sweep+truncate).
            let ta0 = if dprof { Some(std::time::Instant::now()) } else { None };
            let len0 = st.results.len();
            let w0ku = (st.results.peek().unwrap() >> 32) as u32;
            let mut nres = 0usize;
            for &(ku, t) in adm.iter().take(nad) {
                let cur = len0 + nres;
                let res_ok = cur < ef || ku < w0ku;
                let cand_ok = cur < ef || ku < w0ku.saturating_add(tau_dot);
                if cand_ok {
                    st.candidates.push((ku as u64) << 32 | t as u64);
                    if pfgraph {
                        unsafe { prefetch(lf.row(t as usize).as_ptr()) };
                    }
                }
                if res_ok {
                    st.results.push((ku as u64) << 32 | t as u64);
                    nres += 1;
                }
            }
            while st.results.len() > ef {
                st.results.pop();
            }
            if let Some(ta) = ta0 { td_adm += ta.elapsed().as_nanos() as u64; }
            seg_start = seg_end;
        }
        if dprof && td_key + td_adm > 0 {
            DRAIN_PROF_SUM_KEY.fetch_add(td_key, Ordering::Relaxed);
            DRAIN_PROF_SUM_ADM.fetch_add(td_adm, Ordering::Relaxed);
            DRAIN_PROF_CNT_BLK.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(tb) = t_blocks {
            st.g_blk += tb.elapsed().as_nanos() as u64;
        }
        if hop_on {
            st.g_ehops += deg as u64;
        }
        if let (Some(t0), true) = (t_prof, prof) {
            let ns = t0.elapsed().as_nanos() as u64;
            if nstaged > 0 {
                st.g_npop += 1;
                st.g_sn += nstaged as u64;
                st.g_st += ns;
                st.g_stn += ns * nstaged as u64;
                st.g_sn2 += (nstaged as u64) * (nstaged as u64);
            } else {
                st.g_t0 += ns;
                st.g_cnt0 += 1;
            }
        }
}

fn wm_finish(ctx: WmCtx, mut st: WmState, zslot: usize) -> Vec<(usize, f32)> {
    let WmCtx { e, rows, carr, cstride, gg, scale, sp, raw_keys, pooled_sp,
                pooled_entries, .. } = ctx;
    let dv = derived(e);
    let nr2v = &dv.nr2;
    let nrv = &dv.nr;
    // counter burst (Sheriff amendment 3): totals bit-identical to the
    // pre-refactor per-step fetch_add stream.
    crate::float_hnsw::HOPS.fetch_add(st.g_hops, Ordering::Relaxed);
    crate::float_hnsw::EDGE_HOPS.fetch_add(st.g_ehops, Ordering::Relaxed);
    VSKIP_BLOCKS.fetch_add(st.g_vskip, Ordering::Relaxed);
    SC0_STAGED_POPS.fetch_add(st.g_spops, Ordering::Relaxed);
    SC0_STAGED_LANES.fetch_add(st.g_lanes, Ordering::Relaxed);
    SC0_STAGED_BLOCKS.fetch_add(st.g_sblocks, Ordering::Relaxed);
    SC2_INT_POPS.fetch_add(st.g_ipops, Ordering::Relaxed);
    SC2_INT_EVALS.fetch_add(st.g_ievals, Ordering::Relaxed);
    SC2_PROF_SUM_SKEL.fetch_add(st.g_skel, Ordering::Relaxed);
    SC2_PROF_SUM_STAGE.fetch_add(st.g_stage, Ordering::Relaxed);
    SC2_PROF_SUM_BLOCK.fetch_add(st.g_blk, Ordering::Relaxed);
    SC2_PROF_NPOP.fetch_add(st.g_npop, Ordering::Relaxed);
    SC2_PROF_SUM_N.fetch_add(st.g_sn, Ordering::Relaxed);
    SC2_PROF_SUM_T.fetch_add(st.g_st, Ordering::Relaxed);
    SC2_PROF_SUM_TN.fetch_add(st.g_stn, Ordering::Relaxed);
    SC2_PROF_SUM_N2.fetch_add(st.g_sn2, Ordering::Relaxed);
    SC2_PROF_SUM_T0.fetch_add(st.g_t0, Ordering::Relaxed);
    SC2_PROF_CNT_T0.fetch_add(st.g_cnt0, Ordering::Relaxed);
    SC2_AUDIT_CNT.fetch_add(st.g_acnt, Ordering::Relaxed);
    if let Some(tw) = st.t_walk0 {
        SC2_PROF_SUM_WALK.fetch_add(tw.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    let zl = zlog_on() && !KZ_FIN_DONE.swap(true, Ordering::Relaxed);
    let pqd = pqdist_on();
    if pqd { pqdist_push(&st); }
    let mut out: Vec<(usize, f32)> = Vec::with_capacity(st.results.len());
    while !st.results.is_empty() {
        let w = st.results.pop();
        if zl { let mut g = KZBUF.lock().unwrap(); let v = if zslot == 2 { &mut g.2 } else { &mut g.3 }; if v.len() < 140 { v.push(w); } }
        let node = unpack_node(w) as usize;
        let k = if raw_keys {
            // Rank-re-key the final pool (O(ef) per query — the dots are
            // recomputed ONLY for the <=ef surviving nodes, never per eval):
            // the certified band machinery downstream consumes rank-unit keys
            // (anchor + eps), so raw-dot exits would silently void the
            // certificate. The walk's ADMISSIONS were raw; the band sees the
            // same est keys as mode 4, on a differently-composed pool.
            let di = dot_int_row(carr, node * cstride, gg, &sp.t01, &sp.t23);
            k_of(node, di, &sp, rows, nr2v, nrv)
        } else {
            (((w >> 32) as u32 ^ 0x8000_0000) as i32) as i64
        };
        // rank-scale reconstruction for the verify-side f32 band machinery
        // (YP_BAND verify cut consumes rank-unit keys; int quantization at
        // DELTA_ref = 2^-{} is finer than f32 ulp at this corpus's rank
        // magnitudes — see SC2_0_SPEC).
        out.push((node, (k as f64 / scale) as f32));
    }
    // RULING F SLICES 1+3: return the pooled buffers (sp tables + stage
    // scratch) to their thread_local pools. The walk is done with all four;
    // contents are irrelevant after this point (C3: the next checkout clears).
    if pooled_sp {
        let Sc2QPrep { t01, t23, .. } = sp;
        SP_BUFS.with(|p| { *p.borrow_mut() = (t01, t23); });
        INT_BUFS.with(|p| { *p.borrow_mut() = (st.edge_buf, st.seg); });
    }
    if pooled_entries {
        ENTRY_BUFS.with(|p| { *p.borrow_mut() = (st.candidates, st.results); });
    }
    // RULING H Stage 2' R1-extension: one-shot finish dump (debug only) —
    // the drained (id, key-bits) stream of the FIRST finished walk per
    // process; K1 control vs K2 partner A settles set-vs-order.
    if k2_debug() && !K2_FIN_DONE.swap(true, Ordering::Relaxed) {
        for &(id, k) in &out {
            eprintln!("[k2fin] {id} {:08x}", k.to_bits());
        }
    }
    out
}

fn walk_int(e: &Rabitq, ep: usize, qq: &RqQuery, ef: usize,
            visited: &mut [u32], gen: u32, use_kernel: bool,
            rows: Option<&Sc2Rows>, raw_keys: bool) -> Vec<(usize, f32)> {
    let (ctx, mut st) = wm_setup(e, ep, qq, ef, visited, gen, use_kernel, rows, raw_keys);
    // R1 (Stage 2' pre-reg): K=1 CONTROL poplog — first walk of the process,
    // first 20 steps, post-step WmState read only (wm_step frozen).
    let dbg = k2_debug() && !K2_DBG_DONE.swap(true, Ordering::Relaxed);
    if dbg { eprintln!("[k2dbg] entry ep={ep}"); }
    let zl = zlog_on() && !KZLOG_ARMED.load(Ordering::Relaxed);
    if zl { zlog_arm(); }
    let wl = w0ku_on();
    let qidx = if wl { W0KU_Q.fetch_add(1, Ordering::Relaxed) } else { u32::MAX };
    let mut dk = 0usize;
    let mut zk = 0usize;
    while !st.done && !st.candidates.is_empty() {
        wm_step(&ctx, &mut st, visited, gen);
        if dbg && dk < 200 { k2dbg_dump("k1", dk, &st); dk += 1; }
        if zl && zk < 160 { zlog_push(0, &st); zk += 1; }
        if wl && qidx < 500 { w0ku_push(qidx, st.pop_count, &st); }
    }
    wm_finish(ctx, st, 2)
}

// ---- RULING H STAGE 2' (2026-11-10): K=2 interleaved pair walk, rescue
// round with pre-registered R1/R2 instrumentation. Council R1-R4 binding.
thread_local! {
    static K2_VISITED: std::cell::RefCell<(Vec<u32>, Vec<u32>)> = std::cell::RefCell::new((Vec::new(), Vec::new()));
}
static K2_GEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
static K2_DBG_DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static K2_FIN_DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn k2_debug() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("YP_K2_DEBUG").map(|v| v == "1").unwrap_or(false))
}

// H-3 STEP 3: zero-allocation logger (pre-registered above). Records pushed
// post-step from the drivers only; dumped once at process exit via atexit.
fn zlog_on() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("YP_K2_ZLOG").map(|v| v == "1").unwrap_or(false))
}
type Zr = (u32, bool, u32, u32, u64, u64);
// Process-global (NOT thread_local — thread_locals are destroyed before
// libc::atexit handlers run, which silently voided the first version).
// Single-threaded by construction here (the K=2 walk is one thread;
// ypc_mt never reaches sc_core). Mutex is uncontended; capacity reserved
// at arm time -> zero allocation during the walk.
static KZBUF: std::sync::Mutex<(Vec<Zr>, Vec<Zr>, Vec<u64>, Vec<u64>)> = std::sync::Mutex::new((Vec::new(), Vec::new(), Vec::new(), Vec::new()));
static KZLOG_ARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static KZ_FIN_DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn zlog_push(slot: usize, st: &WmState) {
    let w0ku = st.results.peek().map(|w| w >> 32).unwrap_or(0);
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &e in &st.edge_buf {
        for b in e.to_le_bytes() { h ^= b as u64; h = h.wrapping_mul(0x0000_0100_0000_01b3); }
    }
    let mut g = KZBUF.lock().unwrap();
    let v: &mut Vec<Zr> = if slot == 0 { &mut g.0 } else { &mut g.1 };
    v.push((st.pop_count as u32, st.done,
        st.candidates.len() as u32, st.results.len() as u32, w0ku, h));
}
extern "C" fn kzlog_report() {
    if !zlog_on() { return; }
    let g = match KZBUF.lock() { Ok(g) => g, Err(_) => return };
    for (tag, v) in [("k1", &g.2), ("k2a", &g.3)] {
        for (k, w) in v.iter().enumerate() {
            eprintln!("[kzdrain] {tag} pop#{k} word={w:016x}");
        }
    }
    for (tag, v) in [("k1", &g.0), ("k2a", &g.1)] {
        for (k, r) in v.iter().enumerate() {
            eprintln!("[kzlog] {tag} step={k} pop_count={} done={} cand_len={} res_len={} w0ku={:08x} staged_fnv={:016x}",
                r.0, r.1, r.2, r.3, r.4 as u32, r.5);
        }
    }
}
fn zlog_arm() {
    if zlog_on() && !KZLOG_ARMED.swap(true, Ordering::Relaxed) {
        let mut g = KZBUF.lock().unwrap();
        g.0.reserve_exact(200); g.1.reserve_exact(200); g.2.reserve_exact(140); g.3.reserve_exact(140); // before any step: zero alloc in the walk
        drop(g);
        unsafe { libc::atexit(kzlog_report) };
    }
}

// RULING M-2 (architect micro-ruling 2026-11-10): per-query pops/evals
// distribution for the steering ceiling (Skeptic heavy-tail check).
// APPROVED SPEC: flag YP_PQDIST=1 (default OFF); records (pops, evals) per
// query from the EXISTING Stage-1 per-query accumulators (st.g_ipops /
// st.g_ievals) — NO new walk instrumentation; append in wm_finish
// (driver-side ONLY; wm_step / pools / output bits untouched); atexit dump
// min/median/p90/p99/max + decile histogram. Measurement-only, never banked.
fn pqdist_on() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("YP_PQDIST").map(|v| v == "1").unwrap_or(false))
}
static PQDIST_BUF: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());
static PQDIST_ARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// RULING SHERIFF#5 GO (2026-11-10): per-pop w0ku contraction trace.
// APPROVED SPEC with one disclosed deviation: the pre-reg's `cku` field
// requires MinHeap4::peek from sc_core — module-private (pool code,
// binding condition 1 forbids touching it). Recorded w0ku-ONLY (the
// contraction signal the question needs); cku omitted. Driver-side
// post-step read of st only; wm_step FROZEN; zero-alloc (reserve at
// arm); atexit CSV dump; measurement-only, never banked.
fn w0ku_on() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("YP_W0KU_TRACE").map(|v| v == "1").unwrap_or(false))
}
static W0KU_BUF: std::sync::Mutex<Vec<(u32, u32, u64)>> = std::sync::Mutex::new(Vec::new());
static W0KU_Q: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
fn w0ku_push(qidx: u32, pop: usize, st: &WmState) {
    static ARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !ARMED.swap(true, Ordering::Relaxed) {
        W0KU_BUF.lock().unwrap().reserve(120_000);
        unsafe { libc::atexit(w0ku_report) };
    }
    let w0ku = st.results.peek().map(|w| w >> 32).unwrap_or(0);
    let mut g = W0KU_BUF.lock().unwrap();
    if g.len() < 120_000 { g.push((qidx, pop as u32, w0ku)); }
}
extern "C" fn w0ku_report() {
    if !w0ku_on() { return; }
    let g = match W0KU_BUF.lock() { Ok(g) => g, Err(_) => return };
    for r in g.iter() {
        eprintln!("[w0ku] q={} pop={} w0ku={:08x}", r.0, r.1, r.2 as u32);
    }
}
fn pqdist_push(st: &WmState) {
    if !PQDIST_ARMED.swap(true, Ordering::Relaxed) {
        PQDIST_BUF.lock().unwrap().reserve(120000);
        unsafe { libc::atexit(pqdist_report) };
    }
    PQDIST_BUF.lock().unwrap().push((st.g_ipops, st.g_ievals));
}
extern "C" fn pqdist_report() {
    if !pqdist_on() { return; }
    let g = match PQDIST_BUF.lock() { Ok(g) => g, Err(_) => return };
    let n = g.len();
    if n == 0 { eprintln!("[pqdist] EMPTY"); return; }
    for (name, idx) in [("pops", 0usize), ("evals", 1usize)] {
        let mut v: Vec<u64> = g.iter().map(|r| if idx == 0 { r.0 } else { r.1 }).collect();
        v.sort_unstable();
        let pct = |p: f64| v[((n as f64 - 1.0) * p) as usize];
        eprintln!("[pqdist] {name}: n={} min={} p10={} p50={} p90={} p99={} max={} p99/p50={:.2}",
            n, v[0], pct(0.10), pct(0.50), pct(0.90), pct(0.99), v[n-1],
            pct(0.99) as f64 / pct(0.50).max(1) as f64);
        let mut hist = [0u64; 10];
        let lo = v[0]; let hi = v[n-1].max(lo + 1);
        for &x in &v { let b = (((x - lo) as f64 / (hi - lo) as f64) * 9.999) as usize; hist[b.min(9)] += 1; }
        eprintln!("[pqdist] {name} deciles(frac): {:?}", hist.map(|c| c as f64 / n as f64));
    }
}
fn pqdist_arm() {
    if pqdist_on() && !PQDIST_ARMED.swap(true, Ordering::Relaxed) {
        PQDIST_BUF.lock().unwrap().reserve(120000);
        unsafe { libc::atexit(pqdist_report) };
    }
}

/// R1 dump: one post-step line from WmState fields ONLY (pools/wm_step
/// untouched — MinHeap4/ResPool internals are not read here; lens and
/// peek() are the existing pub(crate) API the walk itself uses).
fn k2dbg_dump(tag: &str, step: usize, st: &WmState) {
    let w0ku = st.results.peek().map(|w| format!("{:08x}", (w >> 32) as u32)).unwrap_or_else(|| "-".into());
    let staged: Vec<u32> = st.edge_buf.iter().copied().collect();
    eprintln!("[k2dbg] {tag} step={step} pop_count={} done={} cand_len={} res_len={} w0ku={w0ku} staged={staged:?}",
        st.pop_count, st.done, st.candidates.len(), st.results.len());
}

pub fn walk_int_pair(e: &Rabitq, qq_a: &RqQuery, qq_b: &RqQuery, k: usize)
    -> Option<(Vec<(usize, f32)>, Vec<(usize, f32)>)>
{
    let (rows, raw_keys) = match mode() {
        4 => (rows_fused(e), false),
        5 => (rows_fused(e), true),
        _ => return None,
    };
    if e.csr.len() != 1 || e.nodes.is_empty() { return None; }
    let ep = e.enter_point?;
    let ef = e.ef_search.max(k);
    let n = e.nodes.len();
    let dbg = k2_debug();
    let zl = zlog_on();
    if zl { zlog_arm(); }
    let r = K2_VISITED.with(|c| {
        let c = &mut *c.borrow_mut();
        if c.0.len() != n { c.0 = vec![0u32; n]; c.1 = vec![0u32; n]; }
        let (vis_a, vis_b) = (c.0.as_mut_slice(), c.1.as_mut_slice());
        let gen_a = K2_GEN.fetch_add(2, Ordering::Relaxed);
        let gen_b = gen_a + 1;
        // R2 one-shot setup assertions (Stage 2' pre-reg): any failure =
        // loud abort BEFORE any walk step.
        assert!(!std::ptr::eq(vis_a.as_ptr(), vis_b.as_ptr()), "K2 R2 FAIL: visited buffers alias");
        assert_ne!(gen_a, gen_b, "K2 R2 FAIL: gens equal");
        if dbg { eprintln!("[k2dbg] entry ep={ep}"); eprintln!("[k2dbg] vis_distinct=1 gens={gen_a},{gen_b} ep={ep}"); }
        let (ctx_a, mut st_a) = wm_setup(e, ep, qq_a, ef, vis_a, gen_a, true, rows, raw_keys);
        let (ctx_b, mut st_b) = wm_setup(e, ep, qq_b, ef, vis_b, gen_b, true, rows, raw_keys);
        let mut dk = 0usize;
        let mut zk = 0usize;
        loop {
            let a_alive = !st_a.done && !st_a.candidates.is_empty();
            let b_alive = !st_b.done && !st_b.candidates.is_empty();
            if !a_alive && !b_alive { break; }
            if a_alive {
                wm_step(&ctx_a, &mut st_a, vis_a, gen_a);
                if dbg && dk < 200 { k2dbg_dump("k2a", dk, &st_a); dk += 1; }
                if zl && zk < 160 { zlog_push(1, &st_a); zk += 1; }
            }
            if b_alive { wm_step(&ctx_b, &mut st_b, vis_b, gen_b); }
        }
        (wm_finish(ctx_a, st_a, 3), wm_finish(ctx_b, st_b, 3))
    });
    Some(r)
}

#[inline(always)]
fn abs_byte_fast(b: usize, lv: &[f32]) -> i32 {
    let l = |c: usize| ((lv[c] as f64 * 256.0).round() as i32).abs();
    (l((b >> 6) & 3) + l((b >> 4) & 3) + l((b >> 2) & 3) + l(b & 3))
}
