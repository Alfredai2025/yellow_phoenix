// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer
//
// gf_a3.rs — TRACK A A3 (2026-10-25): the LANDMARK OVERLAY entry.
//
// DESIGN (Track A council A3, session log agent-4plxutn4; pre-reg locked in
// MEASUREMENT_LEDGER.md ~03:1x BEFORE any gate run, protocol gf-a3-v1):
//   L = ⌈√N⌉ real dataset nodes (SIFT-1M: L=1000), farthest-point seeded
//   offline from the raw payload, snapped to graph-local ids via the gorder
//   map. A tiny navigable coarse graph over the landmarks only (deg 12-16,
//   OWN minimal RobustVamana built by src/bin/gf_a3_build.rs — NOT the
//   pq_vamana machinery; labeled in the ledger). Query path: greedy descent
//   on the coarse graph from a fixed medoid start (int rank keys, the SAME
//   frozen SC2 algebra as the walk — dot_int_row/k_of expressions verbatim),
//   ~2-4 hops × ≤16 counted evals; the landing landmark becomes the SINGLE
//   layer-0 beam seed inside the SC2 int walk (walk_int seeds from it
//   exactly as it seeded from the fixed graph enter point).
//
// ORTHOGONALITY: the overlay only REPLACES the entry node. It rides any
// walk_int arm (YP_CORE=3 sidecar, YP_CORE=4 fused rows — the same carr/
// cstride/rows the walk uses). Env-gated YP_A3=1, DEFAULT OFF. YP_A3_OVERLAY
// names the artifact. A loud tripwire failure falls back to the champion
// entry (the walk is unchanged), never silently.
//
// ACCOUNTING (the council's counted-evals rule): overlay descent evals are
// counted SEPARATELY (A3_EVALS) and NEVER folded into pops/edge_evals (those
// stay the layer-0 walk counters, comparable to the banked anchors). The
// descent nanoseconds ride INSIDE the walk clock (walk_int is inside the
// per-query walk timer), so the walk-p50 delta is an honest NET of the
// descent cost. CROSS-ARCH: no #[cfg(target_arch)] code here (portable scalar
// int dot expression only; the SIMD kernel is untouched).
//
// TRIPWIRES (load-time, once per process; the builder writes the header):
//   T1 geometry/magic/version/size vs the engine (n from the live engine).
//   T2 id-region + edge-region FNV recompute vs the header (full re-read).
//   T3 the payload-row binding: LCG-sampled landmark (graph_local, payload_row)
//      pairs must satisfy engine.nodes_pub_id(graph_local) == payload_row —
//      pins every landmark to the exact dataset row THROUGH THE ENGINE'S OWN
//      external-id table (the wrong-map artifact class, C1-verified real).
//   T4 landmark ids pairwise distinct.
//   .done sidecar: "gf-a3-v1 <len> <edge_fnv hex>" (the sc2rows convention).

#![allow(dead_code)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;

use super::sc_core::{dot_int_row, k_of, Sc2QPrep, Sc2Rows};
use super::Rabitq;

pub const MAGIC: &[u8; 4] = b"YPA3";
pub const VER: u8 = 1;
pub const HDR: usize = 64;

/// YP_A3 env gate (process-static). 1 = landmark-overlay entry. Default OFF.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("YP_A3").map(|v| v == "1").unwrap_or(false))
}

/// The loaded overlay: landmark graph-local ids + the coarse adjacency
/// (landmark-LOCAL indices into `ids`, u32::MAX-padded rows of deg_max).
pub struct A3Overlay {
    pub l: usize,
    pub deg_max: usize,
    pub start: usize,
    ids: Vec<u32>,   // l graph-local node ids (the walk's index space)
    prow: Vec<u32>,  // l payload rows (the T3 binding witness)
    edges: Vec<u32>, // l * deg_max, landmark-local, u32::MAX pad
    pub id_fnv: u64,
    pub edge_fnv: u64,
}

impl A3Overlay {
    #[inline(always)]
    pub fn node(&self, lm: usize) -> u32 { self.ids[lm] }

    /// The coarse-graph neighbor row of landmark `lm` (landmark-local ids).
    #[inline(always)]
    pub fn nbrs(&self, lm: usize) -> &[u32] {
        let r = &self.edges[lm * self.deg_max..(lm + 1) * self.deg_max];
        let d = r.iter().position(|&x| x == u32::MAX).unwrap_or(r.len());
        &r[..d]
    }
}

// Engagement + measurement counters (printed at process exit).
pub static A3_EVALS: AtomicU64 = AtomicU64::new(0);
pub static A3_DESCENTS: AtomicU64 = AtomicU64::new(0);
pub static A3_HOPS: AtomicU64 = AtomicU64::new(0); // descent moves (improvements)
pub static A3_NS: AtomicU64 = AtomicU64::new(0);   // descent ns total (prof runs)
static BANNER: AtomicBool = AtomicBool::new(false);
static ATEXIT_REG: AtomicBool = AtomicBool::new(false);

fn fnv_bytes(v: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in v {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

static OVERLAY: OnceLock<Option<A3Overlay>> = OnceLock::new();

/// Load + tripwire the overlay (once per process). None (with a LOUD note) =
/// champion entry fallback; the walk itself is untouched.
pub fn overlay(e: &Rabitq) -> Option<&'static A3Overlay> {
    OVERLAY.get_or_init(|| match load(e) {
        Ok(ov) => {
            if !ATEXIT_REG.swap(true, Ordering::Relaxed) {
                unsafe { libc::atexit(report); }
            }
            Some(ov)
        }
        Err(why) => {
            eprintln!("[gf_a3] OVERLAY DISARMED: {why} — champion entry fallback (YP_A3 inert)");
            None
        }
    }).as_ref()
}

extern "C" fn report() {
    let q = A3_DESCENTS.load(Ordering::Relaxed);
    if q == 0 { return; }
    let ev = A3_EVALS.load(Ordering::Relaxed);
    let ns = A3_NS.load(Ordering::Relaxed);
    eprintln!("[gf_a3] LANDMARK OVERLAY SUMMARY: descents={q} evals={ev} hops={} \
               mean_evals_per_query={:.1} mean_descent_us={:.2} (M3 SCOUT*, Xeon=M3/2.4; \
               overlay evals counted SEPARATELY from pops/edge_evals)",
        A3_HOPS.load(Ordering::Relaxed),
        ev as f64 / q as f64,
        ns as f64 / q as f64 / 1000.0);
}

fn load(e: &Rabitq) -> Result<A3Overlay, String> {
    let t0 = std::time::Instant::now();
    let path = std::env::var("YP_A3_OVERLAY").map_err(|_| "YP_A3_OVERLAY env unset".to_string())?;
    let done = std::fs::read_to_string(format!("{path}.done"))
        .map_err(|err| format!("{path}.done missing: {err}"))?;
    let tok: Vec<&str> = done.split_whitespace().collect();
    if tok.len() != 3 || tok[0] != "gf-a3-v1" {
        return Err(format!("{path}.done malformed: {done:?}"));
    }
    let done_len: u64 = tok[1].parse().map_err(|_| format!(".done len parse: {done:?}"))?;
    let done_ef: u64 = u64::from_str_radix(tok[2], 16).map_err(|_| format!(".done fnv parse: {done:?}"))?;
    let raw = std::fs::read(&path).map_err(|err| format!("read {path}: {err}"))?;
    if raw.len() as u64 != done_len {
        return Err(format!("size {} != .done {done_len}", raw.len()));
    }
    // T1: magic/version/geometry vs the ENGINE (n from the live engine).
    if raw.len() < HDR || &raw[0..4] != MAGIC || raw[4] != VER {
        return Err("T1 FAIL: magic/version".to_string());
    }
    let l = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    let deg_max = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
    let start = u64::from_le_bytes(raw[16..24].try_into().unwrap()) as usize;
    let hdr_idf = u64::from_le_bytes(raw[24..32].try_into().unwrap());
    let hdr_ef = u64::from_le_bytes(raw[32..40].try_into().unwrap());
    let hdr_n = u64::from_le_bytes(raw[40..48].try_into().unwrap());
    let n = e.nr.len();
    if l == 0 || l > (1 << 20) || deg_max < 4 || deg_max > 64 {
        return Err(format!("T1 FAIL: l={l} deg_max={deg_max} out of range"));
    }
    if hdr_n != n as u64 {
        return Err(format!("T1 FAIL: header n={hdr_n} != engine n={n}"));
    }
    if raw.len() != HDR + l * 8 + l * deg_max * 4 {
        return Err(format!("T1 FAIL: size {} != 64 + {l}*8 + {l}*{deg_max}*4", raw.len()));
    }
    if start >= l {
        return Err(format!("T1 FAIL: start={start} >= l={l}"));
    }
    // T2: id-region + edge-region FNV (full re-read from the file image).
    let id_fnv = fnv_bytes(&raw[HDR..HDR + l * 8]);
    let edge_fnv = fnv_bytes(&raw[HDR + l * 8..]);
    if id_fnv != hdr_idf || edge_fnv != hdr_ef {
        return Err(format!("T2 FAIL: id fnv {id_fnv:016x}!={hdr_idf:016x} or edge fnv {edge_fnv:016x}!={hdr_ef:016x}"));
    }
    if edge_fnv != done_ef {
        return Err(format!("T2 FAIL: edge fnv {edge_fnv:016x} != .done {done_ef:016x}"));
    }
    // Regions.
    let mut ids = Vec::with_capacity(l);
    let mut prow = Vec::with_capacity(l);
    for j in 0..l {
        let o = HDR + j * 8;
        ids.push(u32::from_le_bytes(raw[o..o + 4].try_into().unwrap()));
        prow.push(u32::from_le_bytes(raw[o + 4..o + 8].try_into().unwrap()));
    }
    let mut edges = Vec::with_capacity(l * deg_max);
    for j in 0..l * deg_max {
        let o = HDR + l * 8 + j * 4;
        edges.push(u32::from_le_bytes(raw[o..o + 4].try_into().unwrap()));
    }
    // T1 (range + contiguous pad) + T4 (distinct ids).
    for j in 0..l {
        let g = ids[j] as usize;
        if g >= n || prow[j] as usize >= n {
            return Err(format!("T1 FAIL: landmark {j} id={} prow={} out of range n={n}", ids[j], prow[j]));
        }
        let r = &edges[j * deg_max..(j + 1) * deg_max];
        let d = r.iter().position(|&x| x == u32::MAX).unwrap_or(deg_max);
        if r[d..].iter().any(|&x| x != u32::MAX) {
            return Err(format!("T1 FAIL: landmark {j} non-contiguous pad"));
        }
        if r[..d].iter().any(|&x| x as usize >= l) {
            return Err(format!("T1 FAIL: landmark {j} edge out of range l={l}"));
        }
    }
    {
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        if sorted.windows(2).any(|w| w[0] == w[1]) {
            return Err("T4 FAIL: duplicate landmark ids".to_string());
        }
    }
    // T3: the payload-row binding — LCG 64 samples through the engine's own
    // external-id table (the wrong-map artifact class; C1-verified real).
    struct Lcg(u64);
    impl Lcg {
        fn next_n(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) as usize) % n
        }
    }
    let mut lcg = Lcg(0x9e3779b97f4a7c15);
    let mut bad = 0usize;
    for _ in 0..64 {
        let j = lcg.next_n(l);
        if e.a3_node_pub_id(ids[j] as usize) != prow[j] as u64 {
            bad += 1;
        }
    }
    if bad > 0 {
        return Err(format!("T3 FAIL: {bad}/64 sampled landmarks fail nodes_pub_id == payload_row (wrong map/id space)"));
    }
    eprintln!("[gf_a3] OVERLAY attached: {path} (L={l} deg_max={deg_max} start={start}, \
               T1-T4 PASS, id_fnv={id_fnv:016x} edge_fnv={edge_fnv:016x}, load={:.0}ms)",
        t0.elapsed().as_millis());
    Ok(A3Overlay { l, deg_max, start, ids, prow, edges, id_fnv, edge_fnv })
}

/// Greedy descent on the coarse graph (best-improvement, visited-guarded,
/// strict key improvement — termination guaranteed). Returns the landing
/// landmark's GRAPH-LOCAL node id + the counted overlay evals. Keys are the
/// frozen SC2 int rank keys (identical expressions to the walk's per-lane
/// k_of over the same code bytes — estimator-consistent with the beam).
pub fn descent(ov: &A3Overlay, sp: &Sc2QPrep, carr: &[u8], cstride: usize, gg: usize,
               rows: Option<&Sc2Rows>, nr2v: &[i32], nrv: &[i32]) -> (usize, u64) {
    #[inline(always)]
    fn key_of(t: usize, sp: &Sc2QPrep, carr: &[u8], cstride: usize, gg: usize,
              rows: Option<&Sc2Rows>, nr2v: &[i32], nrv: &[i32]) -> i64 {
        let di = dot_int_row(carr, t * cstride, gg, &sp.t01, &sp.t23);
        k_of(t, di, sp, rows, nr2v, nrv)
    }
    if !BANNER.swap(true, Ordering::Relaxed) {
        eprintln!("[gf_a3] ARMED: landmark-overlay entry (greedy descent on L={} coarse graph, \
                   int rank keys; landing landmark = single layer-0 seed; overlay evals counted \
                   separately, YP_A3=1)", ov.l);
    }
    let mut visited = vec![0u64; ov.l.div_ceil(64)];
    let mut evals = 0u64;
    let mut curr = ov.start;
    let mut kcurr = key_of(ov.ids[curr] as usize, sp, carr, cstride, gg, rows, nr2v, nrv);
    evals += 1;
    visited[curr / 64] |= 1u64 << (curr % 64);
    loop {
        let mut best: Option<(usize, i64)> = None;
        for &nb in ov.nbrs(curr) {
            let j = nb as usize;
            if visited[j / 64] >> (j % 64) & 1 != 0 { continue; }
            let k = key_of(ov.ids[j] as usize, sp, carr, cstride, gg, rows, nr2v, nrv);
            evals += 1;
            if best.map_or(true, |(_, bk)| k < bk) { best = Some((j, k)); }
        }
        match best {
            Some((j, k)) if k < kcurr => {
                curr = j;
                kcurr = k;
                visited[j / 64] |= 1u64 << (j % 64);
                A3_HOPS.fetch_add(1, Ordering::Relaxed);
            }
            _ => break,
        }
    }
    (ov.ids[curr] as usize, evals)
}
