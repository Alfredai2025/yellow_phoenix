// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer

// rabitq_gate.rs — STEP 4 paired recall/QPS gate (council build list v2 §6 Day 3,
// started Day 2 night for the first assembled number).
//
// VERIFY OATH: every reported recall comes from EXACT f32 L2 re-ranking of the
// engine's candidate band against the RAW payload — never from estimator
// scores. gt basis = raw L2 (VERIFIED 2026-10-16: L2 reproduces gt at 0.9996;
// the estimator alone is NOT the reported recall).
//
// Usage: rabitq_gate <codes.u8> <sv.f32> <norm.f32> <P.f32> <graph.ypfl> <payload.f32> <gt100.npy> [nq]
// Env:   YP_EFS (default 128,256,512)  YP_CAND (default 500)  YP_REPS (default 3)
//        YP_COUNT_HOPS=1
// Labels: single-machine runs are SCOUT grade (±30%); banked needs 2 quiet reps.

use std::time::Instant;
// GF_LG L2 (2026-10-26, protocol gf-lg-v2): the syndrome-atlas geometric
// certificate. Self-contained lattice tables (no new deps).
#[path = "../gf_lg.rs"]
mod gf_lg;

/// GLASSFOOT X0 (Cell A/B/C autopsy gate harness, cfg feature "autopsy").
/// Holds the per-query replay state and the output CSVs. The DELIVERY REPLAY
/// RULE (pre-registered, X1 seat design): a miss t (gt10 member not in the
/// verified top-10) would have been DELIVERED by the earliest expanding pop
/// u' such that
///     u' popped BEFORE t's first graph evaluation (visit_seq), AND
///     (results not full at u') OR (rk_t < theta(u'))
/// — the walk's own results-admission predicate (sweep res_ok, recorded
/// verbatim: `cur < ef || rk < theta(u')`, where theta = results.peek() =
/// the BEST key found so far — popdump-verified 2026-10-22, NOT a frontier
/// bound). A graft edge u'→t would have caused t's evaluation at u' with
/// exactly this predicate. The BAND question (would t reach the verified
/// band at all) is answered separately: t reaches the band iff
/// rk_t < band_cut (the 500th-best est key of the results set at
/// termination, recorded per query). APPROXIMATIONS (documented):
/// (i) cur ≈ res_len at pop (ignores same-block admits ranked before the
/// grafted lane — first-order exact when the grafted lane sorts first);
/// (ii) rk_t for never-seen targets is the engine est key (= rank key at
/// lambda=0, the champion config). Static replay — no re-walk; the surgery
/// stage must confirm with a patched graph.
#[cfg(feature = "autopsy")]
struct ApState {
    wq: std::io::BufWriter<std::fs::File>,
    wm: std::io::BufWriter<std::fs::File>,
    idmap: std::collections::HashMap<u64, u32>,
    edges: std::collections::HashMap<(u32, u32), u64>,
    node_attr: std::collections::HashMap<u32, u64>,
    node_elig: std::collections::HashMap<u32, u64>,
    node_attr_full: std::collections::HashMap<u32, u64>,
    total_events: u64,
    total_resflags: u64,
    popdump: Option<std::io::BufWriter<std::fs::File>>,
}

#[cfg(feature = "autopsy")]
impl ApState {
    fn new(dir: &str, engine: &pams::rabitq::Rabitq) -> Self {
        std::fs::create_dir_all(dir).expect("autopsy outdir");
        let mut wq = std::io::BufWriter::new(
            std::fs::File::create(format!("{dir}/queries.csv")).expect("queries.csv"));
        use std::io::Write;
        writeln!(wq, "q,n_pops,n_routing,n_routing_band,theta_term,band_cut,term_res_len,n_miss,c_verifyside,c_admit_evicted,c_seen_rejected,c_never_seen").unwrap();
        let mut wm = std::io::BufWriter::new(
            std::fs::File::create(format!("{dir}/misses.csv")).expect("misses.csv"));
        writeln!(wm, "q,t,class,rk_t,visit_seq,n_elig,best_seq,best_node,best_seen_at_u,n_elig_full,best_full_seq,best_full_node,best_full_seen_at_u").unwrap();
        eprintln!("=== [yp-autopsy] outdir {dir} (queries/misses/edges/nodes/degrees CSV; ids external) ===");
        ApState {
            wq, wm,
            idmap: engine.build_id_map(),
            edges: std::collections::HashMap::new(),
            node_attr: std::collections::HashMap::new(),
            node_elig: std::collections::HashMap::new(),
            node_attr_full: std::collections::HashMap::new(),
            total_events: 0,
            total_resflags: 0,
            popdump: if std::env::var("YP_GF_AUTOPSY_POPDUMP").map(|v| v == "1").unwrap_or(false) {
                let mut wp = std::io::BufWriter::new(
                    std::fs::File::create(format!("{dir}/pops.csv")).expect("pops.csv"));
                use std::io::Write;
                writeln!(wp, "q,seq,node,parent,key,theta,res_len").unwrap();
                Some(wp)
            } else {
                None
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn replay(&mut self, qi: usize, tr: &pams::rabitq::autopsy::Trace,
              gt10: &[i64], verified: &std::collections::HashSet<i64>,
              ef: usize, engine: &pams::rabitq::Rabitq,
              qq: &pams::rabitq::RqQuery) {
        use std::io::Write;
        let n_pops = tr.pops.len();
        let theta_term = tr.theta_term;
        let band_cut = tr.band_cut;
        // routing vs the TRUE band cutoff (500th-best est key of the results
        // set): pops whose key never even enters band contention.
        let n_routing_band = tr.pops.iter().filter(|p| p.3 > band_cut).count();
        if let Some(wp) = self.popdump.as_mut() {
            if qi < 30 {
                use std::io::Write;
                for p in &tr.pops {
                    writeln!(wp, "{},{},{},{},{:.4},{:.4},{}", qi, p.0, p.1, p.2, p.3, p.4, p.5).unwrap();
                }
            }
        }
        self.total_events += tr.events.len() as u64;
        self.total_resflags += tr.events.iter()
            .filter(|e| e.5 & pams::rabitq::autopsy::F_RES != 0).count() as u64;
        let n_routing = tr.pops.iter().filter(|p| p.3 > theta_term).count();
        for p in &tr.pops {
            if p.2 != u32::MAX {
                *self.edges.entry((p.2, p.1)).or_insert(0) += 1;
            }
        }
        let mut cls = [0u32; 4];
        let mut n_miss = 0usize;
        for &g in gt10.iter().take(10) {
            if verified.contains(&g) {
                continue;
            }
            n_miss += 1;
            let t = g as u32;
            let evs: Vec<&pams::rabitq::autopsy::Ev> =
                tr.events.iter().filter(|e| e.0 == t).collect();
            let visit_seq = evs.iter().map(|e| e.2).min().unwrap_or(u32::MAX);
            let rk_t = evs.iter().map(|e| e.3).next()
                .unwrap_or_else(|| {
                    let li = self.idmap[&(g as u64)] as usize;
                    engine.key(li, qq)
                });
            let in_res_end = tr.res_count.get(&t).copied().unwrap_or(0) > 0;
            let any_res_event = evs.iter()
                .any(|e| e.5 & pams::rabitq::autopsy::F_RES != 0);
            let class = if in_res_end { 0 }
                else if any_res_event { 1 }
                else if !evs.is_empty() { 2 } else { 3 };
            cls[class as usize] += 1;
            // delivery replay (see module doc: earliest deliverable pop before visit)
            let mut best: Option<(u32, u32, bool)> = None;
            let mut n_elig = 0u32;
            // GLASSFOOT X1 refinement: the WARM replay — only pops after the
            // results heap filled (res_len == ef), where delivery required
            // rk_t < theta(u') (the honest "walk passed near t with a loose
            // enough bound but no edge connected them"). The not-full
            // disjunct makes best_seq trivially pop#1 — kept for the record,
            // the fork statistics use the full variant.
            let mut best_full: Option<(u32, u32, bool)> = None;
            let mut n_elig_full = 0u32;
            for p in &tr.pops {
                if p.0 >= visit_seq { break; }
                let deliverable = (p.5 as usize) < ef || rk_t < p.4;
                if deliverable {
                    n_elig += 1;
                    *self.node_elig.entry(p.1).or_insert(0) += 1;
                    if best.is_none() {
                        let seen_at_u = evs.iter().any(|e| e.1 == p.1);
                        best = Some((p.0, p.1, seen_at_u));
                    }
                }
                if (p.5 as usize) >= ef && rk_t < p.4 {
                    n_elig_full += 1;
                    if best_full.is_none() {
                        let seen_at_u = evs.iter().any(|e| e.1 == p.1);
                        best_full = Some((p.0, p.1, seen_at_u));
                    }
                }
            }
            if let Some((_s, node, _)) = best {
                *self.node_attr.entry(node).or_insert(0) += 1;
            }
            if let Some((_s, node, _)) = best_full {
                *self.node_attr_full.entry(node).or_insert(0) += 1;
            }
            writeln!(self.wm, "{},{},{},{:.6},{},{},{},{},{},{},{},{},{}",
                qi, t, class, rk_t,
                if visit_seq == u32::MAX { -1 } else { visit_seq as i64 },
                n_elig,
                best.map(|b| b.0 as i64).unwrap_or(-1),
                best.map(|b| b.1).unwrap_or(u32::MAX),
                best.map(|b| b.2 as i32).unwrap_or(-1),
                n_elig_full,
                best_full.map(|b| b.0 as i64).unwrap_or(-1),
                best_full.map(|b| b.1).unwrap_or(u32::MAX),
                best_full.map(|b| b.2 as i32).unwrap_or(-1)).unwrap();
        }
        writeln!(self.wq, "{},{},{},{},{:.6},{:.6},{},{},{},{},{},{}",
            qi, n_pops, n_routing, n_routing_band, theta_term, band_cut, tr.res_len_term, n_miss,
            cls[0], cls[1], cls[2], cls[3]).unwrap();
    }

    fn finish(self, dir: &str, engine: &pams::rabitq::Rabitq, n: usize) {
        use std::io::Write;
        let _ = n;
        let mut we = std::io::BufWriter::new(
            std::fs::File::create(format!("{dir}/edges.csv")).expect("edges.csv"));
        writeln!(we, "parent,node,count").unwrap();
        let mut evec: Vec<((u32, u32), u64)> = self.edges.into_iter().collect();
        evec.sort_by(|a, b| b.1.cmp(&a.1));
        let total: u64 = evec.iter().map(|e| e.1).sum();
        let distinct = evec.len();
        for ((p, c), k) in &evec {
            writeln!(we, "{},{},{}", p, c, k).unwrap();
        }
        let mut wn = std::io::BufWriter::new(
            std::fs::File::create(format!("{dir}/nodes.csv")).expect("nodes.csv"));
        writeln!(wn, "node,attributed,attributed_full,eligible,degree").unwrap();
        let mut keys: std::collections::HashSet<u32> = self.node_attr.keys().copied().collect();
        keys.extend(self.node_attr_full.keys().copied());
        let mut nvec: Vec<(u32, u64, u64, u64)> = keys.iter()
            .map(|&node| (node, *self.node_attr.get(&node).unwrap_or(&0),
                *self.node_attr_full.get(&node).unwrap_or(&0),
                *self.node_elig.get(&node).unwrap_or(&0))).collect();
        nvec.sort_by(|a, b| b.2.cmp(&a.2));
        for (node, a, af, e) in &nvec {
            let li = self.idmap[&(*node as u64)] as usize;
            writeln!(wn, "{},{},{},{},{}", node, a, af, e, engine.debug_degree(li)).unwrap();
        }
        let mut wd = std::io::BufWriter::new(
            std::fs::File::create(format!("{dir}/degrees.csv")).expect("degrees.csv"));
        writeln!(wd, "node,deg").unwrap();
        for i in 0..n {
            writeln!(wd, "{},{}" , engine.nodes_pub_id(i), engine.debug_degree(i)).unwrap();
        }
        eprintln!("=== [yp-autopsy] edges: total_hits={} distinct={} (top-0.1% share computed offline) | attributed_nodes={} | events={} res_events={} ===",
            total, distinct, nvec.len(), self.total_events, self.total_resflags);
    }
}

fn read_f32(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).expect(path);
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// BUILDER BLOCK 26 (CLASS-1, cfg yp_burn): arm the burners. Banner-verified
/// (B14 lesson): the log must say ARMED or OFF — never assumed.
#[cfg(feature = "yp_burn")]
fn arm_burners(engine: &pams::rabitq::Rabitq) -> Vec<std::thread::JoinHandle<()>> {
    if !std::env::var("YP_BURN").map(|v| v == "1").unwrap_or(false) {
        eprintln!("[class] BURN OFF (feature compiled, YP_BURN!=1)");
        return Vec::new();
    }
    let threads: usize = std::env::var("YP_BURN_THREADS").ok()
        .and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
    let csv_base = std::env::var("YP_BURN_CSV").unwrap_or_else(|_| "/tmp/yp_burn".into());
    let kill = std::env::var("YP_BURN_KILL").unwrap_or_else(|_| "/tmp/yp_burn_kill".into());
    match engine.burn_map() {
        Some(m) => {
            eprintln!("[class] BURN target map acquired (n={})", m.n);
            pams::burn::spawn_burners(m, threads, &csv_base, &kill)
        }
        None => {
            eprintln!("[class] BURN REQUESTED but no tcoloc/ypt3 attached — REFUSING TO ARM (walker would have nothing to warm)");
            Vec::new()
        }
    }
}

/// Minimal .npy parser for a 2-D little-endian i64 array (gt100 files).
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

/// BUILDER BLOCK 11 (governor v1, 2026-10-15 build block): gate-level control
/// wrapper. Scope-guarded per block brief (the full design spec's in-process
/// engine module + offline proxy calibration are NOT this block):
///   (a) per-query proxy signals ALREADY AVAILABLE in the gate are collected
///       and logged: band violation rate (exact key outside [est-eps, est+eps]
///       — band members free every query, full pool on 1/YP_GOV_SHADOW queries),
///       band_size, walk eval count (HOPS/EDGE_HOPS deltas).
///   (b) control law runs HERE in the gate: after each query the running proxy
///       estimate updates; every YP_GOV_WINDOW queries (default 100) at most ONE
///       knob moves, within hard bounds: ef on ladder 512..=4096, band_m in
///       0.15..=1.0. Hysteresis: 2 consecutive windows outside the band before
///       acting (both directions).
///   (c) safety: ANY proxy uncertainty (window with <1 shadow sample) ->
///       widen-only; never two narrowing windows in a row; panic (vr >
///       YP_GOV_PANIC_VR) -> jump ef=4096 + band_m=1.0, hold YP_GOV_HOLD
///       windows; ef >= 512 is a hard floor for every action.
/// Env YP_GOVERNOR=1 enables; unset => Gov::disabled() => ZERO new code paths
/// execute (bit-identical guard class of YP_PRUNE/YP_YPT3). Deterministic: no
/// RNG; same query stream -> same knob trajectory (spec §5 rerun note).
struct Gov {
    on: bool,
    window: usize,      // queries per control window
    shadow_every: usize, // full-pool violation count every Nth query
    vr_high: f32,       // violation-rate band edges
    vr_low: f32,
    br_high: f32,       // band-ratio cost threshold
    panic_vr: f32,
    hold_windows: u32,
    ef_ladder: Vec<usize>, // [512, 1024, 2048, 4096] (hard bounds)
    ef_idx: usize,
    bm_min: f32,
    bm_max: f32,
    // per-window accumulators (O(1), reset at each window close)
    q: usize,           // queries in current window
    band_sum: u64,
    cand_sum: u64,
    viol_band_sum: u64,
    viol_full_sum: u64,
    shadow_n: usize,
    shadow_cand: u64,
    shadow_ns_sum: u64, // instrumentation cost accounting (SCOUT-logged)
    evals_sum: u64,
    pops_sum: u64,
    // hysteresis + safety state
    dir: i8,            // current window direction: -1 narrow, +1 widen, 0 hold
    streak: u32,        // consecutive windows with same out-of-band dir
    last_act: i8,       // direction of the last ACTED window (never 2 narrows)
    hold: u32,          // panic hold windows remaining
    window_idx: u64,
    health: Option<std::io::BufWriter<std::fs::File>>,
}

impl Gov {
    fn disabled() -> Self {
        Gov { on: false, window: 100, shadow_every: 5, vr_high: 0.01, vr_low: 0.002,
            br_high: 0.60, panic_vr: 0.05, hold_windows: 3,
            ef_ladder: vec![512, 1024, 2048, 4096], ef_idx: 2, bm_min: 0.15, bm_max: 1.0,
            q: 0, band_sum: 0, cand_sum: 0, viol_band_sum: 0, viol_full_sum: 0,
            shadow_n: 0, shadow_cand: 0, shadow_ns_sum: 0, evals_sum: 0, pops_sum: 0,
            dir: 0, streak: 0, last_act: 0, hold: 0, window_idx: 0, health: None }
    }

    fn from_env(default_ef0: usize) -> Self {
        let env = |k: &str| std::env::var(k).ok();
        let parse = |k: &str, d: f32| env(k).and_then(|v| v.parse().ok()).unwrap_or(d);
        let parse_us = |k: &str, d: usize| env(k).and_then(|v| v.parse().ok()).unwrap_or(d);
        let mut g = Gov::disabled();
        g.on = env("YP_GOVERNOR").map(|v| v == "1").unwrap_or(false);
        if !g.on { return g; }
        g.window = parse_us("YP_GOV_WINDOW", 100).max(10);
        g.shadow_every = parse_us("YP_GOV_SHADOW", 5).max(1);
        g.vr_high = parse("YP_GOV_VR_HIGH", 0.01);
        g.vr_low = parse("YP_GOV_VR_LOW", 0.002);
        g.br_high = parse("YP_GOV_BR_HIGH", 0.60);
        g.panic_vr = parse("YP_GOV_PANIC_VR", 0.05);
        g.hold_windows = parse_us("YP_GOV_HOLD", 3) as u32;
        let ef0 = parse_us("YP_GOV_EF0", default_ef0).clamp(512, 4096);
        g.ef_idx = g.ef_ladder.iter().position(|&e| e >= ef0).unwrap_or(g.ef_ladder.len() - 1);
        g.health = env("YP_GOV_HEALTH").map(|p| {
            use std::io::Write;
            let f = std::fs::File::create(&p).expect("YP_GOV_HEALTH create");
            let mut b = std::io::BufWriter::new(f);
            writeln!(b, "{{\"event\":\"start\",\"window\":{},\"shadow_every\":{},\"ef0\":{},\"vr_high\":{},\"vr_low\":{},\"br_high\":{},\"panic_vr\":{}}}",
                g.window, g.shadow_every, g.ef(), g.vr_high, g.vr_low, g.br_high, g.panic_vr).unwrap();
            b
        });
        eprintln!("[governor] ON (block 11 v1, GATE-LEVEL): window={}q shadow=1/{} ef_ladder={:?} (start ef={}) band_m=[{:.2}..={:.2}] vr_band=[{:.4}..{:.4}] br_high={:.2} panic_vr={:.3} hold={}w",
            g.window, g.shadow_every, g.ef_ladder, g.ef(), g.bm_min, g.bm_max,
            g.vr_low, g.vr_high, g.br_high, g.panic_vr, g.hold_windows);
        g
    }

    #[inline] fn ef(&self) -> usize { self.ef_ladder[self.ef_idx] }

    #[inline]
    fn begin_query(&mut self) {
        self.q += 1;
    }

    #[inline]
    fn end_query(&mut self, pops: u64, evals: u64) {
        self.pops_sum += pops;
        self.evals_sum += evals;
    }

    #[inline]
    fn do_shadow(&self) -> bool { self.q % self.shadow_every == 1 } // 1st, (N+1)th, ...

    /// Control law at window close. Returns the new band_m (ef is applied to
    /// the engine inside). ONE knob per window; safety clamps first.
    fn close_window(&mut self, band_m: f32, engine: &mut pams::rabitq::Rabitq) -> f32 {
        self.window_idx += 1;
        let n = self.q as f64;
        let vr_band = if self.band_sum > 0 {
            self.viol_band_sum as f64 / self.band_sum as f64 } else { f64::NAN };
        let vr_full = if self.shadow_cand > 0 {
            self.viol_full_sum as f64 / self.shadow_cand as f64 } else { f64::NAN };
        let br = if self.cand_sum > 0 { self.band_sum as f64 / self.cand_sum as f64 } else { f64::NAN };
        let vr = if self.shadow_n > 0 { vr_full } else { vr_band };
        // direction of THIS window
        let uncertain = self.shadow_n == 0;
        let mut dir: i8 = 0;
        if !vr.is_nan() && vr > self.panic_vr as f64 { dir = 2; }        // panic
        else if !vr.is_nan() && vr > self.vr_high as f64 { dir = 1; }   // widen
        else if !vr.is_nan() && br > self.br_high as f64 && vr < self.vr_low as f64 { dir = -1; } // narrow
        else if uncertain { dir = 1; } // uncertainty -> widen-only (never hold)
        // hysteresis: 2 consecutive windows in the same out-of-band direction
        self.streak = if dir != 0 && dir == self.dir { self.streak + 1 }
            else if dir != 0 { 1 } else { 0 };
        self.dir = dir;
        let mut action = "HOLD";
        let mut bm = band_m;
        if self.hold > 0 {
            action = "HOLD-PANIC";
            self.hold -= 1;
            self.streak = 0;
        } else if dir == 2 {
            // panic floor: jump to max ef + full band, hold. ef >= 512 by ladder.
            self.ef_idx = self.ef_ladder.len() - 1;
            engine.set_ef_search(self.ef());
            bm = self.bm_max;
            self.hold = self.hold_windows;
            self.last_act = 1;
            action = "PANIC";
            eprintln!("=== GOVERNOR PANIC === window={} vr={:.4} -> ef={} band_m={:.2} hold={}w",
                self.window_idx, vr, self.ef(), bm, self.hold);
        } else if dir != 0 && self.streak >= 2 {
            // safety: never two narrowing windows in a row
            if dir < 0 && self.last_act < 0 {
                action = "HOLD-NARROW-SUPPRESSED";
            } else if dir > 0 {
                // widen: band_m first, ef when band already full (one knob)
                if bm < self.bm_max {
                    bm = (bm * 1.5).min(self.bm_max);
                    action = "WIDEN-BAND_M";
                } else if self.ef_idx < self.ef_ladder.len() - 1 {
                    self.ef_idx += 1;
                    engine.set_ef_search(self.ef());
                    action = "WIDEN-EF";
                } // both at max: nothing left, hold
                self.last_act = 1;
            } else {
                // narrow: band_m first, ef when band already at floor
                if bm > self.bm_min {
                    bm = (bm / 1.5).max(self.bm_min);
                    action = "NARROW-BAND_M";
                } else if self.ef_idx > 0 {
                    self.ef_idx -= 1; // ladder min is 512: ef >= 512 hard floor
                    engine.set_ef_search(self.ef());
                    action = "NARROW-EF";
                }
                self.last_act = -1;
            }
            self.streak = 0;
        }
        if action != "HOLD" {
            eprintln!("=== GOVERNOR DECISION === window={} action={} vr={:.4} vr_band={:.4} vr_full={:.4} br={:.3} -> ef={} band_m={:.2}",
                self.window_idx, action, vr, vr_band, vr_full, br, self.ef(), bm);
        }
        // drain to locals FIRST: writeln! borrows self.health mutably, so no
        // other self field may be read inside the macro call (E0502 class).
        let (w, q, sb, vf, brl, sn, eq, pq, hold, efn) = (
            self.window_idx, self.q,
            if vr_band.is_nan() { -1.0 } else { vr_band },
            if vr_full.is_nan() { "null".to_string() } else { format!("{vr_full:.6}") },
            if br.is_nan() { -1.0 } else { br },
            self.shadow_n,
            self.evals_sum as f64 / n, self.pops_sum as f64 / n,
            self.hold, self.ef());
        let sh_us = self.shadow_ns_sum as f64 / 1000.0;
        if let Some(h) = self.health.as_mut() {
            use std::io::Write;
            writeln!(h, "{{\"event\":\"window\",\"w\":{},\"n\":{},\"vr\":{:.6},\"vr_band\":{:.6},\"vr_full\":{},\"br\":{:.4},\"shadow_n\":{},\"shadow_us_total\":{:.0},\"evals_q\":{:.0},\"pops_q\":{:.0},\"action\":\"{}\",\"ef\":{},\"band_m\":{:.4},\"hold\":{}}}",
                w, q, vr, sb, vf, brl, sn, sh_us, eq, pq, action, efn, bm, hold).unwrap();
        }
        // reset window accumulators
        self.q = 0;
        self.band_sum = 0; self.cand_sum = 0;
        self.viol_band_sum = 0; self.viol_full_sum = 0;
        self.shadow_n = 0; self.shadow_cand = 0; self.shadow_ns_sum = 0;
        self.evals_sum = 0; self.pops_sum = 0;
        bm
    }
}

fn main() {
    // P27 GAP FIX (2026-10-19, the B25 lesson): argv + protocol version +
    // relevant env logged LOUD at the top of every gate run. No more
    // reconstructing manifests from memory.
    const GATE_PROTOCOL: &str = "b26-class1-gate-v1";
    eprintln!("[gate] PROTOCOL={GATE_PROTOCOL} argv={:?}", std::env::args().collect::<Vec<_>>());
    // FIXED-OVERHEAD AUDIT (2026-11-07, program item #3 of
    // ~/yp_ann/DECISION_GAP_PROGRAM_20261107.md): YP_AUDIT=1 wraps the
    // champion per-query path in coarse phase timers (prep / search /
    // keyed / cert / pf / score / topk / recall / wall). Default OFF = the
    // timer sites are a single bool branch; the timed code is the verbatim
    // production path. Run together with YP_SC2_PROF=1 to also get the
    // walk-internal section split (skel/stage/blocks) — the same condition
    // the banked champion 6184-QPS BASE pair was measured under.
    let audit = std::env::var("YP_AUDIT").map(|v| v == "1").unwrap_or(false);
    let ilv = std::env::var("YP_INTERLEAVE").map(|v| v == "1").unwrap_or(false);
    let t_setup0 = Instant::now();
    eprintln!("[gate] env: YP_EFS={:?} YP_CAND={:?} YP_REPS={:?} YP_BAND={:?} YP_TCOLOC={:?} YP_YPT3={:?} YP_LIGHTFOOT={:?} YP_BURN={:?} YP_BURN_THREADS={:?} YP_BURN_MODE={:?} YP_SWEEP_LOG={:?} YP_COUNT_HOPS={:?} YP_VSKIP={:?} YP_EARLY_STOP={:?} YP_DUMP_RES={:?} YP_RQ1_SUBRANK={:?}",
        std::env::var("YP_EFS").unwrap_or_default(), std::env::var("YP_CAND").unwrap_or_default(),
        std::env::var("YP_REPS").unwrap_or_default(), std::env::var("YP_BAND").unwrap_or_default(),
        std::env::var("YP_TCOLOC").unwrap_or_default(), std::env::var("YP_YPT3").unwrap_or_default(),
        std::env::var("YP_LIGHTFOOT").unwrap_or_default(),
        std::env::var("YP_BURN").unwrap_or_default(), std::env::var("YP_BURN_THREADS").unwrap_or_default(),
        std::env::var("YP_BURN_MODE").unwrap_or_default(), std::env::var("YP_SWEEP_LOG").unwrap_or_default(),
        std::env::var("YP_COUNT_HOPS").unwrap_or_default(), std::env::var("YP_VSKIP").unwrap_or_default(),
        std::env::var("YP_EARLY_STOP").unwrap_or_default(), std::env::var("YP_DUMP_RES").unwrap_or_default(),
        std::env::var("YP_RQ1_SUBRANK").unwrap_or_default());
    eprintln!("[gate] env: YP_REPLICA={:?} YP_PF_PO={:?} YP_PF_PL={:?}",
        std::env::var("YP_REPLICA").unwrap_or_default(),
        std::env::var("YP_PF_PO").unwrap_or_default(),
        std::env::var("YP_PF_PL").unwrap_or_default());
    // MOAT MX3 (block 28, prof-only): mid-walk trace / live rule validation.
    eprintln!("[gate] env: YP_MX3_LOG={:?} YP_MX3_VTOP={:?} YP_MX3_STOP={:?} YP_MX3_MINPOPS={:?} YP_DUMP_VTOP={:?}",
        std::env::var("YP_MX3_LOG").unwrap_or_default(),
        std::env::var("YP_MX3_VTOP").unwrap_or_default(),
        std::env::var("YP_MX3_STOP").unwrap_or_default(),
        std::env::var("YP_MX3_MINPOPS").unwrap_or_default(),
        std::env::var("YP_DUMP_VTOP").unwrap_or_default());
    // CODEC DUEL 1.5b (b27): the LIGHTFOOT 48B codec selector
    // (REGISTRY_CODEC_20261020). rabitq48 = 1-bit sign-bit codes (argv as
    // loaded, the SIZE-DIAL 48B pack). pq48 = PQ nibble codes + codebook at
    // YP_PQ_CB; the engine is re-based: sv := 1 (argv sv IGNORED — PQ has no
    // per-vector scale), codebook attached via set_pq.
    let lf_codec = std::env::var("YP_LF_CODEC").unwrap_or_default();
    eprintln!("[gate] env: YP_LF_CODEC={:?} YP_PQ_CB={:?} YP_GF_FLAT={:?} YP_RECALL_K={:?} YP_GF_PFPO={:?} YP_GF_PFGRAPH={:?} YP_GF_PFLOG={:?} YP_GF_TUNE_N={:?} YP_GF_AUTOPSY={:?} YP_GF_AUTOPSY_OUT={:?} YP_GF_ENTRIES={:?} YP_GF_ENTRIES_FILE={:?}",
        lf_codec, std::env::var("YP_PQ_CB").unwrap_or_default(),
        std::env::var("YP_GF_FLAT").unwrap_or_default(),
        std::env::var("YP_RECALL_K").unwrap_or_default(),
        std::env::var("YP_GF_PFPO").unwrap_or_default(),
        std::env::var("YP_GF_PFGRAPH").unwrap_or_default(),
        std::env::var("YP_GF_PFLOG").unwrap_or_default(),
        std::env::var("YP_GF_TUNE_N").unwrap_or_default(),
        std::env::var("YP_GF_AUTOPSY").unwrap_or_default(),
        std::env::var("YP_GF_AUTOPSY_OUT").unwrap_or_default(),
        std::env::var("YP_GF_ENTRIES").unwrap_or_default(),
        std::env::var("YP_GF_ENTRIES_FILE").unwrap_or_default());
    eprintln!("[gate] env: YP_MR_TOPK={:?} YP_MR_POOL={:?} YP_POPLOG={:?} YP_POPLOG_SAMPLE={:?} YP_GF_SCREEN={:?} YP_GFP1_PROBE={:?} YP_THP={:?} YP_P2_COLOC={:?} YP_P2_1BIT={:?}",
        std::env::var("YP_MR_TOPK").unwrap_or_default(),
        std::env::var("YP_MR_POOL").unwrap_or_default(),
        std::env::var("YP_POPLOG").unwrap_or_default(),
        std::env::var("YP_POPLOG_SAMPLE").unwrap_or_default(),
        std::env::var("YP_GF_SCREEN").unwrap_or_default(),
        std::env::var("YP_GFP1_PROBE").unwrap_or_default(),
        std::env::var("YP_THP").unwrap_or_default(),
        std::env::var("YP_P2_COLOC").unwrap_or_default(),
        std::env::var("YP_P2_1BIT").unwrap_or_default());
    // SUNBIRD-CORE (Track A SC0): the staged walk gate — logged per the P27
    // argv+env rule (no more reconstructing manifests from memory).
    eprintln!("[gate] env: YP_CORE={:?}", std::env::var("YP_CORE").unwrap_or_default());
    // GF_V VERIFY CELLS (2026-10-25, protocol gf-v1; pre-reg ledger ~09:3x):
    // V1 f16 verify payload + V2 empirical cert refinement. BOTH default OFF
    // = bit-identical. The certified band LOGIC (anchor-margin membership)
    // is untouched: V1 swaps the EXACT stage's payload bytes (f16->f32
    // widen dot), V2 only TIGHTENS eps_i via min(theory, empirical) —
    // never looser, sound by construction.
    eprintln!("[gate] env: YP_F16_VERIFY={:?} YP_F16_PATH={:?} YP_EPS_EMP={:?} YP_EPS_REG={:?}",
        std::env::var("YP_F16_VERIFY").unwrap_or_default(),
        std::env::var("YP_F16_PATH").unwrap_or_default(),
        std::env::var("YP_EPS_EMP").unwrap_or_default(),
        std::env::var("YP_EPS_REG").unwrap_or_default());
    // GF_LG L2 (protocol gf-lg-v2; pre-reg ledger ~14:5x): SYNDROME-ATLAS
    // geometric certificate. YP_L2_CERT=1 RE-KEYS the band with the lattice
    // estimator keys and certifies with the EXACT per-vector geometric eps
    // (sound by construction: eps = 2*nr_i*nr_q*|res_i|*|q''| bounds
    // |exact_key - lat_key| by Cauchy-Schwarz on the exact residual; no
    // sampling). Default OFF = bit-identical. DISCLOSED deviation from the
    // register's literal "min(theory_rv, lattice_exact) on champion keys":
    // the lattice residual does NOT bound the bq8 estimator error, so the
    // sound arm re-keys (walk/routing untouched, graph-consistent). When
    // armed, YP_EPS_EMP/YP_EPS_REG are IGNORED (they certify bq8 keys).
    eprintln!("[gate] env: YP_L2_CERT={:?} YP_L2_C={:?} YP_L2_Z={:?} YP_L2_SIGMA={:?} YP_L2_RES={:?} YP_L2_SCALE={:?} YP_L2_W={:?}",
        std::env::var("YP_L2_CERT").unwrap_or_default(),
        std::env::var("YP_L2_C").unwrap_or_default(),
        std::env::var("YP_L2_Z").unwrap_or_default(),
        std::env::var("YP_L2_SIGMA").unwrap_or_default(),
        std::env::var("YP_L2_RES").unwrap_or_default(),
        std::env::var("YP_L2_SCALE").unwrap_or_default(),
        std::env::var("YP_L2_W").unwrap_or_default());
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 8 {
        eprintln!("usage: {} <codes.u8> <sv.f32> <norm.f32> <P.f32> <graph.ypfl> <payload.f32> <gt100.npy> [nq]", a[0]);
        std::process::exit(2);
    }
    let codes = std::fs::read(&a[1]).expect("codes");
    let mut sv = read_f32(&a[2]);
    let nr = read_f32(&a[3]);
    let p = read_f32(&a[4]);
    let payload = read_f32(&a[6]);
    // NATIVEd (b27, 2026-10-21): d resolved from P.f32 (m x d x d) — one
    // binary, any d (384 champion bit-identical, 128 SIFT native). Was `d = 384`.
    let (m, d) = pams::rabitq::infer_m_d(p.len());
    assert!(m >= 1 && m * d * d == p.len(),
        "P.f32 must be m x d x d, got {} f32", p.len());
    eprintln!("[gate] NATIVEd: d={d} m={m} resolved from P.f32 ({} f32)", p.len());
    let n = nr.len(); // N from raw norms; sv is [N,m]
    if lf_codec == "pq48" {
        assert_eq!(m, 1, "YP_LF_CODEC=pq48: single rotation (m==1)");
        assert_eq!(codes.len(), n * 48, "YP_LF_CODEC=pq48: codes must be [N,48]");
        sv = vec![1.0f32; n]; // PQ: no per-vector scale (see set_pq)
        eprintln!("[gate] YP_LF_CODEC=pq48: sv overridden to ONES (argv sv ignored — PQ band runs the registry's fixed uncertified margin)");
    }
    assert_eq!(sv.len(), n * m, "sv must be [N,m]: n={n} m={m}");
    assert!(codes.len() == n * m * 48 || codes.len() == n * 96 || codes.len() == n * 192
        || codes.len() == n * 64 || codes.len() == n * 40
        || codes.len() == n * 32 || codes.len() == n * 24,
        "codes: expect [m,N,48], 2-bit [N,96]/[N,64], 4-bit [N,192], \
         1-bit sub-48B [N,24]/[N,32]/[N,40]");
    assert_eq!(payload.len(), n * d, "payload n mismatch");
    // GF_V V1: f16 verify payload (default OFF = the f32 path below verbatim).
    // The f16 file is raw little-endian IEEE half, n*d*2 bytes, the crown
    // work's store (yp_ann/data/payload_sift.f16). Only the EXACT stage
    // (exact_key + the band prefetch loop) reads it; the walk is untouched.
    let f16_verify = std::env::var("YP_F16_VERIFY").map(|v| v == "1").unwrap_or(false);
    let payload_f16: Option<Vec<u16>> = if f16_verify {
        let fp = std::env::var("YP_F16_PATH")
            .expect("YP_F16_VERIFY=1 requires YP_F16_PATH=<raw f16 n*d*2 bytes>");
        let b = std::fs::read(&fp).expect("YP_F16_PATH read");
        assert_eq!(b.len(), n * d * 2,
            "f16 payload: got {} bytes, want n*d*2={}", b.len(), n * d * 2);
        let v: Vec<u16> = b.chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect();
        eprintln!("[gate] GF_V V1: f16 verify payload armed ({} bytes = f32/2)", b.len());
        Some(v)
    } else { None };

    let mut is_2bit = false;
    let mut engine = if let Some(lvl_path) = a.get(9) {
        let lv_b = std::fs::read(lvl_path).expect("levels/rv");
        if lv_b.len() == 16 || lv_b.len() == 64 {
            // levels file (4 or 16 f32) -> multi-bit mode, rv at argv[10]
            let levels: Vec<f32> = lv_b.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            assert!(levels.len() == 4 || levels.len() == 16, "levels: 4 (2-bit) or 16 (4-bit)");
            let rv = read_f32(a.get(10).expect("rv path (arg 10) in multi-bit mode"));
            eprintln!("[gate] multi-bit mode: {} levels (row {}B)",
                levels.len(), codes.len() / n);
            is_2bit = levels.len() == 4;
            pams::rabitq::Rabitq::from_files_2bit(&codes, &sv, &nr, &p, levels, &rv)
        } else {
            // SIZE-DIAL (b27): argv[9] is NOT a levels file — it is a PACKED
            // per-vector r_v file (n*4 bytes) for the 1-bit engine. The D2
            // theory-rv fix (REGISTRY_SIZEDIAL fix c): the dial gates pass
            // the champion's real packed rv at every width. Size-keyed
            // disambiguation: levels files are exactly 16B or 64B.
            assert_eq!(lv_b.len(), n * 4,
                "arg 9: levels file must be 16/64 bytes, rv file n*4={}; got {}",
                n * 4, lv_b.len());
            let rv: Vec<f32> = lv_b.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            eprintln!("[gate] 1-bit mode with PACKED rv (size-dial): {lvl_path} (n={n})");
            let mut e = pams::rabitq::Rabitq::from_files(&codes, &sv, &nr, &p);
            e.set_rv_packed(rv);
            e
        }
    } else {
        let mut e = pams::rabitq::Rabitq::from_files(&codes, &sv, &nr, &p);
        // BUILDER BLOCK 23 (D2): the 1-bit pack has no per-vector r_v file;
        // synthesize the THEORY bound r_v = sqrt(1-s_v^2) (rabitq_recipe.json,
        // eps_cos = sqrt(1-s_v^2)/s_v * eps0/sqrt(D-1), THEORY eps0=1.9 —
        // never empirically calibrated at 1 bit; band widths will be wider
        // than the 2-bit certified band). Without this the YP_BAND certifier
        // would run at eps=0 (strict-est band — louder recall risk).
        e.set_rv_theory();
        e
    };
    if std::env::var("YP_F32_WALK").map(|v| v == "1").unwrap_or(false) {
        engine.set_exact_payload(payload.clone()); // scout-debug control only
        eprintln!("[gate] YP_F32_WALK=1 — walk scored by EXACT f32 L2 (graph-delivery control)");
    }
    engine.load_ypfl(&a[5]).expect("load ypfl");
    assert_eq!(engine.len(), n, "graph n != codes n");
    eprintln!("[gate] loaded n={} graph={} ep={:?}", n, a[5], engine.debug_ep());
    // Layer-1 YPT2 wiring (spec §5.2): attach transposed coloc + NEON kernel.
    if let Ok(p) = std::env::var("YP_TCOLOC") {
        let tc = pams::rabitq::RqTcoloc::load(&p).expect("tcoloc load");
        engine.set_tcoloc(tc);
        eprintln!("[gate] YPT2 transposed coloc + batch kernel attached ({}) (tripwire PASSED)",
            pams::rabitq::rq2_batch32_supported());
    }
    // BUILDER BLOCK 9: YPT3 fused per-node records (env YP_YPT3). Takes the
    // layer-0 edge+block reads in the walk (mmap, file-backed — ~7GB never
    // enters RAM). Default unset = the YPT2/two-file path, bit-identical.
    // LIGHTFOOT (b27): the flat ~500MB index (env YP_LIGHTFOOT) is the
    // ALTERNATIVE layer-0 layout — when set it takes precedence and
    // YP_YPT3 is IGNORED (registry: one binary, both arms env-switchable,
    // never both attached).
    if let Ok(p) = std::env::var("YP_LIGHTFOOT") {
        let lf = pams::rabitq::LfEdges::load(&p).expect("lightfoot load");
        engine.set_lightfoot(lf);
        if std::env::var("YP_YPT3").is_ok() {
            eprintln!("[gate] LIGHTFOOT flat edge array attached ({}) — YP_YPT3 set but IGNORED (registry precedence)", p);
        } else {
            eprintln!("[gate] LIGHTFOOT flat edge array attached ({}) (tripwire PASSED)", p);
        }
    } else if let Ok(p) = std::env::var("YP_YPT3") {
        let y3 = pams::rabitq::RqYpt3::load(&p).expect("ypt3 load");
        engine.set_ypt3(y3);
        eprintln!("[gate] YPT3 fused per-node records attached (mmap file-backed) (tripwire PASSED)");
    }
    // GLASSFOOT G1 (gf_a, Stage A): the flat 64B-stride walk-code array
    // (REGISTRY_GLASSFOOT_20261021 L1/M4). YP_GF_FLAT=1 expands the argv
    // codes in memory to one-whole-cache-line stride (payload + zero pad);
    // YP_GF_FLAT=<path> loads a prebuilt artifact instead (same layout, same
    // tripwire). Default unset = packed layout, bit-identical off. Requires
    // YP_LIGHTFOOT (the gf arm is the lf2b gather path) and 2-bit mode.
    let gf_env = std::env::var("YP_GF_FLAT").unwrap_or_default();
    if !gf_env.is_empty() {
        if std::env::var("YP_LIGHTFOOT").is_err() {
            eprintln!("=== GATE HARD FAIL: YP_GF_FLAT requires YP_LIGHTFOOT attached ===");
            std::process::exit(2);
        }
        if !is_2bit {
            eprintln!("=== GATE HARD FAIL: YP_GF_FLAT requires 2-bit mode (4-level file at argv[9]) ===");
            std::process::exit(2);
        }
        let rb = codes.len() / n;
        let stride = rb.div_ceil(64) * 64;
        let (flat, src) = if gf_env == "1" {
            let mut flat = vec![0u8; n * stride];
            for i in 0..n {
                flat[i * stride..i * stride + rb].copy_from_slice(&codes[i * rb..(i + 1) * rb]);
            }
            (flat, "in-memory expansion of argv codes".to_string())
        } else {
            let b = std::fs::read(&gf_env).unwrap_or_else(|e| {
                eprintln!("=== GATE HARD FAIL: YP_GF_FLAT path {gf_env} unreadable: {e} ===");
                std::process::exit(2);
            });
            (b, gf_env.clone())
        };
        eprintln!("[gate] YP_GF_FLAT armed ({src}): n={n} payload={rb}B stride={stride}B");
        engine.set_gf_flat(flat, stride);
    }
    // GF_P2 (packed-code program 2026-10-24, phase 1): per-vertex code
    // COLOCATION (env YP_P2_COLOC=<path>, default OFF = bit-identical). The
    // colocated GF2C array is the SOLE layer-0 edge+code source — do NOT set
    // YP_LIGHTFOOT / YP_GF_FLAT with it (set_gf_p2_coloc asserts they are
    // absent). Same 2-bit mode + tripwire class as YP_GF_FLAT.
    if let Ok(p) = std::env::var("YP_P2_COLOC") {
        if !is_2bit {
            eprintln!("=== GATE HARD FAIL: YP_P2_COLOC requires 2-bit mode (4-level file at argv[9]) ===");
            std::process::exit(2);
        }
        let coloc = pams::gf_p2::GfP2Coloc::load(&p).unwrap_or_else(|e| {
            eprintln!("=== GATE HARD FAIL: YP_P2_COLOC load {p}: {e} ===");
            std::process::exit(2);
        });
        eprintln!("[gate] YP_P2_COLOC colocated edge+code array attached ({}) (load tripwire PASSED)", p);
        engine.set_gf_p2_coloc(coloc);
    }
    // GF_P2B (P2 phase 2, 2026-10-24): YP_P2_1BIT=1 swaps the WALK ESTIMATOR
    // to the 1-bit sign dot (gf-p2b-v1; pre-reg ledger ~19:4x). DEFAULT OFF =
    // bit-identical. 2-bit mode only; the YP_BAND=1 certificate remains
    // 2-bit-calibrated — under 1-bit it is reported as UNSOUND-CERT (the clean
    // estimator cost is the YP_BAND=0 arm; see the pre-reg).
    if std::env::var("YP_P2_1BIT").map(|v| v == "1").unwrap_or(false) {
        if !is_2bit {
            eprintln!("=== GATE HARD FAIL: YP_P2_1BIT requires 2-bit mode (4-level file at argv[9]) ===");
            std::process::exit(2);
        }
        eprintln!("[gate] YP_P2_1BIT=1: walk estimator = 1-bit sign dot (NOT bit-identical; band cert 2-bit-calibrated = UNSOUND-CERT if YP_BAND=1)");
    }
    // GF_PF lever 2 (THP deployment, fetch-lever program 2026-10-24): env
    // YP_THP=1 (default OFF = zero new behavior) asks the kernel for
    // transparent hugepages on the three big walk arrays — LIGHTFOOT edge
    // rows, flat walk codes, layer-0 graph CSR edges — BEFORE any query
    // faults them in (fault-time allocation is where THP materializes).
    // Linux-only mechanism; macOS logs the documented no-op. Side-effect-
    // free by construction: the paired ON/OFF RESDUMP FNV gate verifies.
    if std::env::var("YP_THP").map(|v| v == "1").unwrap_or(false) {
        for (name, ptr, len) in engine.thp_ranges() {
            pams::rabitq::thp_hugepage(name, ptr, len);
        }
        eprintln!("[gate] YP_THP=1 applied to the big walk arrays (see [gf_pf/thp] lines)");
    }
    // CODEC DUEL 1.5b (b27): arm PQ4-ADC mode (REGISTRY_CODEC_20261020 arm B).
    // The space flag (raw vs rotated) is baked into the codebook file's sidecar
    // name by the trainer (b27_codec_pq_train.rs); the band certifier then runs
    // the FIXED UNCERTIFIED margin (sv=rv=1, YP_BAND_M sweep per the registry).
    if lf_codec == "pq48" {
        let cbp = std::env::var("YP_PQ_CB").expect("YP_LF_CODEC=pq48 requires YP_PQ_CB=<codebook.f32>");
        let cb = read_f32(&cbp);
        let raw = std::env::var("YP_PQ_RAW").map(|v| v == "1").unwrap_or(false);
        engine.set_pq(cb, raw);
        eprintln!("[gate] PQ4-ADC armed from {} (raw={})", cbp, raw);
    } else if !lf_codec.is_empty() && lf_codec != "rabitq48" {
        eprintln!("=== GATE HARD FAIL: unknown YP_LF_CODEC={:?} (want rabitq48|pq48) ===", lf_codec);
        std::process::exit(2);
    }
    // SIZE-DIAL 1b (b27): dim-subsample ranking for sub-48B 1-bit lanes
    // (u32 LE, k entries — the top-variance rotated dims, MX2-probe method,
    // emitted by pack_rabitq1_sub.py). set_sub_rank asserts k == row*8.
    if let Ok(p) = std::env::var("YP_RQ1_SUBRANK") {
        let raw = std::fs::read(&p).expect("YP_RQ1_SUBRANK read");
        assert!(raw.len() % 4 == 0, "YP_RQ1_SUBRANK: u32 LE file");
        let rank: Vec<u32> = raw.chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        engine.set_sub_rank(rank.clone());
        eprintln!("[gate] 1-bit SUBSET ranking attached: {} dims from {} (lane_bytes={})",
            rank.len(), p, codes.len() / n);
    }

    // MOAT MX3 (block 28): pass-1 answer dump (per-query verified top-100,
    // node indices — YP_DUMP_VTOP=<csv>) and its reload for the trace run
    // (YP_MX3_VTOP=<csv>). Used by the oracle's stop-safe pop computation.
    let mut vtop_out = std::env::var("YP_DUMP_VTOP").ok().map(|p| {
        use std::io::Write;
        let f = std::fs::File::create(&p).expect("YP_DUMP_VTOP create");
        let mut b = std::io::BufWriter::new(f);
        writeln!(b, "q,id").unwrap();
        eprintln!("=== [yp-mx3] PASS-1 ANSWER DUMP ARMED: verified top-100 per query -> {p} ===");
        b
    });
    #[cfg(feature = "prof")]
    let vtop_map: std::collections::HashMap<u64, std::sync::Arc<std::collections::HashSet<u32>>> = {
        let mut raw: std::collections::HashMap<u64, std::collections::HashSet<u32>> =
            std::collections::HashMap::new();
        if let Ok(p) = std::env::var("YP_MX3_VTOP") {
            let txt = std::fs::read_to_string(&p).unwrap_or_else(|e| {
                eprintln!("=== GATE HARD FAIL: YP_MX3_VTOP={p} unreadable: {e} ===");
                std::process::exit(2);
            });
            for line in txt.lines().skip(1) {
                let mut it = line.split(',');
                let q: u64 = it.next().and_then(|s| s.parse().ok()).unwrap_or(u64::MAX);
                let id: u32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(u32::MAX);
                if q != u64::MAX && id != u32::MAX {
                    raw.entry(q).or_default().insert(id);
                }
            }
            eprintln!("=== [yp-mx3] VTOP LOADED: {} queries from {p} ===", raw.len());
        }
        raw.into_iter().map(|(k, v)| (k, std::sync::Arc::new(v))).collect()
    };
    let gt = read_npy_i64(&a[7]);
    // YP_RECALL_K (b27_r10): recall basis. Default 100 = banked behavior (bit-identical).
    // K<100 scores the top-K verified results against gt[0..K] -> recall@K (board-metric
    // alignment probe: rivals' published bars are recall@10-class).
    let rk: usize = std::env::var("YP_RECALL_K").ok().and_then(|v| v.parse().ok()).unwrap_or(100).clamp(1, 100);
    let nq_all = gt.len();
    let nq: usize = a.get(8).and_then(|s| s.parse().ok()).unwrap_or(nq_all).min(nq_all);
    let qbytes = std::fs::read(a[7].replace(".npy", ".queries.f32")).expect("queries");
    // 2026-11-11 council fix (results-integrity seat P1): if argv[7] lacks the
    // .npy suffix, the replace is a no-op and the npy ITSELF gets reinterpreted
    // as f32 queries — slices succeed (file is bigger), silent garbage queries,
    // recall collapses looking like an index defect. Loud-fail on size.
    assert_eq!(qbytes.len(), nq_all * d * 4,
        "queries file size {} != nq_all({})*d({})*4 — argv[7] must be the .npy path",
        qbytes.len(), nq_all, d);
    let queries: Vec<Vec<f32>> = (0..nq_all)
        .map(|j| qbytes[j * d * 4..(j + 1) * d * 4]
            .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
        .collect();

    let mut ef_ladder: Vec<usize> = std::env::var("YP_EFS")
        .unwrap_or_else(|_| "128,256,512".into())
        .split(',').filter_map(|s| s.trim().parse().ok()).collect();
    // 2026-11-11 council fix (gate-binary seat P1): an empty/all-garbage ladder
    // used to print "GATE PASSED" with zero tiers (the other five gates still
    // do — fixed there separately). Loud-fail instead of a vacuous success.
    assert!(!ef_ladder.is_empty(), "YP_EFS parsed to an EMPTY ef ladder");
    let cand: usize = std::env::var("YP_CAND").ok().and_then(|v| v.parse().ok()).unwrap_or(500);
    let reps: usize = std::env::var("YP_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);

    // GLASSFOOT G3 (gf_c, THE HINGE): pop-time prefetch-lead resolution.
    // YP_GF_PFPO SET -> use it verbatim ("0" = OFF = bit-identical, no
    // autotune — this is what the paired timing gate and the RESDUMP
    // integrity arms pass so every run's po is explicit in argv+env).
    // UNSET -> LOAD-TIME AUTOTUNE (glass Optimize() pattern — copy the
    // TUNING, not the constant; our CI shows optimal po varies by silicon):
    // sweep po over {0,1,2,4,8,12,16,20,24,28,32,36,40,44} on a FIXED subset of the first
    // YP_GF_TUNE_N (default 1000) queries at the first ladder ef, 2 warmup
    // passes per po, keep the best walk time; the table + chosen po are
    // printed. Autotune affects TIMING ONLY — answers are bit-identical at
    // every po (prefetch is side-effect-free; the RESDUMP FNV pairing
    // verifies per arm). Autotune runs only when the gf arm is armed; a
    // non-gf engine keeps po=0 forever (default-OFF gating).
    if engine.gf_armed() {
        match std::env::var("YP_GF_PFPO").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(po) => {
                engine.set_gf_po(po);
                eprintln!("[gate] gf: YP_GF_PFPO={} env override (autotune skipped; \
                           YP_GF_PFGRAPH={})", po,
                    std::env::var("YP_GF_PFGRAPH").unwrap_or_default());
            }
            None => {
                let tune_n: usize = std::env::var("YP_GF_TUNE_N").ok()
                    .and_then(|v| v.parse().ok()).unwrap_or(1000).min(nq);
                let tune_ef = ef_ladder.first().copied().unwrap_or(1536);
                engine.set_ef_search(tune_ef);
                let grid = [0usize, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44];
                let mut table: Vec<(usize, f64)> = Vec::new();
                for &po in &grid {
                    engine.set_gf_po(po);
                    for _ in 0..2 { // warmups (same fixed subset per po)
                        for qi in 0..tune_n {
                            let qq = engine.prep(&queries[qi]);
                            let _ = engine.search(&qq, cand);
                        }
                    }
                    let mut tot = 0f64;
                    for qi in 0..tune_n {
                        let qq = engine.prep(&queries[qi]);
                        let ts = Instant::now();
                        let _ = engine.search(&qq, cand);
                        tot += ts.elapsed().as_secs_f64();
                    }
                    let us = tot * 1e6 / tune_n as f64;
                    table.push((po, us));
                    eprintln!("[gate] gf autotune po={:>2} walk_mean={:7.1}us \
                               (nq={} ef={} reps=1 warmups=2)", po, us, tune_n, tune_ef);
                }
                // best walk time; ties resolve to the SMALLER po (fewer
                // wasted issue slots — same convention as glass's grid scan).
                let mut best: (usize, f64) = table[0];
                for &(po, us) in &table[1..] {
                    if us < best.1 { best = (po, us); }
                }
                engine.set_gf_po(best.0);
                eprintln!("[gate] gf autotune CHOSEN po={} table={:?} \
                           (answers at every po bit-identical by construction)",
                    best.0, table);
            }
        }
    }

    // exact-L2 key on raw payload: ||x||^2 - 2x·q (const ||q||^2 dropped).
    // dot_d (NATIVEd b27, was dot384): layer-2 verify kernel (band spec §4)
    // — 4 independent f32 accumulators. aarch64 NEON always available; x86_64
    // runtime-dispatched AVX-512/AVX2 per float_hnsw.rs pattern.
    // NATIVEd: d is a RUNTIME parameter (resolved from P.f32 at load); the
    // SIMD arms cover d in exact width-strides and finish the (d % width)
    // tail scalar. At d=384 (divisible by 64/32/16) NO tail executes and the
    // stride coverage is textually identical to the audited dot384 loops, so
    // the yahoo champion guard (pops 98805/133173, recall 0.90105/0.93656)
    // holds bit-identically.
    // CROSS-ARCH LAW: both x86 loops were COMPILED-ONLY until 2026-10-15 and
    // carried a real bug (4-apart offsets with wider loads -> overlapping
    // accumulators + out-of-bounds tail reads); rewritten with exact 4x-width
    // strides and validated on the droplet (see ~/yp_ann/logs/x86_port.log,
    // rq2_x86_check bin). Droplet timings remain non-bankable (throttled VM).
    // task-1 (block 2): software prefetch for the band verify path. The exact
    // score loop is DRAM-bound (~278ns/cand on the 2.15GB payload); issuing the
    // row prefetches BEFORE scoring overlaps the misses.
    #[inline(always)]
    unsafe fn prefetch_us(p: *const f32) {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!("prfm pldl1keep, [{}]", in(reg) p, options(nostack, preserves_flags));
        }
        #[cfg(target_arch = "x86_64")]
        unsafe {
            core::arch::x86_64::_mm_prefetch(p as *const i8, core::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let _ = p;
    }
    #[allow(dead_code)] // used as the x86 fallback arm, SIMD tails, non-SIMD archs
    fn dot_scalar_range(x: &[f32], q: &[f32], from: usize, to: usize) -> f32 {
        let mut s = 0f32;
        for j in from..to { s += x[j] * q[j]; }
        s
    }
    #[cfg(target_arch = "aarch64")]
    fn dot_d(x: &[f32], q: &[f32], d: usize) -> f32 {
        #[target_feature(enable = "neon")]
        unsafe fn neon(x: &[f32], q: &[f32], d: usize) -> f32 {
            use std::arch::aarch64::*;
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            let mut j = 0usize;
            while j + 16 <= d {
                a0 = vfmaq_f32(a0, vld1q_f32(x.as_ptr().add(j)), vld1q_f32(q.as_ptr().add(j)));
                a1 = vfmaq_f32(a1, vld1q_f32(x.as_ptr().add(j + 4)), vld1q_f32(q.as_ptr().add(j + 4)));
                a2 = vfmaq_f32(a2, vld1q_f32(x.as_ptr().add(j + 8)), vld1q_f32(q.as_ptr().add(j + 8)));
                a3 = vfmaq_f32(a3, vld1q_f32(x.as_ptr().add(j + 12)), vld1q_f32(q.as_ptr().add(j + 12)));
                j += 16;
            }
            // scalar tail (EMPTY at d=384 = 24 x 16 exactly — bit-identical
            // to the legacy dot384 NEON loop)
            let tail = dot_scalar_range(x, q, j, d);
            vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))) + tail
        }
        unsafe { neon(x, q, d) }
    }
    #[cfg(target_arch = "x86_64")]
    fn dot_d(x: &[f32], q: &[f32], d: usize) -> f32 {
        use std::sync::OnceLock;
        type DotFn = fn(&[f32], &[f32], usize) -> f32;
        static DOT: OnceLock<DotFn> = OnceLock::new();
        let f = *DOT.get_or_init(|| {
            // 4 accumulators x 16 floats, stride 64: exact non-overlapping
            // coverage (the 2026-10-15 audit found the old 4-apart offsets
            // double-counted and read past the slice end). Scalar tail for
            // d % 64 (EMPTY at d=384 = 6 x 64 — bit-identical to dot384).
            #[target_feature(enable = "avx512f")]
            unsafe fn avx512(x: &[f32], q: &[f32], d: usize) -> f32 {
                use std::arch::x86_64::*;
                let mut a0 = _mm512_setzero_ps();
                let mut a1 = _mm512_setzero_ps();
                let mut a2 = _mm512_setzero_ps();
                let mut a3 = _mm512_setzero_ps();
                let mut j = 0usize;
                while j + 64 <= d {
                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(x.as_ptr().add(j)), _mm512_loadu_ps(q.as_ptr().add(j)), a0);
                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(x.as_ptr().add(j + 16)), _mm512_loadu_ps(q.as_ptr().add(j + 16)), a1);
                    a2 = _mm512_fmadd_ps(_mm512_loadu_ps(x.as_ptr().add(j + 32)), _mm512_loadu_ps(q.as_ptr().add(j + 32)), a2);
                    a3 = _mm512_fmadd_ps(_mm512_loadu_ps(x.as_ptr().add(j + 48)), _mm512_loadu_ps(q.as_ptr().add(j + 48)), a3);
                    j += 64;
                }
                let s = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
                _mm512_reduce_add_ps(s) + dot_scalar_range(x, q, j, d)
            }
            // 4 accumulators x 8 floats, stride 32: exact coverage, no
            // overlap, no tail overread. Scalar tail for d % 32 (EMPTY at
            // d=384 = 12 x 32 — bit-identical to dot384).
            #[target_feature(enable = "avx2", enable = "fma")]
            unsafe fn avx2(x: &[f32], q: &[f32], d: usize) -> f32 {
                use std::arch::x86_64::*;
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();
                let mut j = 0usize;
                while j + 32 <= d {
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
                _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehdup_ps(s2)))
                    + dot_scalar_range(x, q, j, d)
            }
            unsafe {
                // closures coerce to the safe fn pointer; the unsafe kernels
                // stay #[target_feature] (safe to call here: detection passed)
                if std::arch::is_x86_feature_detected!("avx512f") { |a: &[f32], b: &[f32], d: usize| unsafe { avx512(a, b, d) } }
                else if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") { |a: &[f32], b: &[f32], d: usize| unsafe { avx2(a, b, d) } }
                else { |a: &[f32], b: &[f32], d: usize| dot_scalar_range(a, b, 0, d) }
            }
        });
        f(x, q, d)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    fn dot_d(x: &[f32], q: &[f32], d: usize) -> f32 {
        dot_scalar_range(x, q, 0, d)
    }
    // GF_V V1: f16->f32 widen dot over the raw u16 half rows. Chosen over the
    // crown fp16-LUT class: the verify loop is DRAM-BOUND (256B rows), the
    // arithmetic is a negligible fraction, and the widen dot keeps the exact
    // stage semantics identical to dot_d (same 4-accumulator shape, f32 FMA
    // after conversion) — only the LOAD width halves. The conversion is the
    // ffi_shootout.rs exponent-shift trick (exact for ALL f16 incl.
    // subnormals; LLVM vectorizes it to NEON — the stdarch f16 intrinsics
    // are unstable on this toolchain, 2026-10-25). aarch64: plain 4-accum
    // loop, auto-vectorized. x86_64: F16C vcvtph2ps vector arm with the
    // trick as the runtime fallback (cross-arch law: compile-checked via
    // --target, labeled in the chain log).
    #[inline(always)]
    fn half_widen(h: u16) -> f32 {
        // ffi_shootout.rs f16_to_f32_exact: mantissa+exp bits land in an f32
        // subnormal; one x 2^112 multiply normalizes exactly.
        let mag = f32::from_bits(((h & 0x7fff) as u32) << 13) * f32::from_bits(0x7780_0000);
        if h & 0x8000 != 0 { -mag } else { mag }
    }
    #[cfg(target_arch = "aarch64")]
    fn dot_f16(x: &[u16], q: &[f32], d: usize) -> f32 {
        // 4 independent accumulators, same shape as dot_d's NEON arm; LLVM
        // vectorizes the convert (integer shift + f32 multiply) + FMA.
        let (mut a0, mut a1, mut a2, mut a3) = (0f32, 0f32, 0f32, 0f32);
        let mut j = 0usize;
        while j + 4 <= d {
            a0 += half_widen(x[j]) * q[j];
            a1 += half_widen(x[j + 1]) * q[j + 1];
            a2 += half_widen(x[j + 2]) * q[j + 2];
            a3 += half_widen(x[j + 3]) * q[j + 3];
            j += 4;
        }
        let tail: f32 = (j..d).map(|k| half_widen(x[k]) * q[k]).sum();
        (a0 + a1) + (a2 + a3) + tail
    }
    #[cfg(target_arch = "x86_64")]
    fn dot_f16(x: &[u16], q: &[f32], d: usize) -> f32 {
        use std::sync::OnceLock;
        type DotFn = fn(&[u16], &[f32], usize) -> f32;
        static DOT: OnceLock<DotFn> = OnceLock::new();
        let f = *DOT.get_or_init(|| {
            // F16C: 8 halves -> 8 floats per convert; 4 accumulators, exact
            // non-overlapping coverage, scalar tail for d % 32 (EMPTY at
            // d=128 = 4 x 32 exactly).
            #[target_feature(enable = "f16c", enable = "avx", enable = "fma")]
            unsafe fn f16c(x: &[u16], q: &[f32], d: usize) -> f32 {
                use std::arch::x86_64::*;
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();
                let mut j = 0usize;
                while j + 32 <= d {
                    a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(x.as_ptr().add(j) as *const __m128i)), _mm256_loadu_ps(q.as_ptr().add(j)), a0);
                    a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(x.as_ptr().add(j + 8) as *const __m128i)), _mm256_loadu_ps(q.as_ptr().add(j + 8)), a1);
                    a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(x.as_ptr().add(j + 16) as *const __m128i)), _mm256_loadu_ps(q.as_ptr().add(j + 16)), a2);
                    a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(x.as_ptr().add(j + 24) as *const __m128i)), _mm256_loadu_ps(q.as_ptr().add(j + 24)), a3);
                    j += 32;
                }
                let s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
                let lo = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
                let sh = _mm_movehl_ps(lo, lo);
                let s2 = _mm_add_ps(lo, sh);
                _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehdup_ps(s2)))
                    + (j..d).map(|k| half_widen(x[k]) * q[k]).sum::<f32>()
            }
            unsafe {
                if std::arch::is_x86_feature_detected!("f16c") && std::arch::is_x86_feature_detected!("fma") {
                    |a: &[u16], b: &[f32], d: usize| unsafe { f16c(a, b, d) }
                } else {
                    |a: &[u16], b: &[f32], d: usize| (0..d).map(|k| half_widen(a[k]) * b[k]).sum()
                }
            }
        });
        f(x, q, d)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    fn dot_f16(x: &[u16], q: &[f32], d: usize) -> f32 {
        (0..d).map(|k| half_widen(x[k]) * q[k]).sum()
    }
    // GF_V V1: x2 (||x||^2) from the SAME precision as the verify dot, so the
    // exact stage is self-consistent at f16 rounding (default OFF = f32 x2,
    // the banked loop verbatim).
    let x2: Vec<f32> = match payload_f16 {
        Some(ref p16) => (0..n).map(|i| {
            let mut s = 0f32;
            for j in 0..d { let v = half_widen(p16[i * d + j]); s += v * v; }
            s
        }).collect(),
        None => (0..n).map(|i| {
            let mut s = 0f32;
            for j in 0..d { let v = payload[i * d + j]; s += v * v; }
            s
        }).collect(),
    };
    let exact_key = |i: usize, q: &[f32]| -> f32 {
        match payload_f16 {
            Some(ref p16) => x2[i] - 2.0 * dot_f16(&p16[i * d..i * d + d], q, d),
            None => x2[i] - 2.0 * dot_d(&payload[i * d..i * d + d], q, d),
        }
    };

    // debug: YP_DUMP_EDGES=i,j,k — print my loader's edge slices (CSR-misalignment canary)
    if let Ok(spec) = std::env::var("YP_DUMP_EDGES") {
        for tok in spec.split(',') {
            let idx: usize = tok.trim().parse().unwrap_or(0);
            let deg = engine.debug_degree(idx);
            let first: Vec<u32> = engine.debug_edges(idx, 8);
            println!("[debug] node {} deg={} first_edges={:?}", idx, deg, first);
        }
        return;
    }

    // debug: YP_DEBUG_KEY=<qi> prints engine est keys vs exact L2 keys for a
    // probe of nodes (deterministic sample) — the convention-desync canary.
    if let Ok(dqi) = std::env::var("YP_DEBUG_KEY").and_then(|v| v.parse::<usize>().map_err(|_| std::env::VarError::NotPresent)) {
        let qq = engine.prep(&queries[dqi.min(nq_all - 1)]);
        let mut pairs: Vec<(f32, f32)> = Vec::new();
        for i in (0..n).step_by(1399).take(1000) {
            pairs.push((engine.key(i, &qq), exact_key(i, &queries[dqi.min(nq_all - 1)])));
        }
        let ex: Vec<f32> = pairs.iter().map(|p| p.1).collect();
        let es: Vec<f32> = pairs.iter().map(|p| p.0).collect();
        let (mx, sx) = (ex.iter().sum::<f32>() / ex.len() as f32, 0f32);
        let _ = sx;
        let me = mx;
        let ms = es.iter().sum::<f32>() / es.len() as f32;
        let cov = ex.iter().zip(es.iter()).map(|(a, b)| (a - me) * (b - ms)).sum::<f32>();
        let vx = ex.iter().map(|a| (a - me) * (a - me)).sum::<f32>();
        let vs = es.iter().map(|a| (a - ms) * (a - ms)).sum::<f32>();
        let corr = cov / (vx * vs).sqrt();
        println!("[debug] q={} est-vs-exact Pearson on 1000 nodes: {:.4}", dqi, corr);
        println!("[debug] gt[{}][:6] = {:?}", dqi, &gt[dqi.min(nq_all - 1)][..6]);
        println!("[debug] queries[{}][:4] = {:?}", dqi, &queries[dqi.min(nq_all - 1)][..4]);
        for i in (0..6usize).map(|k| k * 1399) {
            println!("[debug] node {:>8} engine_key {:+.6} exact_key {:+.6}", i,
                engine.key(i, &qq), exact_key(i, &queries[dqi.min(nq_all - 1)]));
        }
        return;
    }

    // debug: YP_DEBUG_RES=<qi> — where do gt members land in the walk result?
    if let Ok(dqi) = std::env::var("YP_DEBUG_RES").and_then(|v| v.parse::<usize>().map_err(|_| std::env::VarError::NotPresent)) {
        let qi = dqi.min(nq_all - 1);
        engine.set_ef_search(std::env::var("YP_EF").ok().and_then(|v| v.parse().ok()).unwrap_or(256));
        let qq = engine.prep(&queries[qi]);
        let res = engine.search(&qq, cand);
        println!("[debug] res.len={} first10:", res.len());
        for (id, k) in res.iter().take(10) {
            println!("[debug]   id {:>8} key {:+.6} exact {:+.6}", id, k, exact_key(*id as usize, &queries[qi]));
        }
        let pos: std::collections::HashMap<i64, usize> = res.iter().enumerate()
            .map(|(p, (id, _))| (*id as i64, p)).collect();
        let gset: std::collections::HashSet<i64> = gt[qi].iter().copied().collect();
        let hits_in_500 = res.iter().filter(|(id, _)| gset.contains(&(*id as i64))).count();
        let in100 = res.iter().take(100).filter(|(id, _)| gset.contains(&(*id as i64))).count();
        println!("[debug] gt hits in res500={} in top100={}", hits_in_500, in100);
        for g in gt[qi].iter().take(8) {
            match pos.get(g) {
                Some(p) => println!("[debug]   gt {} at rank {} key {:+.6} exact {:+.6}", g, p,
                    res[*p].1, exact_key(*g as usize, &queries[qi])),
                None => println!("[debug]   gt {} NOT in res500 (exact {:+.6})", g,
                    exact_key(*g as usize, &queries[qi])),
            }
        }
        return;
    }

    println!("[gate] nq={} cand={} reps={} efs={:?} (SCOUT grade ±30%; M3, Xeon=M3/2.4)", nq, cand, reps, ef_ladder);
    // Layer-2 band params (bound-verify spec §1): multiplier on the calibrated
    // eps0=0.25 bound, and anchor rank (insurance against anchor UNDERESTIMATE).
    // Default 0.22 = tightest value still >= the recipe's observed max violation
    // (0.207 of the eps0 bound); block-2 sweep: parity held to M=0.10 on nq=200
    // but M<0.21 certifies below the measured max error — rejected (see
    // STEP4_STATUS.md LAYERS 1+2).
    let mut band_m: f32 = std::env::var("YP_BAND_M").ok().and_then(|v| v.parse().ok()).unwrap_or(0.22);
    let band_anchor: usize = std::env::var("YP_BAND_ANCHOR").ok().and_then(|v| v.parse().ok()).unwrap_or(110);
    let eps0: f32 = 0.25; // calibrated bound (rabitq2_recipe.json), NOT an env knob
    // GF_V V2: empirical cert refinement (default OFF = theory eps verbatim).
    // The files are n-length f32: per-vector / per-region empirical
    // |est-exact| (1-1e-4)-quantiles x 1.25 margin (gf_v_eps_sampler +
    // gf_v_eps_analyze.py, protocol gf-v1); +inf = no evidence -> the
    // theory floor is kept. Applied as eps_eff = min(theory, emp, reg) at
    // BOTH the candidate and the anchor — min only TIGHTENS, so the
    // certificate stays sound by construction (pre-reg ~09:3x).
    let eps_emp: Option<Vec<f32>> = std::env::var("YP_EPS_EMP").ok().map(|p| {
        let v = read_f32(&p);
        assert_eq!(v.len(), n, "YP_EPS_EMP must be n-length f32 ({n}), got {}", v.len());
        eprintln!("[gate] GF_V V2: empirical per-vector eps armed ({})", p);
        v
    });
    let eps_reg: Option<Vec<f32>> = std::env::var("YP_EPS_REG").ok().map(|p| {
        let v = read_f32(&p);
        assert_eq!(v.len(), n, "YP_EPS_REG must be n-length f32 ({n}), got {}", v.len());
        eprintln!("[gate] GF_V V2: empirical per-region eps armed ({})", p);
        v
    });
    // GF_LG L2: syndrome-atlas geometric certificate state (default OFF).
    let l2: Option<L2Cert> = if std::env::var("YP_L2_CERT").map(|v| v == "1").unwrap_or(false) {
        if eps_emp.is_some() || eps_reg.is_some() {
            eprintln!("[gate] GF_LG L2 WARNING: YP_EPS_EMP/YP_EPS_REG armed alongside YP_L2_CERT — IGNORED (they certify bq8 keys, unsound for lattice keys)");
        }
        Some(L2Cert::load(n))
    } else { None };
    // BUILDER BLOCK 11: governor v1 (gate-level control wrapper). Off by
    // default => every `gov.on`-gated site below is dead code, bit-identical.
    let mut gov = Gov::from_env(ef_ladder.first().copied().unwrap_or(2048));
    let band_path = std::env::var("YP_BAND").map(|v| v == "1").unwrap_or(false) || gov.on;
    if gov.on {
        if !std::env::var("YP_BAND").map(|v| v == "1").unwrap_or(false) {
            eprintln!("[governor] YP_BAND implied ON (band certify signals required by the control law)");
        }
        // the governor owns ef; the outer ef ladder collapses to its start rung
        ef_ladder = vec![gov.ef()];
        band_m = band_m.max(gov.bm_min).min(gov.bm_max);
        if std::env::var("YP_COUNT_HOPS").map(|v| v != "1").unwrap_or(true) {
            eprintln!("[governor] WARNING: YP_COUNT_HOPS!=1 — walk eval counts in the health log will read 0");
        }
    }
    let band_csv = std::env::var("YP_BAND_CSV").ok();
    let mut csv_out = band_csv.as_ref().map(|p| {
        use std::io::Write;
        let mut f = std::fs::File::create(p).expect("YP_BAND_CSV create");
        writeln!(f, "ef,qi,band_size,recall_hit").unwrap();
        std::io::BufWriter::new(f)
    });
    // BUILDER BLOCK 26 (CLASS-1, cfg yp_burn): arm burners before the query
    // loop, stop + join after it. Burners spawn only when the feature is
    // compiled in AND YP_BURN=1; the walker never branches on burner state
    // beyond the one armed-load in publish().
    #[cfg(feature = "yp_burn")]
    let burners = arm_burners(&engine);
    // GLASSFOOT X0 (Cell A/B/C autopsy harness, cfg autopsy): create the
    // replay state before the ef loop (rep-0 traces only).
    #[cfg(feature = "autopsy")]
    let mut ap = if std::env::var("YP_GF_AUTOPSY").map(|v| v == "1").unwrap_or(false) {
        Some(ApState::new(
            &std::env::var("YP_GF_AUTOPSY_OUT").unwrap_or_else(|_| "/tmp/gf_x0_autopsy".into()),
            &engine))
    } else {
        None
    };
    // SUNBIRD Stage-1 delivery replay (cfg autopsy): load the certified
    // escape table (external ids) and map to local indices. OFF unless
    // YP_SB_ESCAPE_TABLE is set — the walk then runs bit-identical (guard).
    #[cfg(feature = "autopsy")]
    if pams::rabitq::sb::armed() {
        let path = std::env::var("YP_SB_ESCAPE_TABLE").unwrap();
        let ids: Vec<u64> = (0..n).map(|i| engine.nodes_pub_id(i)).collect();
        pams::rabitq::sb::load_table(&path, &ids);
    }
    // gf_mr1 S1: arm the per-pop full-cost recorder for the MAIN ef loop
    // only (the gf autotune above runs 24 uncounted warmup walks; poplog
    // rows must 1:1 the counted pops). No-op unless YP_POPLOG is set.
    #[cfg(feature = "prof")]
    pams::rabitq::poplog::begin_recording();
    if audit {
        // graph/data load amortization: everything before the first ef cell
        // (engine build, codes/P/payload/gt load, queries parse, tripwires).
        let su = t_setup0.elapsed();
        eprintln!("[audit] setup+load wall = {:.2}s -> amortized {:.2}us/query at nq*reps={} (negligible if < 0.1us)",
            su.as_secs_f64(), su.as_secs_f64() * 1e6 / (nq * reps).max(1) as f64, nq * reps);
    }
    // FIXED_OVERHEAD_AUDIT (2026-11-07) eager-load fix, banked-free-prize:
    // pull the one-time 320MB .sc2rows substrate load OUT of the first
    // search() (it fired inside qi=0's dispatch, ~22µs/query inside the e2e
    // clock at nq=10000×reps2). No-op unless YP_CORE=4/5; walk semantics
    // byte-identical (dispatch's get_or_init finds the substrate hot).
    pams::rabitq::sc_core::eager_load(&engine);

    // V2-1 (PREREG_V2_TIDYUP_20261108, council-reviewed): BATCH PREP.
    // Rabitq::prep depends only on the query vector (no ef/rep/seed
    // dependence — Skeptic-seat verified), so all nq preps are computed
    // ONCE per process instead of once per query per rep. Bit-identical by
    // construction: same function, same inputs; the guard's walk-counter
    // parity vs frozen V1 is the semantic-identity check.
    let t_v21_prep = std::time::Instant::now();
    let prepped: Vec<pams::rabitq::RqQuery> = (0..nq).map(|qi| engine.prep(&queries[qi])).collect();
    eprintln!("[v2-1] batch prep: {} queries in {:.1}ms ({:.2}us/q, one-time, OUTSIDE the e2e clock)",
        nq, t_v21_prep.elapsed().as_secs_f64() * 1e3,
        t_v21_prep.elapsed().as_secs_f64() * 1e6 / nq.max(1) as f64);
    let mut verified_pool: std::collections::HashSet<i64> = std::collections::HashSet::new();

    // V2-1 kill-criteria instrumentation (YP_PREP_DECOMP=1): is the ~10us prep
    // matvec-compute-dominated or alloc/table-dominated? Times full prep vs a
    // norm+P-matvec-only replica over up to 1000 queries. Measurement replica
    // only — the numbers never enter the walk.
    if std::env::var("YP_PREP_DECOMP").map(|v| v == "1").unwrap_or(false) {
        let k = nq.min(1000);
        let (mut t_full, mut t_mv) = (0u128, 0u128);
        for qi in 0..k {
            let q = &queries[qi];
            let t0 = std::time::Instant::now();
            let _rq = engine.prep(q);
            t_full += t0.elapsed().as_nanos();
            let t1 = std::time::Instant::now();
            let mut norm = 0f32;
            for &vv in q { norm += vv * vv; }
            let nr_q = norm.sqrt();
            let inv = if nr_q > 0.0 { 1.0 / nr_q } else { 0.0 };
            let mut qp_full = vec![0f32; m * d];
            for j in 0..m {
                let pbase = j * d * d;
                for i in 0..d {
                    let base = pbase + i * d;
                    let mut s = 0f32;
                    for x in 0..d { s += p[base + x] * q[x]; }
                    qp_full[j * d + i] = s * inv;
                }
            }
            std::hint::black_box(&qp_full);
            t_mv += t1.elapsed().as_nanos();
        }
        eprintln!("[v2-1 prep-decomp] n={} full={:.2}us/q  norm+matvec+qp_alloc={:.2}us/q  -> tables/allocs share = {:.2}us/q",
            k, t_full as f64 / k as f64 / 1e3, t_mv as f64 / k as f64 / 1e3,
            (t_full as f64 - t_mv as f64) / k as f64 / 1e3);
    }
    for &ef in &ef_ladder {
        engine.set_ef_search(ef);
        // GF G4 (gf_d): wall clock around the WHOLE ef cell (all reps) —
        // prep + walk + verify + governor. End-to-end single-thread QPS =
        // nq*reps/T, the SAME basis as pyglass's nq/T duel number.
        let ef_t0 = std::time::Instant::now();
        // YP_AUDIT per-cell phase accumulators (nanoseconds) + the SC2_PROF
        // walk-internal snapshot (deltas over exactly this cell's queries).
        let (mut au_prep, mut au_search, mut au_keyed, mut au_cert, mut au_pf,
             mut au_score, mut au_topk, mut au_recall, mut au_wall) =
            (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        let mut au_first = 0u64; // qi=0,rep=0 search (lazy one-time load)
        let mut au_wall_first = 0f64;
        use std::sync::atomic::Ordering as AuOrd;
        let sc2_0 = (
            pams::rabitq::sc_core::SC2_PROF_SUM_WALK.load(AuOrd::Relaxed),
            pams::rabitq::sc_core::SC2_PROF_SUM_SKEL.load(AuOrd::Relaxed),
            pams::rabitq::sc_core::SC2_PROF_SUM_STAGE.load(AuOrd::Relaxed),
            pams::rabitq::sc_core::SC2_PROF_SUM_BLOCK.load(AuOrd::Relaxed),
            pams::rabitq::sc_core::SC2_INT_POPS.load(AuOrd::Relaxed));
        let mut recalls = Vec::new();
        let mut recalls10 = Vec::new();
        let mut walk_us = Vec::new();
        let mut verify_us = Vec::new();
        let mut verify_pf_us: Vec<f64> = Vec::new();
        let mut band_sizes: Vec<usize> = Vec::new();
        let hops0 = pams::float_hnsw::HOPS.load(std::sync::atomic::Ordering::Relaxed);
        let eh0 = pams::float_hnsw::EDGE_HOPS.load(std::sync::atomic::Ordering::Relaxed);
        let pr0 = pams::float_hnsw::PRUNED_EDGES.load(std::sync::atomic::Ordering::Relaxed);
    // MOAT M2 paired-gate integrity: visited-skipped block counter (the
    // YP_VSKIP=1 arm of the OFF==ON byte-identical counter gate).
    let vs0 = pams::rabitq::VSKIP_BLOCKS.load(std::sync::atomic::Ordering::Relaxed);
    // MOAT M2: YP_DUMP_RES=1 prints a per-query FNV-1a of the raw walk
    // result (len + id/key bits in drain order) — the results-trajectory
    // half of the OFF==ON byte-identical counter gate.
    let dump_res = std::env::var("YP_DUMP_RES").map(|v| v == "1").unwrap_or(false);
        for rep in 0..reps {
            let mut hits = 0usize;
            let mut hits10 = 0usize;
            // RULING H STAGE 2': K=2 interleave (YP_INTERLEAVE=1). Pairing via
            // a stash: even qi starts a pair inside ONE engine call; odd qi
            // consumes the stashed partner result. RESDUMP stays qi-tagged in
            // submission order. Odd nq / unsupported compositions fall back to
            // plain search().
            let mut pending_pair: Option<Vec<(u64, f32)>> = None;
            for qi in 0..nq {
                let t0 = Instant::now();
                // V2-1: prep served from the once-per-process batch (above);
                // au_prep stays ~0 — that IS the measured saving.
                let qq = &prepped[qi];
                #[cfg(feature = "autopsy")]
                if ap.is_some() && rep == 0 {
                    let targets: Vec<i64> = gt[qi].iter().take(10).copied().collect();
                    pams::rabitq::autopsy::begin_query(&targets);
                }
                // SUNBIRD delivery replay: per-query gt10 pending set + stall
                // window reset (no-op unless YP_SB_ESCAPE_TABLE is set; runs
                // EVERY rep so counters/window stay per-query consistent).
                #[cfg(feature = "autopsy")]
                {
                    let targets: Vec<i64> = gt[qi].iter().take(10).copied().collect();
                    pams::rabitq::sb::begin_query(qi, &targets);
                }
                // MOAT MX3 (block 28, prof-only): select this query's answer
                // set + rep-0 recording before the walk.
                #[cfg(feature = "prof")]
                pams::rabitq::mx3::begin_query(qi as u64,
                    vtop_map.get(&(qi as u64)).cloned(), rep == 0);
                // governor (block 11): per-query walk counters = HOPS/EDGE_HOPS
                // deltas (YP_COUNT_HOPS=1 required for nonzero readings).
                let (h0, e0) = if gov.on {
                    gov.begin_query();
                    use std::sync::atomic::Ordering::Relaxed;
                    (pams::float_hnsw::HOPS.load(Relaxed), pams::float_hnsw::EDGE_HOPS.load(Relaxed))
                } else { (0u64, 0u64) };
                let ta = if audit { Some(Instant::now()) } else { None };
                let res: Vec<(u64, f32)> = match pending_pair.take() {
                    Some(r) => r,
                    None if ilv && qi + 1 < nq => {
                        match engine.search_k2(qq, &prepped[qi + 1], cand) {
                            Some((ra, rb)) => { pending_pair = Some(rb); ra }
                            None => engine.search(qq, cand),
                        }
                    }
                    None => engine.search(qq, cand),
                };
                if let Some(t) = ta {
                    let s_ns = t.elapsed().as_nanos() as u64;
                    if qi == 0 && rep == 0 {
                        // the one-time lazy substrate load (SC2_ROWS 320MB +
                        // T1-T5/T7 tripwires + DERIVED init) fires inside the
                        // FIRST search — accounted separately, excluded from
                        // the per-query means (load amortization, not fixed
                        // per-query overhead).
                        au_first = s_ns;
                    } else {
                        au_search += s_ns;
                    }
                }
                #[cfg(feature = "autopsy")]
                let ap_trace = if ap.is_some() && rep == 0 {
                    pams::rabitq::autopsy::take()
                } else {
                    None
                };
                if dump_res {
                    let mut h = 0xcbf2_9ce4_8422_2325u64;
                    {
                        let mut mix = |b: u8| { h ^= b as u64; h = h.wrapping_mul(0x0000_0100_0000_01b3); };
                        for b in (res.len() as u64).to_le_bytes() { mix(b); }
                        for &(id, k) in &res {
                            for b in (id as u64).to_le_bytes() { mix(b); }
                            for b in k.to_bits().to_le_bytes() { mix(b); }
                        }
                    }
                    eprintln!("[gate] RESDUMP qi={} len={} fnv={:016x}", qi, res.len(), h);
                }
                if gov.on {
                    use std::sync::atomic::Ordering::Relaxed;
                    gov.end_query(
                        pams::float_hnsw::HOPS.load(Relaxed) - h0,
                        pams::float_hnsw::EDGE_HOPS.load(Relaxed) - e0);
                }
                // band selection: top-100 by est key, or bound-adaptive when YP_BAND=1
                // (certify out candidates whose upper bound clears the anchor's lower bound).
                // Layer-2 spec §0 defect fixes: PER-CANDIDATE scale (was one global
                // max-norm), PER-SIDE eps (anchor's margin uses eps at the ANCHOR's id),
                // YP_BAND_M rename (was YP_EPS0 default 1.9 = admit-everything debug
                // leftover), real timing of the exact-score loop (was +band_size*0.05).
                let band_size;
                // GF_V V2: eps tightening (default OFF = identity).
                let tight = |mut e: f32, i: usize| -> f32 {
                    if let Some(ref v) = eps_emp { let x = v[i]; if x.is_finite() && x < e { e = x; } }
                    if let Some(ref v) = eps_reg { let x = v[i]; if x.is_finite() && x < e { e = x; } }
                    e
                };
                // governor (block 11) per-query signal scratch (dead unless gov.on)
                let mut cand_eps: Vec<f32> = Vec::new();
                let mut band_est: Vec<f32> = Vec::new();
                let mut band_eps: Vec<f32> = Vec::new();
                let verified: &std::collections::HashSet<i64> = if band_path {
                    // GF_LG L2: per-query constants (dead unless armed)
                    let l2q = l2.as_ref().map(|l| l.query_prep(qq, d));
                    let ta = if audit { Some(Instant::now()) } else { None };
                    let mut keyed: Vec<(f32, u64)> = if let (Some(l), Some(q)) = (&l2, &l2q) {
                        l.rekey(&res, q, &nr, &x2, d)
                    } else {
                        res.into_iter().map(|(id, k)| (k, id)).collect()
                    };
                    keyed.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
                    if let Some(t) = ta { au_keyed += t.elapsed().as_nanos() as u64; }
                    let ta = if audit { Some(Instant::now()) } else { None };
                    let mut band: Vec<u64> = Vec::new();
                    if gov.on { cand_eps.reserve(keyed.len()); }
                    if keyed.len() > 100 {
                        // 2026-11-11 (gate-binary seat P2): YP_BAND_ANCHOR=0 or
                        // keyed.len()==0 underflowed usize here (debug panic /
                        // release OOB). Clamp at 1.
                        let a_idx = band_anchor.max(1).min(keyed.len().max(1)) - 1;
                        let (t_key, t_id) = keyed[a_idx];
                        let tid = t_id as usize;
                        // anchor margin: eps at the ANCHOR's own id (defect fix #2)
                        // GF_LG L2: exact geometric eps (lattice keys) or the
                        // theory formula (bq8 keys) — never mixed.
                        let eps_t = match (&l2, &l2q) {
                            (Some(l), Some(q)) => l.eps(tid, &nr, qq.nr_q, q),
                            _ => tight(band_m * eps0 * (engine.bound_rv(tid) / sv[tid])
                                * 2.0 * nr[tid] * qq.nr_q, tid),
                        };
                        for &(k, id) in &keyed {
                            let ii = id as usize;
                            // per-candidate scale (defect fix #1)
                            let eps_i = match (&l2, &l2q) {
                                (Some(l), Some(q)) => l.eps(ii, &nr, qq.nr_q, q),
                                _ => tight(band_m * eps0 * (engine.bound_rv(ii) / sv[ii])
                                    * 2.0 * nr[ii] * qq.nr_q, ii),
                            };
                            if gov.on { cand_eps.push(eps_i); }
                            if k - eps_i < t_key + eps_t || band.len() < 100 {
                                band.push(id);
                                if gov.on { band_est.push(k); band_eps.push(eps_i); }
                            }
                        }
                    } else {
                        if gov.on {
                            for &(_k, _id) in &keyed { cand_eps.push(f32::INFINITY); }
                        }
                        band = keyed.iter().map(|&(_k, id)| id).collect();
                        if gov.on {
                            for &(k, _id) in &keyed { band_est.push(k); }
                            band_eps = vec![f32::INFINITY; band.len()];
                        }
                    }
                    band_size = band.len();
                    if let Some(t) = ta { au_cert += t.elapsed().as_nanos() as u64; }
                    // task-1 (block 2): prefetch every band member's payload row
                    // (first cache line; the row streams) BEFORE scoring, and
                    // measure the prefetch-issue vs score split.
                    let tp = Instant::now();
                    // GF_V V1: f16 rows are d*2 bytes (d=128 -> 256B = 2 x
                    // 128B lines aarch64 / 4 x 64B lines x86); the step
                    // scales so the same full-row coverage is prefetched.
                    for &id in &band {
                        let base = id as usize * d;
                        #[cfg(target_arch = "aarch64")]
                        unsafe {
                            let row: *const f32 = match payload_f16 {
                                Some(ref p16) => p16.as_ptr().add(base) as *const f32,
                                None => payload.as_ptr().add(base),
                            };
                            let step = if payload_f16.is_some() { 64 } else { 32 };
                            for o in (0..d).step_by(step) { prefetch_us(row.add(o)); }
                        }
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            let row: *const f32 = match payload_f16 {
                                Some(ref p16) => p16.as_ptr().add(base) as *const f32,
                                None => payload.as_ptr().add(base),
                            };
                            let step = if payload_f16.is_some() { 32 } else { 16 };
                            for o in (0..d).step_by(step) { prefetch_us(row.add(o)); }
                        }
                        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                        let _ = base;
                    }
                    let pf_el = tp.elapsed();
                    if audit { au_pf += pf_el.as_nanos() as u64; }
                    verify_pf_us.push(pf_el.as_secs_f64() * 1e6);
                    // exact re-rank inside the band, keep top-100 (same oath);
                    // verify = prefetch issue + exact-score loop (defect fix #4)
                    // governor (block 11): count BAND VIOLATIONS in the same
                    // exact-key pass (|exact - est| > eps_i) — zero extra dots.
                    let t1 = Instant::now();
                    let mut scored: Vec<(f32, u64)> = Vec::with_capacity(band.len());
                    if gov.on {
                        for (j, &id) in band.iter().enumerate() {
                            let ex = exact_key(id as usize, &queries[qi]);
                            if band_eps[j].is_finite() && (ex - band_est[j]).abs() > band_eps[j] {
                                gov.viol_band_sum += 1;
                            }
                            scored.push((ex, id));
                        }
                        gov.band_sum += band.len() as u64;
                        gov.cand_sum += keyed.len() as u64;
                        // SHADOW full-pool violation count (1/YP_GOV_SHADOW
                        // queries): the estimator-quality proxy. Instrumentation
                        // cost = D dot384 on shadow queries only (SCOUT-logged).
                        if gov.do_shadow() {
                            let ts = Instant::now();
                            for (j, &(k, id)) in keyed.iter().enumerate() {
                                let ex = exact_key(id as usize, &queries[qi]);
                                if cand_eps[j].is_finite() && (ex - k).abs() > cand_eps[j] {
                                    gov.viol_full_sum += 1;
                                }
                                gov.shadow_cand += 1;
                            }
                            gov.shadow_n += 1;
                            gov.shadow_ns_sum += ts.elapsed().as_nanos() as u64;
                        }
                    } else {
                        scored = band.into_iter()
                            .map(|id| (exact_key(id as usize, &queries[qi]), id)).collect();
                    }
                    scored.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
                    if audit { au_score += t1.elapsed().as_nanos() as u64; }
                    // GLASSFOOT G1 (gf_a): dual-basis recall — the walk is
                    // IDENTICAL regardless of K (K only shapes the metric),
                    // so score recall@10 from the same top-rk set when rk==100
                    // (top-10 is a prefix of top-100; when rk==10 the two
                    // bases coincide). The rk-basis `v` is bit-identical to
                    // the pre-gf behavior.
                    let ta = if audit { Some(Instant::now()) } else { None };
                    let top_rk: Vec<i64> = scored.into_iter().take(rk).map(|(_s, id)| id as i64).collect();
                    // V2-1: pooled membership set (cleared per query) replaces
                    // the two per-query HashSet allocs of the audit's 2.4us
                    // topk+recall line; the top-10 slice is scanned directly.
                    let n10 = 10.min(top_rk.len());
                    hits10 += gt[qi].iter().take(10)
                        .filter(|g| top_rk.iter().take(n10).any(|t| t == *g)).count();
                    if let Some(t) = ta { au_topk += t.elapsed().as_nanos() as u64; }
                    verify_us.push(pf_el.as_secs_f64() * 1e6 + t1.elapsed().as_secs_f64() * 1e6);
                    verified_pool.clear();
                    verified_pool.extend(top_rk.iter().copied());
                    &verified_pool
                } else {
                    band_size = 100;
                    // COUNCIL FIX 2026-10-16 (protocol audit, Claim 4): the oath
                    // requires EXACT re-scoring of the band — re-score cand-500 by
                    // exact L2, take top-100. (The old path took est-order top-100,
                    // which silently depressed every est-engine number vs pq_gate's
                    // exact-verified protocol.)
                    let t1 = Instant::now();
                    let mut scored: Vec<(f32, u64)> = res.into_iter()
                        .map(|(id, _k)| (exact_key(id as usize, &queries[qi]), id)).collect();
                    scored.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
                    // 2026-11-11 (gate-binary seat P2): the dual-basis hits10 was
                    // computed only on the band path — under YP_BAND=0 the recall@10
                    // line printed a phantom 0.0000. Same contract here.
                    let n10e = 10.min(scored.len());
                    hits10 += gt[qi].iter().take(10)
                        .filter(|g| scored.iter().take(n10e).any(|t| t.1 as i64 == **g)).count();
                    verified_pool.clear();
                    verified_pool.extend(scored.into_iter().take(rk).map(|(_s, id)| id as i64));
                    verify_us.push(t1.elapsed().as_secs_f64() * 1e6);
                    verify_pf_us.push(0.0); // non-band path: no separate prefetch phase (empty-vec fix 2026-10-17)
                    &verified_pool
                };
                let ta = if audit { Some(Instant::now()) } else { None };
                band_sizes.push(band_size);
                let hq = gt[qi].iter().take(rk).filter(|g| verified.contains(g)).count();
                hits += hq;
                if let Some(t) = ta { au_recall += t.elapsed().as_nanos() as u64; }
                #[cfg(feature = "autopsy")]
                if let (Some(apm), Some(tr)) = (ap.as_mut(), ap_trace.as_ref()) {
                    apm.replay(qi, tr, &gt[qi], verified, ef, &engine, qq);
                }
                // MOAT MX3 pass-1: dump the verified top-100 (answer set) for
                // the oracle's stop-safe computation. Rep 0 only (deterministic
                // walk: rep 1's answers are identical).
                if rep == 0 {
                    if let Some(f) = vtop_out.as_mut() {
                        use std::io::Write;
                        for id in verified.iter() {
                            writeln!(f, "{},{}", qi, id).unwrap();
                        }
                    }
                }
                let wall_us = t0.elapsed().as_secs_f64() * 1e6;
                if audit {
                    if qi == 0 && rep == 0 { au_wall_first = wall_us; }
                    else { au_wall += wall_us as u64; }
                }
                walk_us.push(wall_us);
                let cur_ef = if gov.on { gov.ef() } else { ef };
                if let Some(f) = csv_out.as_mut() {
                    use std::io::Write;
                    writeln!(f, "{},{},{},{}", cur_ef, qi, band_size, hq).unwrap();
                }
                if qi == 0 { eprintln!("[gate] band_size={} (YP_BAND={} YP_BAND_M={} anchor={})", band_size,
                    std::env::var("YP_BAND").unwrap_or_default(), band_m, band_anchor); }
                // governor (block 11): window-close control law every YP_GOV_WINDOW queries
                if gov.on && gov.q >= gov.window {
                    band_m = gov.close_window(band_m, &mut engine);
                }

            }
            recalls.push(hits as f64 / (nq * rk) as f64);
            recalls10.push(hits10 as f64 / (nq * 10) as f64);
        }
        let hops = pams::float_hnsw::HOPS.load(std::sync::atomic::Ordering::Relaxed) - hops0;
        let e_hops = pams::float_hnsw::EDGE_HOPS.load(std::sync::atomic::Ordering::Relaxed) - eh0;
        let pruned = pams::float_hnsw::PRUNED_EDGES.load(std::sync::atomic::Ordering::Relaxed) - pr0;
        let vskip = pams::rabitq::VSKIP_BLOCKS.load(std::sync::atomic::Ordering::Relaxed) - vs0;
        walk_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        verify_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        verify_pf_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        band_sizes.sort_unstable();
        let pct = |v: &[usize], p: f64| v[((v.len() - 1) as f64 * p) as usize];
        let pctf = |v: &[f64], p: f64| v[((v.len() - 1) as f64 * p) as usize];
        let med = walk_us[walk_us.len() / 2];
        let qps = 1e6 / med;
        // 2026-11-11 council guard (skeptic seat rec #1): timing lines are
        // self-marking TIMING-VOID when YP_COUNT_HOPS=1 — law 2804's carve
        // made machine-readable so no script can silently bank a diluted
        // absolute number again (parse bug + pollution episode 2026-11-10/11).
        let tv = if std::env::var("YP_COUNT_HOPS").map(|v| v == "1").unwrap_or(false)
            || std::env::var("YP_DUMP_RES").map(|v| v == "1").unwrap_or(false)
            || audit
        { " TIMING-VOID" } else { "" };
        eprintln!("[gate]{} ef={} recall={:.4} (reps {:?}) walk_p50={:.0}us -> {:.0} QPS M3 (~{:.0} Xeon-equiv) verify_p50={:.0}us (pf {:.0}us + score {:.0}us) verify_p99={:.0}us band_size p50={} p95={} p99={} hops={} edge_evals={} pruned={}",
            tv,
            ef, recalls[0], recalls, med, qps, qps / 2.4,
            verify_us[verify_us.len() / 2], pctf(&verify_pf_us, 0.50),
            verify_us[verify_us.len() / 2] - pctf(&verify_pf_us, 0.50),
            verify_us[(verify_us.len() as f64 * 0.99) as usize],
            pct(&band_sizes, 0.50), pct(&band_sizes, 0.95), pct(&band_sizes, 0.99),
            hops / reps as u64, e_hops / reps as u64, pruned / reps as u64);
        eprintln!("[gate] ef={} counters: pops={} edge_evals={} pruned={} vskip_blocks={}",
            ef, hops / reps as u64, e_hops / reps as u64, pruned / reps as u64, vskip / reps as u64);
        // GLASSFOOT G1 (gf_a): the @10 basis of the SAME walk (dual-basis
        // line — parsers must not confuse it with the primary recall line).
        eprintln!("[gate] ef={} recall@10(dual-basis same-walk)={:.4} (reps {:?})",
            ef, recalls10[0], recalls10);
        let e2e_qps = (nq * reps) as f64 / ef_t0.elapsed().as_secs_f64();
        eprintln!("[gate]{} ef={} END2END: qps={:.0} wall_s={:.2} (prep+walk+verify, nq*reps={})",
            tv, ef, e2e_qps, ef_t0.elapsed().as_secs_f64(), nq * reps);
        if audit {
            // FIXED-OVERHEAD AUDIT report (phase | per-query us). The qi=0,rep=0
            // query is EXCLUDED from all means (its search carries the one-time
            // lazy substrate load — see au_first line). The phase timers' own
            // cost (~20 Instant reads/query) lands in 'other'.
            let nqr = (nq * reps - 1).max(1) as f64;
            let us = |x: u64| x as f64 / nqr / 1000.0;
            let sum_ph = au_prep + au_search + au_keyed + au_cert + au_pf
                + au_score + au_topk + au_recall;
            let walk_mean = (walk_us.iter().sum::<f64>() - au_wall_first) / nqr;
            let e2e_mean = ef_t0.elapsed().as_secs_f64() * 1e6 / ((nq * reps) as f64);
            eprintln!("[audit] ef={} ONE-TIME (qi=0,rep=0): search={:.1}ms wall={:.1}ms \
                       -> amortized over nq*reps={}: {:.2}us/query (LAZY LOAD, not fixed overhead)",
                ef, au_first as f64 / 1e6, au_wall_first / 1e3, nq * reps,
                au_wall_first / (nq * reps) as f64);
            eprintln!("[audit] ef={} PHASE per-query means (us): prep={:.2} search={:.2} keyed={:.2} \
                       cert={:.2} pf={:.2} score={:.2} topk={:.2} recall={:.2} other={:.2} | \
                       wall_mean={:.2} wall_p50={:.0} wall_p90={:.0} wall_p99={:.0} | e2e_mean={:.2}",
                ef, us(au_prep), us(au_search), us(au_keyed), us(au_cert),
                us(au_pf), us(au_score), us(au_topk), us(au_recall),
                us(au_wall.saturating_sub(sum_ph)),
                walk_mean, med, pctf(&walk_us, 0.90), pctf(&walk_us, 0.99), e2e_mean);
            let sc2 = (
                pams::rabitq::sc_core::SC2_PROF_SUM_WALK.load(AuOrd::Relaxed) - sc2_0.0,
                pams::rabitq::sc_core::SC2_PROF_SUM_SKEL.load(AuOrd::Relaxed) - sc2_0.1,
                pams::rabitq::sc_core::SC2_PROF_SUM_STAGE.load(AuOrd::Relaxed) - sc2_0.2,
                pams::rabitq::sc_core::SC2_PROF_SUM_BLOCK.load(AuOrd::Relaxed) - sc2_0.3,
                pams::rabitq::sc_core::SC2_INT_POPS.load(AuOrd::Relaxed) - sc2_0.4);
            let wq = sc2.4 as f64 / nqr; // pops per query
            let ppq = |x: u64| x as f64 / nqr / 1000.0;
            eprintln!("[audit] ef={} WALK-INTERNAL per-query (us, {} pops/query): walk_loop={:.2} \
                       skel={:.2} stage={:.2} blocks={:.2} loop_other={:.2} | search_wrapper={:.2}",
                ef, wq, ppq(sc2.0), ppq(sc2.1), ppq(sc2.2), ppq(sc2.3),
                ppq(sc2.0.saturating_sub(sc2.1 + sc2.2 + sc2.3)),
                (us(au_search) - ppq(sc2.0)).max(0.0));
            eprintln!("[audit] ef={} TAIL: e2e_mean - wall_mean = {:.2}us (per-query loop overhead + \
                       cell fixed costs outside the t0 windows); wall_mean - wall_p50 = {:.2}us \
                       (intra-query tail, mostly long walks/verify p99)",
                ef, e2e_mean - walk_mean, walk_mean - med);
        }
    }
    #[cfg(feature = "autopsy")]
    if pams::rabitq::sb::armed() {
        eprintln!("[gate] SUNBIRD delivery replay: {}", pams::rabitq::sb::summary());
    }
    #[cfg(feature = "autopsy")]
    if let Some(apm) = ap.take() {
        apm.finish(&std::env::var("YP_GF_AUTOPSY_OUT").unwrap_or_else(|_| "/tmp/gf_x0_autopsy".into()), &engine, n);
    }
    #[cfg(feature = "yp_burn")]
    {
        pams::burn::stop();
        // SAFETY (burn_map contract): join BEFORE `engine` drops.
        for h in burners {
            let _ = h.join();
        }
    }
    #[cfg(feature = "prof")]
    if pams::rabitq::prof::enabled() {
        eprintln!("{}", pams::rabitq::prof::report());
    }
    // LEADERS-REPLICA R1: admission-prefetch counters (zero when YP_PF_PO=0).
    {
        use std::sync::atomic::Ordering::Relaxed;
        let (recs, lines) = (pams::rabitq::PF_RECORDS.load(Relaxed),
            pams::rabitq::PF_LINES.load(Relaxed));
        if recs > 0 || std::env::var("YP_REPLICA").is_ok() {
            eprintln!("[gate] replica r1: pf_records={} pf_lines={} (per rep-set, not per rep)",
                recs, lines);
        }
    }
    // MOAT MX1b: certificate counters (zero when YP_EARLY_STOP unset).
    {
        use std::sync::atomic::Ordering::Relaxed;
        let (stops, checks, cns, sentries) = (
            pams::rabitq::estop::STOPS.load(Relaxed),
            pams::rabitq::estop::CHECKS.load(Relaxed),
            pams::rabitq::estop::CHECK_NS.load(Relaxed),
            pams::rabitq::estop::SCAN_ENTRIES.load(Relaxed));
        if checks > 0 || std::env::var("YP_EARLY_STOP").is_ok() {
            eprintln!("[gate] mx1b cert: stops={} checks={} mean_check_ns={} mean_frontier_at_check={:.0} check_ns_total={}",
                stops, checks,
                if checks > 0 { cns / checks } else { 0 },
                if checks > 0 { sentries as f64 / checks as f64 } else { 0.0 }, cns);
        }
    }
    // MOAT MX3 (block 28): live rule-stop counter (zero when YP_MX3_STOP unset).
    #[cfg(feature = "prof")]
    {
        use std::sync::atomic::Ordering::Relaxed;
        let stops = pams::rabitq::mx3::stop::STOPS.load(Relaxed);
        if stops > 0 || std::env::var("YP_MX3_STOP").is_ok() {
            eprintln!("[gate] mx3 rule-stop: stops={} (queries stopped early by the statistical rule)", stops);
        }
    }
    eprintln!("=== RQ GATE DONE ===");
}

// ---------------- GF_LG L2: the syndrome-atlas geometric certificate --------
// (protocol gf-lg-v2; pre-reg LOCKED ~/yp_ann/MEASUREMENT_LEDGER.md ~14:5x
// 2026-10-26). Armed by YP_L2_CERT=1 (default OFF = every site above runs
// verbatim, bit-identical). SOUND BY CONSTRUCTION: the band is RE-KEYED with
// the lattice estimator keys k'_i = x2_i - 2*nr_i*nr_q*<recon_i, q''>, and
// candidates are certified with eps_i = 2*nr_i*nr_q*|res_i|*|q''| where
// |res_i| is the EXACT per-vector quantization residual (atlas census file,
// non-sampled) and q'' = sigma.(P q_hat) with |q''| exact per query. Then
// |exact_key_i - k'_i| = 2*nr_i*nr_q*|<res_i, q''>| <= eps_i by
// Cauchy-Schwarz. The walk/routing stays on the champion bq8 keys (the
// graph is bq8-geometry-consistent); only band membership changes. The
// final exact-f32 verify is untouched. DISCLOSED: the register's literal
// "min(theory_rv, lattice_exact) on the champion keys" is unsound (the
// lattice residual does not bound the bq8 estimator error — different
// quantizer); this re-keyed arm is the sound realization of the intent.
struct L2Cert {
    c: Vec<u16>,       // n*6 coset indices (5 Golay + 1 E8), gf_lg pack
    z: Vec<i8>,        // n*128 z codes (lossless storage; clamped to width w)
    cbits: Vec<[u8; 24]>, // per Golay coset: code symbol per dim (canonical map)
    h8bits: Vec<[u8; 8]>, // per E8 coset: code symbol per dim
    resn: Vec<f32>,    // n exact per-vector residual norms (clamped width w)
    sigma: Vec<f32>,   // d per-dim whitening scales
    kg: f32,           // s/sqrt(8) Golay block scale
    ke: f32,           // s/2 E8 block scale
    lo: i8,
    hi: i8,
}

struct L2Query<'a> {
    qpp: Vec<f32>,     // q'' = sigma . (P q_hat), d
    qn2: f32,          // |q''|
    nr_q: f32,         // ||q_raw|| (the key-unit factor)
    _m: std::marker::PhantomData<&'a ()>,
}

impl L2Cert {
    fn load(n: usize) -> Self {
        let need = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("YP_L2_CERT=1 requires {k}"));
        let cb = std::fs::read(need("YP_L2_C")).expect("YP_L2_C read");
        assert_eq!(cb.len(), n * 12, "YP_L2_C must be n*12 bytes (n*6 u16), got {}", cb.len());
        let c: Vec<u16> = cb.chunks_exact(2).map(|x| u16::from_le_bytes(x.try_into().unwrap())).collect();
        let zb = std::fs::read(need("YP_L2_Z")).expect("YP_L2_Z read");
        assert_eq!(zb.len(), n * 128, "YP_L2_Z must be n*128 i8, got {}", zb.len());
        let z: Vec<i8> = zb.iter().map(|&b| b as i8).collect();
        let sigma = read_f32(&need("YP_L2_SIGMA"));
        let d = sigma.len();
        let resn = read_f32(&need("YP_L2_RES"));
        assert_eq!(resn.len(), n, "YP_L2_RES must be n-length f32, got {}", resn.len());
        let s: f32 = need("YP_L2_SCALE").parse().expect("YP_L2_SCALE f32");
        let w: i32 = std::env::var("YP_L2_W").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
        let (lo, hi) = if w >= 8 { (-128i32, 127i32) } else { let h = 1i32 << (w - 1); (-h, h - 1) };
        let gset = gf_lg::GolaySet::new();
        let mut cbits = vec![[0u8; 24]; 4096];
        for (ci, &w32) in gset.words.iter().enumerate() {
            for i in 0..24 {
                cbits[ci][i] = gf_lg::golay_code_bit(w32, i) as u8;
            }
        }
        let h8 = gf_lg::h8_words();
        let mut h8bits = vec![[0u8; 8]; 16];
        for (ci, &w16) in h8.iter().enumerate() {
            for i in 0..8 {
                h8bits[ci][i] = ((w16 >> i) & 1) as u8;
            }
        }
        eprintln!("[gate] GF_LG L2 armed: scale={} width={} (clamp [{},{}]), sigma d={}, res fnv-checked at load",
            s, w, lo, hi, d);
        Self { c, z, cbits, h8bits, resn, sigma,
               kg: s / 2.8284271247461903f32, ke: s / 2.0, lo: lo as i8, hi: hi as i8 }
    }

    fn query_prep(&self, qq: &pams::rabitq::RqQuery, d: usize) -> L2Query<'static> {
        assert!(qq.qp.len() >= d, "L2: qp short");
        let mut qpp = vec![0f32; d];
        let mut n2 = 0f32;
        for i in 0..d {
            let v = self.sigma[i] * qq.qp[i];
            qpp[i] = v;
            n2 += v * v;
        }
        L2Query { qpp, qn2: n2.sqrt(), nr_q: qq.nr_q, _m: std::marker::PhantomData }
    }

    /// lattice estimator key: k'_i = x2_i - 2*nr_i*nr_q*<recon_i, q''>
    #[inline]
    fn lat_cos(&self, i: usize, qpp: &[f32]) -> f32 {
        let crow = &self.c[i * 6..i * 6 + 6];
        let zrow = &self.z[i * 128..i * 128 + 128];
        let mut dot = 0f32;
        for b in 0..5 {
            let cb = &self.cbits[crow[b] as usize];
            let mut s = 0f32;
            for j in 0..24 {
                let zc = zrow[b * 24 + j].clamp(self.lo, self.hi);
                s += (cb[j] as f32 + 2.0 * zc as f32) * qpp[b * 24 + j];
            }
            dot += self.kg * s;
        }
        let hb = &self.h8bits[crow[5] as usize];
        let mut s = 0f32;
        for j in 0..8 {
            let zc = zrow[120 + j].clamp(self.lo, self.hi);
            s += (hb[j] as f32 + 2.0 * zc as f32) * qpp[120 + j];
        }
        dot += self.ke * s;
        dot
    }

    fn rekey(&self, res: &[(u64, f32)], q: &L2Query, nr: &[f32], x2: &[f32], _d: usize) -> Vec<(f32, u64)> {
        res.iter().map(|&(id, _k)| {
            let i = id as usize;
            let cos = self.lat_cos(i, &q.qpp);
            (x2[i] - 2.0 * nr[i] * q.nr_q * cos, id)
        }).collect()
    }

    /// exact geometric certificate: 2*nr_i*nr_q*|res_i|*|q''|
    #[inline]
    fn eps(&self, i: usize, nr: &[f32], nr_q: f32, q: &L2Query) -> f32 {
        2.0 * nr[i] * nr_q * self.resn[i] * q.qn2
    }
}
