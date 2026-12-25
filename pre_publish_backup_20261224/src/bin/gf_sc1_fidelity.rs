// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer
//
// gf_sc1_fidelity.rs — TRACK A SC1: the A1.1 int-arithmetic estimator probe
// (SUNBIRD-CORE; design memo session-log agent-4plxutn4 2026-10-24, banked
// DESIGN_SUNBIRD_CORE_20261024.md §A1.1). ANALYSIS + MICRO-BENCH ONLY — the
// walk is NOT switched (int keys land in SC2; this bin touches no walk code).
//
// THE INT ESTIMATOR (the council's algebra, implemented fresh):
//   Levels to int (once per index):  L[c] = round(lv[c] * 2^s), s = 8
//     -> L = {-34,-10,10,34} for the SIFT level file (VERIFIED at prep).
//   Query to int (once per query):   qp_q[j] = round(qp[j] * 2^P), ONE global
//     P per query (NOT per group — this is what makes the whole dot a single
//     fixed-point sum; the current per-group rescale is deleted).
//   P selection (design formula): largest p s.t. 2^(p-1)*||qp||_1 <= d*max|L|/2
//     (balance the two error terms), AND the i16 table-fit guard
//     2*max|L|*max|qp_q| <= i16::MAX (the pair-table entries must fit i16).
//   Pair tables (per query, same LAYOUT class as RqPrep's hi01/lo01 tables):
//     T01[g][(ci<<2)|cj] = L[ci]*qp_q[4g+0] + L[cj]*qp_q[4g+1]   (i16)
//     T23[g][(ci<<2)|cj] = L[ci]*qp_q[4g+2] + L[cj]*qp_q[4g+3]   (i16)
//     dot_int(row) = sum_g (T01[g][row[g]>>4] + T23[g][row[g]&15])  — exact int.
//   NO per-group f32 scales, NO sum_mn epilogue (the f32 tail is deleted).
//
// ERROR BUDGET (deterministic, per (query,row), exactly computable):
//   |dot_int - 2^(s+P) * dot_lv| <= E_dot
//   E_dot = (sum_j |L[c_j]|)/2  +  2^(P-1) * ||qp||_1
//   (first term = the level-rounding side, per row; second = the query-
//   rounding side). VERIFIED empirically here against a f64 exact level dot.
//
// PRE-REG GATES (design §A1.1, locked before running):
//   G1 pearson(dot_int/2^(s+P) vs the WALK's f32 kernel dot) >= 0.92 over the
//     design's nq target (this file has nq=10000 — disclosed; sample 2048
//     nodes/query stratified -> ~20.5M (query,node) dots).
//   G2 R^2 LOSS vs the incumbent: R2(kernel_f32 vs exact-lv) - R2(int vs
//     exact-lv) <= 0.01 (the int path may not lose more than 1% of the
//     estimator's explanatory power vs the true level dot).
//   G3 SOUNDNESS: max observed |dot_int - 2^(s+P)*dot_lv| <= E_dot (hard
//     bound, no sigma) with margin reported.
//   CONTEXT (not gates): pearson(int vs exact-lv) — the int path's intrinsic
//     fidelity; pearson(kernel vs exact-lv) — the incumbent 12-bit table
//     quantization context (banked incumbent pearson 0.9293 SIFT class).
// MICRO-BENCH (SC1 deliverable): ns/eval of (a) the walk's current f32 gather
//   path (rq2_gather8s, our own kernel, chunk-of-8 over the packed rows) vs
//   (b) the scalar int dot vs (c) int dot + the per-row abs-prefix pass the
//   error budget needs. M3 SCOUT (Xeon=M3/2.4); the x86 leg is the droplet
//   (cross-arch law: the AVX2 int kernel is SC2 — this bin is arch-neutral
//   scalar + the existing cross-arch gather).
// SILICON: M3 Pro* SCOUT grade; ns numbers are timing-only, fidelity numbers
//   are machine-independent.

use std::time::Instant;

const S_BITS: i32 = 8; // fixed-point level scale 2^s (design A1.1)

fn read_f32(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).expect(path);
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Pearson correlation over pooled samples (single pass, f64 accumulators).
fn pearson(x: &[f32], y: &[f32]) -> f64 {
    let n = x.len() as f64;
    let (mut sx, mut sy) = (0f64, 0f64);
    for i in 0..x.len() { sx += x[i] as f64; sy += y[i] as f64; }
    let (mx, my) = (sx / n, sy / n);
    let (mut sxx, mut syy, mut sxy) = (0f64, 0f64, 0f64);
    for i in 0..x.len() {
        let dx = x[i] as f64 - mx;
        let dy = y[i] as f64 - my;
        sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
    }
    sxy / (sxx * syy).sqrt()
}

/// R^2 of y~x: 1 - SS_res/SS_tot (pooled, f64).
fn r2(fit: &[f32], truth: &[f32]) -> f64 {
    let n = truth.len() as f64;
    let mt = truth.iter().map(|&v| v as f64).sum::<f64>() / n;
    let mut ss_res = 0f64;
    let mut ss_tot = 0f64;
    for i in 0..truth.len() {
        let d = truth[i] as f64 - fit[i] as f64;
        ss_res += d * d;
        let t = truth[i] as f64 - mt;
        ss_tot += t * t;
    }
    1.0 - ss_res / ss_tot
}

fn main() {
    eprintln!("[gate] PROTOCOL=gf-sc1-v1 (A1.1 int-estimator probe, analysis+micro-bench only) argv={:?}",
        std::env::args().collect::<Vec<_>>());
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 7 {
        eprintln!("usage: {} <codes.u8> <sv.f32> <norm.f32> <P.f32> <levels.f32> <rv.f32> [nq] [sample_per_q]", a[0]);
        std::process::exit(2);
    }
    let codes = std::fs::read(&a[1]).expect("codes");
    let sv = read_f32(&a[2]);
    let nr = read_f32(&a[3]);
    let p_mat = read_f32(&a[4]);
    let lvFull = read_f32(&a[5]);
    assert!(lvFull.len() == 4, "SC1 is 2-bit (4 levels)");
    let rv = read_f32(&a[6]);
    let (m, d) = pams::rabitq::infer_m_d(p_mat.len());
    assert!(m == 1, "SC1 probe: single rotation (m==1)");
    let n = nr.len();
    assert!(codes.len() == n * d / 4, "2-bit codes must be [N, d/4]");
    eprintln!("[gate] NATIVEd: d={d} n={n} row_bytes={}", d / 4);

    // queries: reuse the gate's gt sidecar convention is NOT applicable here
    // (no gt argv) — argv[7] is the queries file, argv[8] optional nq.
    let qbytes = std::fs::read(&a[7]).expect("queries.f32");
    assert!(qbytes.len() % (d * 4) == 0, "queries file not d-aligned");
    let nq_all = qbytes.len() / (d * 4);
    let nq: usize = a.get(8).and_then(|s| s.parse().ok()).unwrap_or(nq_all).min(nq_all);
    let sample: usize = a.get(9).and_then(|s| s.parse().ok()).unwrap_or(2048);
    eprintln!("[gate] nq={} (file has {}) sample_per_q={} -> ~{}M dots", nq, nq_all, sample,
        nq as u64 * sample as u64 / 1_000_000);

    let engine = pams::rabitq::Rabitq::from_files_2bit(&codes, &sv, &nr, &p_mat, lvFull.clone(), &rv);
    let groups = d / 4;

    // Constant per-index int levels (design: L = round(lv * 2^s)).
    let mut lint = [0i32; 4];
    for c in 0..4 { lint[c] = (lvFull[c] as f64 * (1i64 << S_BITS) as f64).round() as i32; }
    let abs_l: [i32; 4] = [lint[0].abs(), lint[1].abs(), lint[2].abs(), lint[3].abs()];
    let max_abs_l = *abs_l.iter().max().unwrap();
    eprintln!("[gate] L(s={})={:?} max|L|={} (design expects [-34,-10,10,34])", S_BITS, lint, max_abs_l);
    let row_b = d / 4;

    // Pooled sample buffers (f32 to keep RAM sane: ~20M x 3 x 4B = 240MB —
    // acceptable; buffers reused across queries to bound peak).
    let total = nq * sample;
    let mut v_int = Vec::<f32>::with_capacity(total);
    let mut v_ker = Vec::<f32>::with_capacity(total);
    let mut v_lv = Vec::<f32>::with_capacity(total);

    // Error-budget soundness tracking.
    let mut budget_viol = 0u64;
    let mut budget_worst = 0f64; // max observed |err| / E_dot ratio

    // Per-query P stats.
    let mut p_min = i32::MAX; let mut p_max = i32::MIN; let mut p_sum = 0u64;
    let mut l1_min = f64::INFINITY; let mut l1_max = 0f64;

    let mut t_prep_us = 0f64;
    for qi in 0..nq {
        let q: Vec<f32> = qbytes[qi * d * 4..(qi + 1) * d * 4]
            .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let t0 = Instant::now();
        let qq = engine.prep(&q);
        let prep = qq.prep2().expect("2-bit prep");
        let qp = &qq.qp[..d];

        // ---- int query prep (the A1.1 algebra) ----
        let l1: f64 = qp.iter().map(|&v| v as f64).sum();
        let l1_abs: f64 = qp.iter().map(|&v| (v as f64).abs()).sum();
        let max_qp = qp.iter().map(|&v| v.abs()).fold(0f32, f32::max) as f64;
        // P: largest p s.t. 2^(p-1)*||qp||_1 <= d*max|L|/2 AND i16 table fit.
        let mut psel: i32 = 1;
        for p in 1..=12i32 {
            let term_q = (1u64 << (p - 1).max(0)) as f64 * l1_abs;
            let bal_ok = term_q <= d as f64 * max_abs_l as f64 / 2.0;
            let qpq_max = (max_qp * (1u64 << p) as f64 + 0.5).ceil();
            let fit_ok = 2.0 * max_abs_l as f64 * qpq_max <= i16::MAX as f64;
            if bal_ok && fit_ok { psel = p; } else { break; }
        }
        let scale = (1i64 << psel) as f64;
        let mut qpq = vec![0i32; d];
        for j in 0..d { qpq[j] = (qp[j] as f64 * scale).round() as i32; }
        // Pair tables (i16), the RqPrep layout class but exact ints.
        let mut t01 = vec![0i16; groups * 16];
        let mut t23 = vec![0i16; groups * 16];
        for g in 0..groups {
            for ci in 0..4 {
                for cj in 0..4 {
                    let a01 = lint[ci] * qpq[4 * g] + lint[cj] * qpq[4 * g + 1];
                    let a23 = lint[ci] * qpq[4 * g + 2] + lint[cj] * qpq[4 * g + 3];
                    assert!(a01.abs() <= i16::MAX as i32 && a23.abs() <= i16::MAX as i32,
                        "pair table overflow at P={}", psel);
                    t01[g * 16 + (ci << 2) + cj] = a01 as i16;
                    t23[g * 16 + (ci << 2) + cj] = a23 as i16;
                }
            }
        }
        t_prep_us += t0.elapsed().as_secs_f64() * 1e6;
        p_min = p_min.min(psel); p_max = p_max.max(psel); p_sum += psel as u64;
        l1_min = l1_min.min(l1_abs); l1_max = l1_max.max(l1_abs);
        let e_dot_row_const = (1u64 << (psel - 1).max(0)) as f64 * l1_abs; // query-rounding side

        // ---- per-query fidelity over a stratified node sample ----
        let step = (n / sample).max(1);
        let off = (qi * 2654435761usize) % step;
        let mut ids8 = [0u32; 8];
        let mut d8 = [0f32; 8];
        let mut si = 0usize;
        while si < sample {
            let cnt = (sample - si).min(8);
            for j in 0..cnt {
                ids8[j] = ((off + (si + j) * step) % n) as u32;
            }
            for j in cnt..8 { ids8[j] = 0; } // pad = doc 0, discarded (kernel class)
            // (a) the walk's current f32 kernel dot (rq2_gather8s, our body).
            unsafe {
                pams::rabitq::rq2_gather8s(&prep.tables[..groups * 64], &prep.scales[..groups],
                    prep.sum_mn, &codes, &ids8, &mut d8, groups, row_b)
            };
            for j in 0..cnt {
                let id = ids8[j] as usize;
                let row = &codes[id * row_b..id * row_b + row_b];
                // (b) the int dot (+ the per-row abs prefix the budget needs).
                let mut di = 0i64;
                let mut absum = 0i64;
                for g in 0..groups {
                    let b = row[g] as usize;
                    di += t01[g * 16 + (b >> 4)] as i64 + t23[g * 16 + (b & 15)] as i64;
                    absum += (abs_l[(b >> 6) & 3] + abs_l[(b >> 4) & 3]
                        + abs_l[(b >> 2) & 3] + abs_l[b & 3]) as i64;
                }
                // (c) the f64 exact level dot with the FLOAT levels (the
                // analytic dot_true of the design's budget; using the int
                // levels here would cancel the level-rounding term and make
                // the soundness check vacuous).
                let mut dlv = 0f64;
                for g in 0..groups {
                    let b = row[g];
                    dlv += lvFull[(b >> 6) as usize & 3] as f64 * qp[4 * g] as f64
                        + lvFull[(b >> 4) as usize & 3] as f64 * qp[4 * g + 1] as f64
                        + lvFull[(b >> 2) as usize & 3] as f64 * qp[4 * g + 2] as f64
                        + lvFull[b as usize & 3] as f64 * qp[4 * g + 3] as f64;
                }
                let truth = dlv;
                v_int.push(di as f32 / ((1i64 << S_BITS) as f64 * scale) as f32);
                v_ker.push(d8[j]);
                v_lv.push(truth as f32);
                // Soundness: |dot_int - 2^(s+P) dot_lv| <= E_dot (design
                // budget; both terms live — level rounding + query rounding).
                let e_dot = absum as f64 / 2.0 + e_dot_row_const;
                let err = (di as f64 - (1i64 << S_BITS) as f64 * scale * dlv).abs();
                let ratio = err / e_dot;
                if ratio > 1.0 { budget_viol += 1; }
                if ratio > budget_worst { budget_worst = ratio; }
            }
            si += cnt;
        }
    }
    eprintln!("[gate] fidelity sample complete: {} dots, int-prep total {:.0}us ({:.1}us/query)",
        v_int.len(), t_prep_us, t_prep_us / nq as f64);
    eprintln!("[gate] P selection: min={} mean={:.2} max={} | ||qp||_1 in [{:.3},{:.3}] (d*max|L|/2={})",
        p_min, p_sum as f64 / nq as f64, p_max, l1_min, l1_max, d as f64 * max_abs_l as f64 / 2.0);

    // ---- GATES ----
    let r_int_lv = pearson(&v_int, &v_lv);
    let r_ker_lv = pearson(&v_ker, &v_lv);
    let r_int_ker = pearson(&v_int, &v_ker);
    // R^2 PER QUERY (pooled R^2 across queries is meaningless — each query's
    // dots cluster around a query-specific mean; pooled SS_tot around the
    // global mean gives negative R^2). Pool the per-query SS terms instead:
    // R^2 = 1 - sum_q SS_res_q / sum_q SS_tot_q.
    let mut sres_int = 0f64; let mut sres_ker = 0f64; let mut stot = 0f64;
    for qi in 0..nq {
        let sl = &v_lv[qi * sample..(qi + 1) * sample];
        let il = &v_int[qi * sample..(qi + 1) * sample];
        let kl = &v_ker[qi * sample..(qi + 1) * sample];
        let mq = sl.iter().map(|&v| v as f64).sum::<f64>() / sample as f64;
        for i in 0..sample {
            stot += (sl[i] as f64 - mq) * (sl[i] as f64 - mq);
            let di = sl[i] as f64 - il[i] as f64;
            let dk = sl[i] as f64 - kl[i] as f64;
            sres_int += di * di;
            sres_ker += dk * dk;
        }
    }
    let r2_int_lv = 1.0 - sres_int / stot;
    let r2_ker_lv = 1.0 - sres_ker / stot;
    let r2_loss = r2_ker_lv - r2_int_lv;
    let _ = r2; // (pooled helper kept for reference runs)
    println!("[sc1] pearson(int, exact-lv)   = {:.6}", r_int_lv);
    println!("[sc1] pearson(kernel, exact-lv)= {:.6}  (incumbent 12-bit table quantization context)", r_ker_lv);
    println!("[sc1] pearson(int, kernel)     = {:.6}  (the walk-relevant fidelity)", r_int_ker);
    println!("[sc1] R2(int vs exact-lv)      = {:.8}", r2_int_lv);
    println!("[sc1] R2(kernel vs exact-lv)   = {:.8}", r2_ker_lv);
    println!("[sc1] R2 LOSS (kernel - int)   = {:.8}  (gate: <= 0.01)", r2_loss);
    println!("[sc1] error budget: violations={}/{} worst|err|/E_dot={:.4} (gate: 0 violations, <= 1.0)",
        budget_viol, v_int.len(), budget_worst);
    let g1 = r_int_ker >= 0.92;
    let g2 = r2_loss <= 0.01;
    let g3 = budget_viol == 0;
    println!("[sc1] G1 pearson(int,kernel)>=0.92 : {} ({:.4})", if g1 { "PASS" } else { "FAIL" }, r_int_ker);
    println!("[sc1] G2 R2-loss<=0.01             : {} ({:.6})", if g2 { "PASS" } else { "FAIL" }, r2_loss);
    println!("[sc1] G3 budget soundness          : {} (worst ratio {:.4})", if g3 { "PASS" } else { "FAIL" }, budget_worst);
    println!("[sc1] CONTEXT pearson(int,exact-lv)={:.6} (intrinsic int fidelity; the mission's \
              0.99 bar applies to this axis if to any)", r_int_lv);

    // ---- MICRO-BENCH: ns/eval, f32 gather vs int scalar (vs int+abs) ----
    // One deterministic id stream (LCG), both paths timed interleaved, 3 reps.
    let evals: usize = std::env::var("YP_SC1_EVALS").ok().and_then(|v| v.parse().ok())
        .unwrap_or(4_000_000);
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut next_id = move || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 33) as usize % n };
    let reps = 3;
    let mut t_ker = vec![f64::INFINITY; reps];
    let mut t_f32s = vec![f64::INFINITY; reps];
    let mut t_int = vec![f64::INFINITY; reps];
    let mut t_intabs = vec![f64::INFINITY; reps];
    // representative query prep for both table sets
    let q0: Vec<f32> = qbytes[0..d * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let qq = engine.prep(&q0);
    let prep = qq.prep2().unwrap();
    let qp = &qq.qp[..d];
    let scale0 = 256.0f64;
    let mut qpq0 = vec![0i32; d];
    for j in 0..d { qpq0[j] = (qp[j] as f64 * scale0).round() as i32; }
    let mut t01 = vec![0i16; groups * 16];
    let mut t23 = vec![0i16; groups * 16];
    for g in 0..groups {
        for ci in 0..4 { for cj in 0..4 {
            t01[g * 16 + (ci << 2) + cj] = (lint[ci] * qpq0[4 * g] + lint[cj] * qpq0[4 * g + 1]) as i16;
            t23[g * 16 + (ci << 2) + cj] = (lint[ci] * qpq0[4 * g + 2] + lint[cj] * qpq0[4 * g + 3]) as i16;
        }}
    }
    for rep in 0..reps {
        let mut acc = 0u64;
        // (a) f32 kernel: chunk-of-8 gather (the current walk path).
        let t = Instant::now();
        let mut ids8 = [0u32; 8];
        let mut d8 = [0f32; 8];
        let mut done = 0usize;
        while done < evals {
            let cnt = (evals - done).min(8);
            for j in 0..cnt { ids8[j] = next_id() as u32; }
            for j in cnt..8 { ids8[j] = 0; }
            unsafe { pams::rabitq::rq2_gather8s(&prep.tables[..groups * 64], &prep.scales[..groups],
                prep.sum_mn, &codes, &ids8, &mut d8, groups, row_b) };
            for j in 0..cnt { acc += d8[j].to_bits() as u64; }
            done += cnt;
        }
        t_ker[rep] = t.elapsed().as_secs_f64() * 1e9 / evals as f64;
        std::hint::black_box(acc);
        // (a2) scalar f32 dequant dot (the pre-SIMD baseline, same chunk-8
        // shape) — the honest scalar-vs-scalar class for the int path.
        let t = Instant::now();
        let mut acc = 0u64;
        let mut done = 0usize;
        while done < evals {
            let cnt = (evals - done).min(8);
            for j in 0..cnt { ids8[j] = next_id() as u32; }
            for j in cnt..8 { ids8[j] = 0; }
            pams::rabitq::rq2_gather8s_scalar(&prep.tables[..groups * 64], &prep.scales[..groups],
                prep.sum_mn, &codes, &ids8, &mut d8, groups, row_b);
            for j in 0..cnt { acc += d8[j].to_bits() as u64; }
            done += cnt;
        }
        t_f32s[rep] = t.elapsed().as_secs_f64() * 1e9 / evals as f64;
        std::hint::black_box(acc);
        // (b) scalar int dot.
        let t = Instant::now();
        let mut acc = 0u64;
        let mut done = 0usize;
        while done < evals {
            let id = next_id();
            let row = &codes[id * row_b..id * row_b + row_b];
            let mut di = 0i64;
            for g in 0..groups {
                let b = row[g] as usize;
                di += t01[g * 16 + (b >> 4)] as i64 + t23[g * 16 + (b & 15)] as i64;
            }
            acc += di as u64;
            done += 1;
        }
        t_int[rep] = t.elapsed().as_secs_f64() * 1e9 / evals as f64;
        std::hint::black_box(acc);
        // (c) scalar int dot + the abs prefix (the error-budget pass).
        let t = Instant::now();
        let mut acc = 0u64;
        let mut done = 0usize;
        while done < evals {
            let id = next_id();
            let row = &codes[id * row_b..id * row_b + row_b];
            let mut di = 0i64;
            let mut absum = 0i64;
            for g in 0..groups {
                let b = row[g] as usize;
                di += t01[g * 16 + (b >> 4)] as i64 + t23[g * 16 + (b & 15)] as i64;
                absum += (abs_l[(b >> 6) & 3] + abs_l[(b >> 4) & 3] + abs_l[(b >> 2) & 3] + abs_l[b & 3]) as i64;
            }
            acc += (di + absum) as u64;
            done += 1;
        }
        t_intabs[rep] = t.elapsed().as_secs_f64() * 1e9 / evals as f64;
        std::hint::black_box(acc);
    }
    let best = |v: &Vec<f64>| v.iter().cloned().fold(f64::INFINITY, f64::min);
    let mean = |v: &Vec<f64>| v.iter().sum::<f64>() / v.len() as f64;
    println!("[sc1] MICRO-BENCH ({} evals x {} reps, M3 SCOUT*, Xeon=M3/2.4):", evals, reps);
    println!("[sc1]   f32 gather8s (NEON/AVX2): best {:.1} ns/eval  mean {:.1}", best(&t_ker), mean(&t_ker));
    println!("[sc1]   f32 scalar dequant      : best {:.1} ns/eval  mean {:.1}", best(&t_f32s), mean(&t_f32s));
    println!("[sc1]   int dot (scalar)  : best {:.1} ns/eval  mean {:.1}", best(&t_int), mean(&t_int));
    println!("[sc1]   int dot + abs    : best {:.1} ns/eval  mean {:.1}", best(&t_intabs), mean(&t_intabs));
    println!("[sc1] GATES {} {} {}",
        if g1 { "G1:PASS" } else { "G1:FAIL" },
        if g2 { "G2:PASS" } else { "G2:FAIL" },
        if g3 { "G3:PASS" } else { "G3:FAIL" });
    eprintln!("=== SC1 PROBE DONE ===");
}
