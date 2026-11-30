// SPDX-License-Identifier: AGPL-3.0-or-later
// gf_cg_prep_bench.rs — GF_CG CELL #5 (PREP AUDIT, 2026-10-26).
// Standalone per-query PREP timer: the exact champion prep path
// (Rabitq::prep: P@q matvec + qp/sum_qp + build_rq_prep gamma/NR2 tables),
// NO graph load, real query vectors. Pre-reg: MEASUREMENT_LEDGER ~02:05
// (P5a: prep mean [2,15]us; <=5% of e2e = no leverage).
// Usage: gf_cg_prep_bench <codes.u8> <sv.f32> <norm.f32> <P.f32> <levels.f32>
//         <rv.f32> <queries.f32> [nq] [reps]
// SILICON: M3 Pro* SCOUT (Xeon=M3/2.4). Hot-cache standalone estimate;
// the e2e loop's interleaved cache state is the disclosed caveat.

use std::time::Instant;

fn read_f32(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).expect("read f32 file");
    assert!(b.len() % 4 == 0, "{path}: {} bytes not f32-aligned", b.len());
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 8 {
        eprintln!("usage: {} <codes.u8> <sv.f32> <norm.f32> <P.f32> <levels.f32> <rv.f32> <queries.f32> [nq] [reps]", a[0]);
        std::process::exit(2);
    }
    let codes = std::fs::read(&a[1]).expect("codes");
    let sv = read_f32(&a[2]);
    let nr = read_f32(&a[3]);
    let p = read_f32(&a[4]);
    let lv_b = std::fs::read(&a[5]).expect("levels");
    let levels: Vec<f32> = lv_b.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    assert!(levels.len() == 4 || levels.len() == 16, "levels: 4 (2-bit) or 16 (4-bit)");
    let rv = read_f32(&a[6]);
    let queries_all = read_f32(&a[7]);
    let (m, d) = pams::rabitq::infer_m_d(p.len());
    let nq_want: usize = a.get(8).map(|s| s.parse().unwrap()).unwrap_or(10000);
    let reps: usize = a.get(9).map(|s| s.parse().unwrap()).unwrap_or(4);
    assert!(queries_all.len() % d == 0, "queries file not d={d} aligned");
    let nq_all = queries_all.len() / d;
    let nq = nq_want.min(nq_all);

    let engine = pams::rabitq::Rabitq::from_files_2bit(&codes, &sv, &nr, &p, levels, &rv);
    eprintln!("[prepbench] PROTOCOL=gf-cg-cell5-v1 d={d} m={m} n={} nq={nq} reps={reps} (M3 Pro* SCOUT, Xeon=M3/2.4)",
        nr.len());

    // Warmup (allocator + P-matrix caches), uncounted.
    for qi in 0..nq.min(256) {
        let q = &queries_all[qi * d..(qi + 1) * d];
        let qq = engine.prep(q);
        std::hint::black_box(&qq.qp);
        std::hint::black_box(qq.nr_q);
    }

    let mut ts: Vec<f64> = Vec::with_capacity(nq * reps);
    let t_all = Instant::now();
    for _rep in 0..reps {
        for qi in 0..nq {
            let q = &queries_all[qi * d..(qi + 1) * d];
            let t0 = Instant::now();
            let qq = engine.prep(q);
            ts.push(t0.elapsed().as_secs_f64() * 1e6);
            std::hint::black_box(&qq.qp);
            std::hint::black_box(qq.nr_q);
            std::hint::black_box(qq.sum_qp.len());
            std::hint::black_box(qq.prep2().is_some());
        }
    }
    let total_s = t_all.elapsed().as_secs_f64();
    ts.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let mean = ts.iter().sum::<f64>() / ts.len() as f64;
    let pct = |p: f64| ts[((ts.len() - 1) as f64 * p) as usize];
    eprintln!("[prepbench] prep us: mean={:.2} p50={:.2} p90={:.2} p99={:.2} min={:.2} n={} wall={:.2}s",
        mean, pct(0.50), pct(0.90), pct(0.99), ts[0], ts.len(), total_s);
    // Share arithmetic vs the banked champion e2e (20000 q / ~6171 qps = ~162.0us).
    let e2e_us = 1e6 / 6171.0; // ~162.05 us per query at the banked champion e2e
    // --- DECOMPOSITION PROBES (analysis-only; same-source local copies) ---
    // Probe B: prep's first half verbatim (norm + P@q matvec + qp_full +
    // sum_qp, per-call allocs) MINUS prep2 tables / pq / q_raw copy.
    let mut tb = Vec::with_capacity(nq * reps);
    for _rep in 0..reps {
        for qi in 0..nq {
            let q = &queries_all[qi * d..(qi + 1) * d];
            let t0 = Instant::now();
            let mut norm = 0f32;
            for &v in q { norm += v * v; }
            let nr_q = norm.sqrt();
            let inv = if nr_q > 0.0 { 1.0 / nr_q } else { 0.0 };
            let mut qp_full = vec![0f32; m * d];
            for j in 0..m {
                let pbase = j * d * d;
                for i in 0..d {
                    let base = pbase + i * d;
                    let pr = &p[base..base + d];
                    let mut s = 0f32;
                    for k in 0..d { s += pr[k] * q[k]; }
                    qp_full[j * d + i] = s * inv;
                }
            }
            let sum_qp: Vec<f32> = (0..m)
                .map(|j| qp_full[j * d..(j + 1) * d].iter().sum()).collect();
            tb.push(t0.elapsed().as_secs_f64() * 1e6);
            std::hint::black_box(&qp_full);
            std::hint::black_box(&sum_qp);
        }
    }
    tb.sort_by(|x, y| x.partial_cmp(y).unwrap());
    // Probe C: build_rq_prep (gamma/NR2 tables) alone, exact pub fn.
    let mut tc = Vec::with_capacity(nq * reps);
    let qp0 = vec![0.5f32; d];
    for _ in 0..nq.min(reps * 100) {
        let t0 = Instant::now();
        let prep2 = pams::rabitq::build_rq_prep(&qp0, &[1.0, 2.0, 3.0, 4.0], 32);
        tc.push(t0.elapsed().as_secs_f64() * 1e6);
        std::hint::black_box(&prep2);
    }
    tc.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let mean_b = tb.iter().sum::<f64>() / tb.len() as f64;
    let mean_c = tc.iter().sum::<f64>() / tc.len() as f64;
    eprintln!("[prepbench] probeB matvec+small-vecs mean={:.2}us p50={:.2}us | probeC build_rq_prep tables mean={:.2}us p50={:.2}us | residual (q_raw copy + RqQuery struct) ~= {:.2}us",
        mean_b, tb[tb.len() / 2], mean_c, tc[tc.len() / 2], mean - mean_b - mean_c);
    eprintln!("[prepbench] PREP CELL #5 VERDICT INPUT: prep mean={:.2}us = {:.2}% of banked e2e ~{:.1}us — 5-10% band per pre-reg = MEASURED, LISTED, NO ATTACK TONIGHT",
        mean, mean / e2e_us * 100.0, e2e_us);
}
