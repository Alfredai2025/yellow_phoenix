// SPDX-License-Identifier: AGPL-3.0-or-later
// pq_gate.rs — paired recall gate for the 2-bit SQ ADC walk engine
// (CEILING-FIRST successor, 2026-10-15). ADC nav is self-space (codes are a
// quantization of the payload itself; queries go in RAW — no rotation), so
// the paired protocol mirrors bit_gate exactly otherwise:
//   control: FloatHNSW (f32 nav, frozen engine) — skippable via YP_SKIP_CTRL=1
//   adc:     AdcHNSW (96B rows, exact asymmetric LUT-ADC distance)
// Both exact-verify top-cand on raw payload; recall@100 vs gt per ef tier.
// Usage: pq_gate <codes.u8> <meta.json> <payload.f32> <gt100.npy> <graph.bin> [nq] [d]
// Env:   YP_CAND (default 200), YP_VERIFY (default cand), YP_EFS (default
//        16,32,64,128,256,512), YP_COUNT_HOPS=1, YP_SKIP_CTRL=1

use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 {
        eprintln!("usage: pq_gate <codes.u8> <meta.json> <payload.f32> <gt100.npy> <graph.bin> [nq] [d]");
        std::process::exit(2);
    }
    let nq: usize = a.get(6).map(|s| s.parse().unwrap_or(150)).unwrap_or(150);
    assert!(nq > 0, "nq must be > 0"); // 2026-11-11 council guard (gate seat F15)
    let d: usize = a.get(7).map(|s| s.parse().unwrap_or(384)).unwrap_or(384);
    let kk: usize = std::env::var("YP_K").ok().and_then(|v| v.parse().ok()).unwrap_or(100);
    let cand: usize = std::env::var("YP_CAND").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
    let vlim: usize = std::env::var("YP_VERIFY").ok().and_then(|v| v.parse().ok()).unwrap_or(cand);
    let ef_ladder: Vec<usize> = std::env::var("YP_EFS").map(|s|
        s.split(',').filter_map(|t| t.trim().parse().ok()).collect()
    ).unwrap_or_else(|_| vec![16, 32, 64, 128, 256, 512]);
    assert!(!ef_ladder.is_empty(), "YP_EFS parsed to an EMPTY ef ladder"); // 2026-11-11 council guard (gate seat F5)
    let skip_ctrl = std::env::var("YP_SKIP_CTRL").map(|v| v == "1").unwrap_or(false);

    let payload: Vec<f32> = std::fs::read(&a[3]).expect("payload").chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(payload.len() % d, 0);
    let n = payload.len() / d;

    let codes = pams::pq_hnsw::PqCodes::load(&a[1], &a[2]).expect("codes+meta");
    assert_eq!(codes.n, n, "codes n != payload n");

    // YP_PQ_CHECK=1: print exact PQ-ADC scores of query 0 against sample
    // rows for an independent numpy cross-check of the LUT + code layout.
    if std::env::var("YP_PQ_CHECK").map(|v| v == "1").unwrap_or(false) {
        let qb = std::fs::read(&a[4].replace(".npy", ".queries.f32")).expect("queries");
        let q: Vec<f32> = qb[..d * 4].chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let pq = pams::pq_hnsw::PqHNSW::new(codes);
        for &row in &[0usize, 1, 12345, 1398831] {
            let lut = pams::pq_hnsw::PqLut::new(pq.codes_ref(), &q);
            println!("[PQCHECK] q0 row{row} score={:.6}", lut.score(pq.row_ref(row)));
        }
        return;
    }

    let gb = std::fs::read(&a[4]).expect("gt");
    let hlen = u16::from_le_bytes(gb[8..10].try_into().unwrap()) as usize;
    let off = 10 + hlen;
    let mut gt: Vec<Vec<i64>> = (0..nq).map(|j| (0..100)
        .map(|k| i64::from_le_bytes(gb[off + (j * 100 + k) * 8..off + (j * 100 + k) * 8 + 8].try_into().unwrap()))
        .collect()).collect();
    let qpath = a[4].replace(".npy", ".queries.f32");
    let qb = std::fs::read(&qpath).unwrap_or_else(|_| {
        eprintln!("need {qpath} (nq x {d} f32 queries)");
        std::process::exit(2);
    });
    let qrow = d * 4;
    let queries: Vec<Vec<f32>> = (0..nq).map(|j| qb[j * qrow..(j + 1) * qrow]
        .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()).collect();
    for j in 0..nq {
        let q = &qb[j * qrow..(j + 1) * qrow];
        let mut keyed: Vec<(f32, i64)> = gt[j].iter().map(|&g| {
            let base = g as usize * d;
            let mut dd = 0f32;
            for dim in 0..d {
                let qv = f32::from_le_bytes(q[dim * 4..dim * 4 + 4].try_into().unwrap());
                let v = payload[base + dim] - qv;
                dd += v * v;
            }
            (dd, g)
        }).collect();
        keyed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        gt[j] = keyed.into_iter().map(|(_, g)| g).collect();
    }
    println!("[PQGATE] n={} d={} nq={} k={} cand={} vlim={} (gt rows sorted)", n, d, nq, kk, cand, vlim);

    let t0 = Instant::now();
    let mut control_opt = if skip_ctrl { None } else {
        Some(pams::float_hnsw::FloatHNSW::load(&a[5]).expect("control graph load"))
    };
    if let Some(c) = &control_opt {
        println!("[PQGATE] control graph loaded ({} nodes) [{:.1}s]", c.len(), t0.elapsed().as_secs_f64());
    }

    let t1 = Instant::now();
    let mut pq = pams::pq_hnsw::PqHNSW::new(codes);
    pq.load_ypfl(&a[5]).expect("adc topology load");
    // YP_COLOC=<blocks.bin>: attach layer-0 colocated blocks (A/B in one
    // binary). set_coloc runs the council A1 content tripwire.
    if let Ok(coloc_path) = std::env::var("YP_COLOC") {
        let coloc = pams::adc_hnsw::ColocBlocks::load(&coloc_path).expect("coloc load");
        pq.set_coloc(coloc);
        println!("[PQGATE] colocation attached (council A1 tripwire PASSED)");
    }
    // YP_TCOLOC=<blocks.bin>: attach TRANSPOSED blocks + NEON batch kernel.
    if let Ok(tpath) = std::env::var("YP_TCOLOC") {
        let tc = pams::pq_hnsw::Tcoloc::load(&tpath).expect("tcoloc load");
        pq.set_tcoloc(tc);
        println!("[PQGATE] transposed coloc + NEON batch kernel attached (tripwire PASSED)");
    }
    println!("[PQGATE] PQ engine loaded ({} nodes) [{:.1}s]", pq.len(), t1.elapsed().as_secs_f64());

    let hops_on = std::env::var("YP_COUNT_HOPS").map(|v| v == "1").unwrap_or(false);
    // 2026-11-11 council guard (gate seat F4): diluted timing lines self-mark.
    let tv = if hops_on { " TIMING-VOID" } else { "" };
    let mut all_pass = true;

    println!("[PQGATE] === ef ladder (paired, single thread) ===");
    for &ef in &ef_ladder {
        if let Some(c) = control_opt.as_mut() { c.set_ef_search(ef); }
        pq.set_ef_search(ef);

        pams::float_hnsw::reset_hop_stats();
        let t0 = Instant::now();
        let mut hits = 0u64;
        let (rc, wc, hc, ec) = if let Some(c) = control_opt.as_mut() {
            for j in 0..nq {
                let res = c.search(&queries[j], cand);
                let res = &res[..res.len().min(vlim)];
                let mut scored: Vec<(f32, i64)> = res.iter().map(|&(id, _)| {
                    let base = id as usize * d;
                    (l2_exact(&queries[j], &payload[base..base + d]), id as i64)
                }).collect();
                scored.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
                let topk: std::collections::HashSet<i64> = scored.into_iter().take(kk).map(|(_, id)| id).collect();
                hits += gt[j].iter().take(kk).filter(|&&g| topk.contains(&g)).count() as u64;
            }
            let wc = t0.elapsed().as_secs_f64();
            (hits as f64 / nq as f64 / kk as f64, wc,
             pams::float_hnsw::read_hop_stats().0, pams::float_hnsw::read_hop_stats().1)
        } else { (f64::NAN, 0.0, 0, 0) };

        pams::float_hnsw::reset_hop_stats();
        let t1 = Instant::now();
        let mut hits = 0u64;
        for j in 0..nq {
            let res = pq.search(&queries[j], cand);
            let res = &res[..res.len().min(vlim)];
            let mut scored: Vec<(f32, i64)> = res.iter().map(|&(id, _)| {
                let base = id as usize * d;
                (l2_exact(&queries[j], &payload[base..base + d]), id as i64)
            }).collect();
            scored.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
            let topk: std::collections::HashSet<i64> = scored.into_iter().take(kk).map(|(_, id)| id).collect();
            hits += gt[j].iter().take(kk).filter(|&&g| topk.contains(&g)).count() as u64;
        }
        let wa = t1.elapsed().as_secs_f64();
        let ra = hits as f64 / nq as f64 / kk as f64;
        let (ha, ea, _pa) = pams::float_hnsw::read_hop_stats();

        let delta = ra - rc;
        let pass = !skip_ctrl && delta.abs() <= 0.005 && ra >= 0.90;
        if !skip_ctrl && !pass { all_pass = false; }
        let hopstr = if hops_on {
            format!(" | hops ctrl={:.0}n/{:.0}e adc={:.0}n/{:.0}e",
                    hc as f64 / nq as f64, ec as f64 / nq as f64,
                    ha as f64 / nq as f64, ea as f64 / nq as f64)
        } else { String::new() };
        let ctrl_str = if skip_ctrl {
            "f32 recall=- (skipped)".to_string()
        } else {
            format!("f32 recall={:.4} {:.2}ms ~{:>5.0} QPS", rc, wc / nq as f64 * 1e3, nq as f64 / wc)
        };
        println!("[PQGATE]{} ef={:>4}: {} | PQ recall={:.4} {:.2}ms ~{:>5.0} QPS | d={:+.4} {} {}",
                 tv, ef, ctrl_str,
                 ra, wa / nq as f64 * 1e3, nq as f64 / wa,
                 delta, if pass { "PASS" } else { "FAIL" }, hopstr);
    }
    println!("[PQGATE] VERDICT: {}", if skip_ctrl {
        "SWEEP MODE (control skipped) — PQ rows above"
    } else if all_pass {
        "GATE PASSED — every ef tier within 0.005 AND PQ recall >= 0.90"
    } else {
        "GATE FAILED — at least one tier outside 0.005 or below 0.90; exact numbers above, no patching"
    });
    println!("[PQGATE] DONE");
}

#[inline]
fn l2_exact(q: &[f32], v: &[f32]) -> f32 {
    let mut s = 0f32;
    for i in 0..q.len() {
        let d = v[i] - q[i];
        s += d * d;
    }
    s
}
