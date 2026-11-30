// SPDX-License-Identifier: AGPL-3.0-or-later
// ypc_mt.rs — YPC multi-thread throughput + AUTO-CALIBRATION (P26c).
// Usage: ypc_mt <recon.f32> <payload.f32> <gt100.npy> <graph.bin> <pack> [nq] [d]
// At startup the engine mini-sweeps T in {cores, cores+1, cores+2} on the
// first YP_CAL_NQ queries (default 150), freezes the winner, then runs the
// full bench at that T. Results are thread-count-invariant by construction
// (independent queries, fixed ef) — calibration picks speed only, logged.
// YP_CAL=0 disables (uses YP_THREADS or 2*cores). YP_EF sets ef (default 64).

use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 {
        eprintln!("usage: ypc_mt <recon.f32> <payload.f32> <gt100.npy> <graph.bin> <pack> [nq] [d]");
        std::process::exit(2);
    }
    let nq: usize = a.get(6).map(|s| s.parse().unwrap_or(1000)).unwrap_or(1000);
    let d: usize = a.get(7).map(|s| s.parse().unwrap_or(128)).unwrap_or(128);
    let mut graph = pams::float_hnsw::FloatHNSW::load(&a[4]).expect("graph load");
    let payload: Vec<f32> = std::fs::read(&a[2]).expect("payload").chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let gb = std::fs::read(&a[3]).expect("gt");
    let hlen = u16::from_le_bytes(gb[8..10].try_into().unwrap()) as usize;
    let off = 10 + hlen;
    let gt: Vec<Vec<i64>> = (0..nq).map(|j| (0..100)
        .map(|k| i64::from_le_bytes(gb[off + (j * 100 + k) * 8..off + (j * 100 + k) * 8 + 8].try_into().unwrap()))
        .collect()).collect();
    let qpath = a[3].replace(".npy", ".queries.f32");
    let qb = std::fs::read(&qpath).unwrap_or_else(|_| { eprintln!("need {qpath}"); std::process::exit(2); });
    let qrow = d * 4;
    let queries: Vec<Vec<f32>> = (0..nq).map(|j| qb[j * qrow..(j + 1) * qrow]
        .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()).collect();
    let _ = pams::crown::CrownPack::load(&a[5]).expect("pack");
    let cores = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4);
    println!("[YPC-MT] n={} d={} nq={} cores={}", graph.len(), d, nq, cores);

    let ef: usize = std::env::var("YP_EF").ok().and_then(|s| s.parse().ok()).unwrap_or(64);
    graph.set_ef_search(ef);
    let (graph_r, queries_r, payload_r, gt_r) = (&graph, &queries, &payload, &gt);

    let run_mt = |nthreads: usize, nq_run: usize| -> f64 {
        let t0 = Instant::now();
        let hits: u64 = std::thread::scope(|s| {
            let handles: Vec<_> = (0..nthreads).map(|t| { let tt = t;
                s.spawn(move || {
                    let mut h = 0u64;
                    for j in (tt..nq_run).step_by(nthreads) {
                        let res = graph_r.search(&queries_r[j], 200);
                        let mut scored: Vec<(f32, i64)> = res.iter().map(|&(id, _)| {
                            let base = id as usize * d;
                            (pams::crown::l2_exact_pub(&queries_r[j], &payload_r[base..base + d]), id as i64)
                        }).collect();
                        scored.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
                        let top100: std::collections::HashSet<i64> = scored.into_iter().take(100).map(|(_, id)| id).collect();
                        h += gt_r[j].iter().filter(|&&g| top100.contains(&g)).count() as u64;
                    }
                    h
                })
            }).collect();
            handles.into_iter().map(|h| h.join().unwrap()).sum()
        });
        let _ = hits;
        nq_run as f64 / t0.elapsed().as_secs_f64()
    };

    let cal_nq: usize = std::env::var("YP_CAL_NQ").ok().and_then(|v| v.parse().ok()).unwrap_or(150).min(nq);
    let chosen = if std::env::var("YP_CAL").ok().as_deref() == Some("0") {
        std::env::var("YP_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(cores * 2)
    } else {
        let _ = run_mt(cores, cal_nq.min(50)); // warm-up: evict page-fault bias
        let mut best = (cores, 0f64);
        for t in [cores, cores + 1, cores + 2] {
            let q = run_mt(t, cal_nq);
            println!("[YPC-MT] calibrate T={}: ~{:.0} QPS ({}q)", t, q, cal_nq);
            if q > best.1 { best = (t, q); }
        }
        println!("[YPC-MT] calibration froze T={} (~{:.0} QPS on {}q)", best.0, best.1, cal_nq);
        best.0
    };

    let t0 = Instant::now();
    let hits: u64 = std::thread::scope(|s| {
        let handles: Vec<_> = (0..chosen).map(|t| { let tt = t;
            s.spawn(move || {
                let mut h = 0u64;
                for j in (tt..nq).step_by(chosen) {
                    let res = graph_r.search(&queries_r[j], 200);
                    let mut scored: Vec<(f32, i64)> = res.iter().map(|&(id, _)| {
                        let base = id as usize * d;
                        (pams::crown::l2_exact_pub(&queries_r[j], &payload_r[base..base + d]), id as i64)
                    }).collect();
                    scored.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
                    let top100: std::collections::HashSet<i64> = scored.into_iter().take(100).map(|(_, id)| id).collect();
                    h += gt_r[j].iter().filter(|&&g| top100.contains(&g)).count() as u64;
                }
                h
            })
        }).collect();
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    });
    let wall = t0.elapsed().as_secs_f64();
    // 2026-11-11 council guard (gate seat F4): diluted timing line self-marks.
    let tv = if std::env::var("YP_COUNT_HOPS").map(|v| v == "1").unwrap_or(false) { " TIMING-VOID" } else { "" };
    println!("[YPC-MT]{} FINAL ef={} T={} (cores={}): recall@100={:.4}  {:.2}ms/q  ~{:.0} QPS TOTAL",
             tv, ef, chosen, cores, hits as f64 / nq as f64 / 100.0, wall / nq as f64 * 1e3, nq as f64 / wall);
    if std::env::var("YP_COUNT_HOPS").map(|v| v == "1").unwrap_or(false) {
        let (hn, he, _pruned) = pams::float_hnsw::read_hop_stats();
        println!("[YPC-MT] hopstats: total_nodes={} total_edges={} nodes/query={:.1} edges/query={:.1}",
                 hn, he, hn as f64 / nq as f64, he as f64 / nq as f64);
    }
}
