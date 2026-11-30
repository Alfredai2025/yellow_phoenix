// SPDX-License-Identifier: AGPL-3.0-or-later
// ypc_v1.rs — YPC v1: graph on CROWN CODEC reconstruction.
// Build: FloatHNSW m16 over the b4 pack's decoded vectors (navigation on
// 129B-codes-worth of information = conversion 0.96 banked), then exact
// f32 verify of top-200 vs the raw payload -> recall@100 + QPS, ef ladder,
// single core (YP_CROWN_THREADS=1 / sequential). THE VIBE-CPU WEAPON.
// Usage: ypc_v1 <recon.f32> <payload.f32> <gt100.npy> <graph_out.bin> <crown_pack> [nq]
// v1.5: seeded mode — crown route picks the entry doc, graph warm-starts there.
// Kill criteria (goal-memory): recall@100 < 0.90 at any ef or QPS < 1000 at
// 0.90 -> design dies, reported honestly.

use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 {
        eprintln!("usage: ypc_v1 <recon.f32> <payload.f32> <gt100.npy> <graph_out.bin> <crown_pack> [nq]");
        std::process::exit(2);
    }
    let nq: usize = a.get(6).map(|s| s.parse().unwrap_or(1000)).unwrap_or(1000);
    let d: usize = a.get(7).map(|s| s.parse().unwrap_or(128)).unwrap_or(128);
    let pack = pams::crown::CrownPack::load(&a[5]).expect("crown pack (seeding)");
    let recon: Vec<f32> = std::fs::read(&a[1]).expect("recon").chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let payload: Vec<f32> = std::fs::read(&a[2]).expect("payload").chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(recon.len() % d, 0);
    let n = recon.len() / d;
    assert_eq!(payload.len(), n * d);
    // P37 nav mode: YP_NAV=payload builds AND searches the graph on the raw
    // payload vectors (self-space: walk space == verify space == query space).
    // P38: YP_NAV=fp16 = payload-nav with the graph arena stored as fp16
    // (half the navigation bandwidth per hop; recall within the 0.003 band).
    // Default (recon nav) is bit-identical to the signed behavior.
    let nav_mode = std::env::var("YP_NAV").unwrap_or_default();
    let nav_payload = nav_mode == "payload" || nav_mode == "fp16";
    let nav_f16 = nav_mode == "fp16";
    let nav: &[f32] = if nav_payload { &payload } else { &recon };
    // gt100 npy (i64)
    let gb = std::fs::read(&a[3]).expect("gt");
    let hlen = u16::from_le_bytes(gb[8..10].try_into().unwrap()) as usize;
    let off = 10 + hlen;
    let mut gt: Vec<Vec<i64>> = (0..nq).map(|j| (0..100)
        .map(|k| i64::from_le_bytes(gb[off + (j * 100 + k) * 8..off + (j * 100 + k) * 8 + 8].try_into().unwrap()))
        .collect()).collect();
    // queries = first nq payload rows (banked exam queries are the hdf5 test
    // set == payload rows are corpus... use recon rows 0..nq as queries would
    // be corpus members. For a clean shakedown: queries = payload rows of the
    // itq512 exam qidx -> caller passes queries via gt alignment; here we use
    // the dedicated queries file convention: <gt>.queries.f32 next to gt.
    let qpath = a[3].replace(".npy", ".queries.f32");
    let qb = std::fs::read(&qpath).unwrap_or_else(|_| {
        eprintln!("need {qpath} (nq x {d} f32 queries)");
        std::process::exit(2);
    });
    let qrow = d * 4;
    let queries: Vec<Vec<f32>> = (0..nq).map(|j| qb[j * qrow..(j + 1) * qrow]
        .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()).collect();
    // gt rows from argpartition are UNORDERED sets of the true top-100.
    // Sort each row by true distance so recall@k for k<100 is well-defined.
    {
        let qrow = d * 4;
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
    }
    println!("[YPC] n={} d={} nq={} (gt rows sorted)", n, d, nq);

    // ---- build graph on recon (skip if saved) ----
    let mut graph = if std::path::Path::new(&a[4]).exists() {
        println!("[YPC] loading saved graph {}", a[4]);
        pams::float_hnsw::FloatHNSW::load(&a[4]).expect("graph load")
    } else {
        println!("[YPC] building FloatHNSW m16 efc400 on {}...", if nav_f16 { "RAW PAYLOAD as fp16 (P38)" } else if nav_payload { "RAW PAYLOAD (P37)" } else { "codec recon" });
        let t0 = Instant::now();
        let mm: usize = std::env::var("YP_M").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
        let mut g = pams::float_hnsw::FloatHNSW::new(mm, 400, 64);
        for i in 0..n {
            g.insert(i as u64, nav[i * d..(i + 1) * d].to_vec());
            if i % 100_000 == 0 { println!("[YPC]   insert {}/{} [{:.0}s]", i, n, t0.elapsed().as_secs_f64()); }
        }
        println!("[YPC] build done [{:.0}s]", t0.elapsed().as_secs_f64());
        if nav_f16 {
            let t1 = Instant::now();
            g.to_f16();
            println!("[YPC] P38: arena converted to fp16 [{:.1}s]", t1.elapsed().as_secs_f64());
        }
        println!("[YPC] saving...");
        g.save(&a[4]).expect("save");
        println!("[YPC] saved {}", a[4]);
        g
    };
    println!("[YPC] graph nodes = {}", graph.len());

    // ---- bench: ef ladder, k=200 graph search -> exact verify top-200 ----
    let kk: usize = std::env::var("YP_K").ok().and_then(|v| v.parse().ok()).unwrap_or(100);
    let vlim: usize = std::env::var("YP_VERIFY").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
    println!("[YPC] verify-limit = {} of 200 graph candidates", vlim);
    println!("[YPC] === ef ladder (verify200, k={}, single thread; plain | crown-seeded) ===", kk);
    // P39: measurement-only hop counters (YP_COUNT_HOPS=1). Zero effect when unset.
    let hops_on = std::env::var("YP_COUNT_HOPS").map(|v| v == "1").unwrap_or(false);
    // 2026-11-11 council guard (gate seat F4): diluted timing lines self-mark.
    let tv = if hops_on { " TIMING-VOID" } else { "" };
    let mut hop_acc = (0f64, 0f64, 0f64);
    for ef in [16usize, 32, 64, 128, 256, 512] {
        graph.set_ef_search(ef);
        hop_acc = (0.0, 0.0, 0.0);
        let mut row = |seeded: bool| -> (f64, f64) {
            let t0 = Instant::now();
            let mut hits = 0u64;
            for j in 0..nq {
            if !seeded && hops_on {
                pams::float_hnsw::reset_hop_stats();   // reset before query
            }
            let res = if seeded {
                let ep = pack.closest_doc(&queries[j], 4, 1000) as usize;
                graph.search_from_ep(&queries[j], 200, ef, ep)
            } else {
                graph.search(&queries[j], 200)
            };
            // P27 verify-trim: only the first vlim candidates (recon-distance
            // order) get the exact L2 — the rest can't make top-k anyway.
            let res = &res[..res.len().min(vlim)];
            // exact verify of candidates vs raw payload
            let mut scored: Vec<(f32, i64)> = res.iter().map(|&(id, _)| {
                let base = id as usize * d;
                (pams::crown::l2_exact_pub(&queries[j], &payload[base..base + d]), id as i64)
            }).collect();
            scored.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
            let topk: std::collections::HashSet<i64> = scored.into_iter().take(kk).map(|(_, id)| id).collect();
                hits += gt[j].iter().take(kk).filter(|&&g| topk.contains(&g)).count() as u64;
                if !seeded && hops_on {
                    let (hn, he, hp) = pams::float_hnsw::read_hop_stats();
                    hop_acc.0 += hn as f64;
                    hop_acc.1 += he as f64;
                    hop_acc.2 += hp as f64;
                }
            }
            let wall = t0.elapsed().as_secs_f64();
            (hits as f64 / nq as f64 / kk as f64, wall)
        };
        let (rp, wp) = row(false);
        let (rs, ws) = row(true);
        let hopstr = if hops_on {
            format!(" | hopstats: nodes_avg={:.1} edges_avg={:.1} pruned_avg={:.1}", hop_acc.0 / nq as f64, hop_acc.1 / nq as f64, hop_acc.2 / nq as f64)
        } else { String::new() };
        println!("[YPC]{} ef={:>3}: plain recall@100={:.4} {:.2}ms/q ~{:.0} QPS | seeded recall@100={:.4} {:.2}ms/q ~{:.0} QPS{}",
                 tv, ef, rp, wp / nq as f64 * 1e3, nq as f64 / wp,
                 rs, ws / nq as f64 * 1e3, nq as f64 / ws, hopstr);
    }
    if hops_on {
        let (_tn, _te, _tp) = pams::float_hnsw::read_hop_stats();
        println!("[YPC] FINAL hopstats: nodes/query avg={:.1} edges/query avg={:.1} pruned/query avg={:.1} (ef=512 tier)",
                 hop_acc.0 / nq as f64, hop_acc.1 / nq as f64, hop_acc.2 / nq as f64);
    }
    println!("[YPC] DONE");
}
