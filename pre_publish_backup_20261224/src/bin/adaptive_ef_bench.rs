// SPDX-License-Identifier: AGPL-3.0-or-later
// adaptive_ef_bench.rs — P20: ADAPTIVE EF PER ZONE (steal A, 2026-10-05 museum
// entry, built 2026-10-12). Binary HNSW, SIFT-1M ITQ-512.
//
// Usage: adaptive_ef_bench <graph.bin> <queries.ism> <gt.bin> <zones_dir> [nq]
//   zones_dir: node_zones.u16 (n x u16, zone id per doc id),
//              query_zones.u16 (nq x u16, zone id per query).
//
// One-pass protocol: (1) uniform ef ladder baseline; (2) difficulty per zone
// at ef=64 (miss rate of GT items attributed by zone-of-GT-neighbor);
// (3) zones ranked by difficulty -> terciles (contiguous rank ranges);
// (4) ef triple solved so MEAN ef over the query distribution = 64
// (matched-budget protocol); (5) adaptive vs uniform at the same mean budget:
// overall recall/QPS deltas + per-bin recall. KILL RULE: hard bin must gain
// >= 3pp in its own bin. Single thread (VIBE protocol), NQ=1000.

use std::time::Instant;

fn read_ism_codes(path: &str, take: usize) -> Vec<[u8; 64]> {
    let b = std::fs::read(path).expect("ism read");
    let n = u64::from_le_bytes(b[0..8].try_into().unwrap()) as usize;
    let take = take.min(n);
    let mut out = Vec::with_capacity(take);
    for i in 0..take {
        let lo = 8 + i * 64;
        let mut c = [0u8; 64];
        c.copy_from_slice(&b[lo..lo + 64]);
        out.push(c);
    }
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: adaptive_ef_bench <graph.bin> <queries.ism> <gt.bin> <zones_dir> [nq]");
        std::process::exit(2);
    }
    let nq: usize = a.get(5).map(|s| s.parse().unwrap_or(1000)).unwrap_or(1000);
    let zones_dir = &a[4];

    let graph = pams::binary_hnsw::BinaryHNSW::load(&a[1]).expect("graph load");
    println!("[P20] graph loaded: {} nodes", graph.len());
    let queries = read_ism_codes(&a[2], nq);
    let gtb = std::fs::read(&a[3]).expect("gt read");
    let gt: Vec<[u64; 10]> = (0..nq)
        .map(|j| {
            let mut g = [0u64; 10];
            for k in 0..10 {
                g[k] = u64::from_le_bytes(gtb[(j * 10 + k) * 8..(j * 10 + k) * 8 + 8].try_into().unwrap());
            }
            g
        })
        .collect();
    let rd_u16 = |p: String| -> Vec<u16> {
        std::fs::read(p).expect("zones read").chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect()
    };
    let node_zones = rd_u16(format!("{zones_dir}/node_zones.u16"));
    let query_zones = rd_u16(format!("{zones_dir}/query_zones.u16"));
    let nzone = node_zones.iter().max().map(|m| *m as usize + 1).unwrap_or(1);
    println!("[P20] zones: {} node zones ({} cells), {} query zones", node_zones.len(), nzone, query_zones.len());

    // closure over mutable accumulators is awkward; plain fn-style via struct
    let search_hits = |q: &[u8; 64], ef: usize| -> Vec<u64> {
        graph.search_with_ef(q, 10, ef)
            .iter().map(|&(_, idx, _)| graph.node_id(idx as usize)).collect()
    };

    // ---- (1) uniform ladder ----
    println!("[P20] === uniform ef ladder (single thread, nq={}) ===", nq);
    for ef in [16usize, 32, 64, 128, 256] {
        let t0 = Instant::now();
        let mut hits = 0u64;
        for j in 0..nq {
            let ids = search_hits(&queries[j], ef);
            hits += gt[j].iter().filter(|&&g| ids.contains(&g)).count() as u64;
        }
        let wall = t0.elapsed().as_secs_f64();
        println!("[P20] ef={:>3}  recall@10={:.4}  {:.2}ms/q  ~{:.0} QPS",
                 ef, hits as f64 / nq as f64 / 10.0, wall / nq as f64 * 1e3, nq as f64 / wall);
    }

    // ---- (2)+(3) difficulty at ef=64, rank zones ----
    let t0 = Instant::now();
    let mut zfound = vec![0u32; nzone];
    let mut zmissed = vec![0u32; nzone];
    let mut perq64 = vec![0u16; nq];
    let mut hits64 = 0u64;
    for j in 0..nq {
        let ids = search_hits(&queries[j], 64);
        let mut f = 0u16;
        for &g in &gt[j] {
            let z = node_zones[g as usize] as usize;
            if ids.contains(&g) { f += 1; zfound[z] += 1; } else { zmissed[z] += 1; }
        }
        perq64[j] = f;
        hits64 += f as u64;
    }
    let wall64 = t0.elapsed().as_secs_f64();
    let rec64 = hits64 as f64 / nq as f64 / 10.0;
    // difficulty (miss rate); unvisited zones -> median (neutral)
    let rates: Vec<f32> = (0..nzone).map(|z| zmissed[z] as f32 / (zfound[z] + zmissed[z]).max(1) as f32).collect();
    let mut present: Vec<f32> = (0..nzone).filter(|&z| zfound[z] + zmissed[z] > 0).map(|z| rates[z]).collect();
    present.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let median = present.get(present.len() / 2).copied().unwrap_or(0.5);
    let eff = |z: usize| -> f32 { if zfound[z] + zmissed[z] > 0 { rates[z] } else { median } };
    // rank map: zone id -> difficulty rank 0..nzone-1 (0 = easiest)
    let mut order: Vec<usize> = (0..nzone).collect();
    order.sort_by(|&x, &y| eff(x).partial_cmp(&eff(y)).unwrap());
    let mut rank_of = vec![0usize; nzone];
    for (r, &z) in order.iter().enumerate() { rank_of[z] = r; }
    let qrank: Vec<usize> = query_zones.iter().map(|&z| rank_of[z as usize]).collect();
    let t1 = nzone / 3;
    let t2 = 2 * nzone / 3;
    let qbin = |r: usize| -> usize { if r < t1 { 0 } else if r < t2 { 1 } else { 2 } };
    let counts = [
        qrank.iter().filter(|&&r| qbin(r) == 0).count(),
        qrank.iter().filter(|&&r| qbin(r) == 1).count(),
        qrank.iter().filter(|&&r| qbin(r) == 2).count(),
    ];
    println!("[P20] === difficulty @ef=64 (overall {:.4}); query tercile counts {:?}", rec64, counts);
    for (nm, r) in [("easiest", 0usize), ("hardest", nzone - 1)] {
        let z = order[r];
        println!("[P20]   {} zone {:>4}: miss {:.3} (found {} missed {})", nm, z, eff(z), zfound[z], zmissed[z]);
    }

    // ---- (4) ef triple, mean over query distribution = 64 ----
    let mid = 64usize;
    let mut lo = 16usize;
    let mut hi = 256usize;
    let mean_of = |lo: usize, hi: usize| -> f64 {
        (counts[0] * lo + counts[1] * mid + counts[2] * hi) as f64 / nq as f64
    };
    // solve hi (and lo) so mean = 64; search small integer space
    let mut best = (64usize, 128usize, f64::MAX);
    for l in (16..=64).step_by(8) {
        for h in (64..=512).step_by(8) {
            let m = mean_of(l, h);
            if (m - 64.0).abs() < best.2 { best = (l, h, (m - 64.0).abs()); }
        }
    }
    lo = best.0; hi = best.1;
    let ef_for = |r: usize| -> usize { match qbin(r) { 0 => lo, 1 => mid, _ => hi } };
    println!("[P20] ef triple: easy={} mid={} hard={} (mean {:.2})", lo, mid, hi, mean_of(lo, hi));

    // ---- (5) adaptive vs uniform at matched mean budget ----
    let t0 = Instant::now();
    let mut hitsa = 0u64;
    let mut perqa = vec![0u16; nq];
    for j in 0..nq {
        let ids = search_hits(&queries[j], ef_for(qrank[j]));
        let mut f = 0u16;
        for &g in &gt[j] { if ids.contains(&g) { f += 1; } }
        perqa[j] = f;
        hitsa += f as u64;
    }
    let walla = t0.elapsed().as_secs_f64();
    let reca = hitsa as f64 / nq as f64 / 10.0;
    let qps_u = nq as f64 / wall64;
    let qps_a = nq as f64 / walla;
    println!("[P20] === adaptive (mean ef {:.1}) vs uniform ef=64 ===", mean_of(lo, hi));
    println!("[P20] uniform : recall={:.4}  {:.2}ms/q  ~{:.0} QPS", rec64, wall64 / nq as f64 * 1e3, qps_u);
    println!("[P20] adaptive: recall={:.4}  {:.2}ms/q  ~{:.0} QPS", reca, walla / nq as f64 * 1e3, qps_a);
    println!("[P20] deltas: recall {:+.4}  QPS {:+.1}%", reca - rec64, (qps_a / qps_u - 1.0) * 100.0);
    for (name, b) in [("easy", 0usize), ("mid", 1), ("hard", 2)] {
        if counts[b] == 0 { continue; }
        let u: f64 = (0..nq).filter(|&j| qbin(qrank[j]) == b).map(|j| perq64[j] as f64).sum::<f64>() / counts[b] as f64 / 10.0;
        let ad: f64 = (0..nq).filter(|&j| qbin(qrank[j]) == b).map(|j| perqa[j] as f64).sum::<f64>() / counts[b] as f64 / 10.0;
        println!("[P20]   {} bin (n={}): {:.4} -> {:.4} ({:+.4}) {}", name, counts[b], u, ad, ad - u,
                 if b == 2 && ad - u < 0.03 { "<-- KILL RULE TRIPPED" } else { "" });
    }
    println!("[P20] DONE");
}
