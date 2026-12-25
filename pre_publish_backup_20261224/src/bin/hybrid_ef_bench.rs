// SPDX-License-Identifier: AGPL-3.0-or-later
// hybrid_ef_bench.rs — P20 corrected test: adaptive ef per zone on the
// PROPOSAL stage of the hybrid engine (binary HNSW proposes K -> exact f32
// L2 verify of top-50 -> top-10). The 2026-10-05 anchor (easy 0.952 / hard
// 0.828 @ef64, 5M hybrid) lives on THIS engine class — Entry 809 documented
// the binary-only testbed as the wrong one.
//
// Usage: hybrid_ef_bench <graph.bin> <queries.ism> <gt.bin> <payload.f32>
//                        <zones_dir> [nq]
// Protocol mirrors adaptive_ef_bench: uniform hybrid ladder; difficulty at
// ef=64; terciles; ef triple with mean 64 over the query distribution
// (constrained: easy <= 48, hard >= 96 — no degenerate triple); adaptive vs
// uniform at matched budget; per-bin recall with the >=3pp hard-bin kill rule.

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
    if a.len() < 6 {
        eprintln!("usage: hybrid_ef_bench <graph.bin> <queries.ism> <gt.bin> <payload.f32> <zones_dir> [nq]");
        std::process::exit(2);
    }
    let nq: usize = a.get(6).map(|s| s.parse().unwrap_or(1000)).unwrap_or(1000);
    let zones_dir = &a[5];

    let graph = pams::binary_hnsw::BinaryHNSW::load(&a[1]).expect("graph load");
    // queries in original 128d space are needed for the verify stage; the
    // hdf5 test set is loaded via the f32 file passed as queries.ism's twin —
    // the caller passes queries.ism (codes) AND we need raw queries: reuse
    // payload layout convention: queries_f32 file is expected next to ism.
    let queries = read_ism_codes(&a[2], nq);
    let qraw_path = a[2].replace("queries.ism", "queries_f32.bin");
    let qraw_b = std::fs::read(&qraw_path).unwrap_or_else(|_| {
        eprintln!("need {qraw_path} (nq x 128 f32 raw queries) — build it with np from the hdf5 test set");
        std::process::exit(2);
    });
    let qraw: Vec<[f32; 128]> = (0..nq)
        .map(|j| {
            let mut r = [0f32; 128];
            r.copy_from_slice(bytemuck_helper(&qraw_b[j * 512..(j + 1) * 512]));
            r
        })
        .collect();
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
    // payload mmap not std; read fully (512MB)
    let pb = std::fs::read(&a[4]).expect("payload read");
    let payload = &pb[..];
    let rd_u16 = |p: String| -> Vec<u16> {
        std::fs::read(p).expect("zones read").chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect()
    };
    let node_zones = rd_u16(format!("{zones_dir}/node_zones.u16"));
    let query_zones = rd_u16(format!("{zones_dir}/query_zones.u16"));
    let nzone = node_zones.iter().max().map(|m| *m as usize + 1).unwrap_or(1);
    println!("[P20h] graph {} nodes, payload {} bytes, {} zones", graph.len(), payload.len(), nzone);

    // hybrid query: propose K=100 by hamming at ef, verify top-50 exactly
    let verify = |q: &[f32; 128], cand: &[u64]| -> Vec<u64> {
        let mut scored: Vec<(f32, u64)> = cand.iter().take(50).map(|&id| {
            let base = id as usize * 512;
            let mut d = 0f32;
            for dim in 0..128 {
                let v = f32::from_le_bytes(payload[base + dim * 4..base + dim * 4 + 4].try_into().unwrap()) - q[dim];
                d += v * v;
            }
            (d, id)
        }).collect();
        scored.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
        scored.into_iter().take(10).map(|(_, id)| id).collect()
    };
    let hybrid_hits = |j: usize, ef: usize| -> Vec<u64> {
        let res = graph.search_with_ef(&queries[j], 100, ef);
        let cand: Vec<u64> = res.iter().map(|&(_, idx, _)| graph.node_id(idx as usize)).collect();
        verify(&qraw[j], &cand)
    };

    // ---- (1) uniform hybrid ladder ----
    println!("[P20h] === uniform HYBRID ladder (propose100/verify50, single thread, nq={}) ===", nq);
    for ef in [16usize, 32, 64, 128, 256] {
        let t0 = Instant::now();
        let mut hits = 0u64;
        for j in 0..nq {
            let ids = hybrid_hits(j, ef);
            hits += gt[j].iter().filter(|&&g| ids.contains(&g)).count() as u64;
        }
        let wall = t0.elapsed().as_secs_f64();
        println!("[P20h] ef={:>3}  recall@10={:.4}  {:.2}ms/q  ~{:.0} QPS",
                 ef, hits as f64 / nq as f64 / 10.0, wall / nq as f64 * 1e3, nq as f64 / wall);
    }

    // ---- (2)+(3) difficulty at ef=64 ----
    let t0 = Instant::now();
    let mut zfound = vec![0u32; nzone];
    let mut zmissed = vec![0u32; nzone];
    let mut perq64 = vec![0u16; nq];
    let mut hits64 = 0u64;
    for j in 0..nq {
        let ids = hybrid_hits(j, 64);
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
    let rates: Vec<f32> = (0..nzone).map(|z| zmissed[z] as f32 / (zfound[z] + zmissed[z]).max(1) as f32).collect();
    let mut present: Vec<f32> = (0..nzone).filter(|&z| zfound[z] + zmissed[z] > 0).map(|z| rates[z]).collect();
    present.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let median = present.get(present.len() / 2).copied().unwrap_or(0.5);
    let eff = |z: usize| -> f32 { if zfound[z] + zmissed[z] > 0 { rates[z] } else { median } };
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
    println!("[P20h] === difficulty @ef=64 hybrid (overall {:.4}); query terciles {:?}", rec64, counts);
    for (nm, r) in [("easiest", 0usize), ("hardest", nzone - 1)] {
        let z = order[r];
        println!("[P20h]   {} zone {:>4}: miss {:.3} (found {} missed {})", nm, z, eff(z), zfound[z], zmissed[z]);
    }

    // ---- (4) ef triple, mean 64, constrained spread ----
    let mid = 64usize;
    let mut best = (64usize, 64usize, f64::MAX);
    for l in (16..=48).step_by(4) {
        for h in (96..=512).step_by(8) {
            let m = (counts[0] * l + counts[1] * mid + counts[2] * h) as f64 / nq as f64;
            let score = (m - 64.0).abs() - (h - l) as f64 * 1e-6; // prefer spread on ties
            if score < best.2 { best = (l, h, score); }
        }
    }
    let (lo, hi) = (best.0, best.1);
    let mean = (counts[0] * lo + counts[1] * mid + counts[2] * hi) as f64 / nq as f64;
    let ef_for = |r: usize| -> usize { match qbin(r) { 0 => lo, 1 => mid, _ => hi } };
    println!("[P20h] ef triple: easy={} mid={} hard={} (mean {:.2})", lo, mid, hi, mean);

    // ---- (5) adaptive vs uniform ----
    let t0 = Instant::now();
    let mut hitsa = 0u64;
    let mut perqa = vec![0u16; nq];
    for j in 0..nq {
        let ids = hybrid_hits(j, ef_for(qrank[j]));
        let mut f = 0u16;
        for &g in &gt[j] { if ids.contains(&g) { f += 1; } }
        perqa[j] = f;
        hitsa += f as u64;
    }
    let walla = t0.elapsed().as_secs_f64();
    let reca = hitsa as f64 / nq as f64 / 10.0;
    let (qps_u, qps_a) = (nq as f64 / wall64, nq as f64 / walla);
    println!("[P20h] === adaptive (mean ef {:.1}) vs uniform ef=64 ===", mean);
    println!("[P20h] uniform : recall={:.4}  {:.2}ms/q  ~{:.0} QPS", rec64, wall64 / nq as f64 * 1e3, qps_u);
    println!("[P20h] adaptive: recall={:.4}  {:.2}ms/q  ~{:.0} QPS", reca, walla / nq as f64 * 1e3, qps_a);
    println!("[P20h] deltas: recall {:+.4}  QPS {:+.1}%", reca - rec64, (qps_a / qps_u - 1.0) * 100.0);
    for (name, b) in [("easy", 0usize), ("mid", 1), ("hard", 2)] {
        if counts[b] == 0 { continue; }
        let u: f64 = (0..nq).filter(|&j| qbin(qrank[j]) == b).map(|j| perq64[j] as f64).sum::<f64>() / counts[b] as f64 / 10.0;
        let ad: f64 = (0..nq).filter(|&j| qbin(qrank[j]) == b).map(|j| perqa[j] as f64).sum::<f64>() / counts[b] as f64 / 10.0;
        println!("[P20h]   {} bin (n={}): {:.4} -> {:.4} ({:+.4}) {}", name, counts[b], u, ad, ad - u,
                 if b == 2 && ad - u < 0.03 { "<-- KILL RULE TRIPPED" } else { "" });
    }
    println!("[P20h] DONE");
}

fn bytemuck_helper(b: &[u8]) -> &[f32; 128] {
    assert_eq!(b.len(), 512);
    unsafe { &*(b.as_ptr() as *const [f32; 128]) }
}
