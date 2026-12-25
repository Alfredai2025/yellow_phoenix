// SPDX-License-Identifier: AGPL-3.0-or-later
// fusion_bench.rs — P21 FUSION: crown route proposes -> exact L2 verify.
// The design Entries 809-810 elected: hybrid's missing proposer (crown route,
// 0.94-0.98 coverage, P17) + crown's missing ordering (exact verify, nearly
// free). SIFT-1M, crown_pack_sift1m route + payload_sift.f32 raw payload.
//
// Usage: fusion_bench <pack_dir> <payload.f32> [nq]
// Variants per (M, W): pre_rank=0 (verify whole pool — recall = coverage
// ceiling) and pre_rank=1000 (codec pre-rank — the speed play).
// GUARDS (pre-locked): variant A recall ~= pool coverage (SIFT M16/W100k ->
// [0.97,0.99]; M8/W30k -> [0.90,0.93]); mismatch = payload/order bug, abort.

use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: fusion_bench <pack_dir> <payload.f32> [nq]");
        std::process::exit(2);
    }
    let nq: usize = a.get(3).map(|s| s.parse().unwrap_or(1000)).unwrap_or(1000);
    let pack = pams::crown::CrownPack::load(&a[1]).expect("pack load");
    let payload: Vec<f32> = std::fs::read(&a[2]).expect("payload read")
        .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(payload.len(), pack.n * pack.d, "payload size mismatch");
    println!("[FUSE] pack n={} d={} nq={} payload {}MB", pack.n, pack.d, pack.nq, payload.len() * 4 / 1_000_000);

    let run = |j: usize, m: usize, w: usize, pre: usize| -> (usize, [u32; 10]) {
        let q = pack.query_vec(j).to_vec();
        let (top, plen) = pack.query_top10_verify(&q, m, w, &payload, pre);
        (plen, top)
    };
    let score = |j: usize, top: &[u32; 10]| -> u64 {
        let g = pack.gt_vec(j);
        top.iter().filter(|&&id| g.contains(&(id as i32))).count() as u64
    };

    let payload16: Vec<u16> = std::fs::read(&a[2].replace(".f32", ".f16"))
        .map(|b| b.chunks_exact(2).map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect())
        .unwrap_or_default();
    let run16 = |j: usize, m: usize, w: usize| -> (usize, [u32; 10]) {
        let q = pack.query_vec(j).to_vec();
        let (top, plen) = pack.query_top10_verify16(&q, m, w, &payload16, 0);
        (plen, top)
    };

    let cells: Vec<(usize, usize, f64, f64)> = vec![(16, 100_000, 0.97, 0.99), (8, 30_000, 0.90, 0.93)];
    for &(m, w, glo, ghi) in &cells {
        for &pre in &[0usize, 1000] {
            let t0 = Instant::now();
            let mut hits = 0u64;
            let mut plen_sum = 0usize;
            for j in 0..nq {
                let (plen, top) = run(j, m, w, pre);
                plen_sum += plen;
                hits += score(j, &top);
            }
            let wall = t0.elapsed().as_secs_f64();
            let rec = hits as f64 / nq as f64 / 10.0;
            println!("[FUSE] M={:>2} W={:>6} pre={:>5}: recall@10={:.4}  pool_avg={}  {:.2}ms/q  ~{:.0} QPS (1 thread)",
                     m, w, pre, rec, plen_sum / nq, wall / nq as f64 * 1e3, nq as f64 / wall);
            if pre == 0 {
                assert!(rec >= glo && rec <= ghi,
                        "GUARD FAIL: full-verify recall {rec:.4} outside coverage [{glo},{ghi}] — payload/order bug");
                println!("[FUSE]   guard PASS: full-verify recall == coverage [{:.2},{:.2}]", glo, ghi);
            }
        }
    }
    // fp16 variant at the headline config (pre-locked guard: within 0.4pp of f32)
    if !payload16.is_empty() {
        let t0 = Instant::now();
        let mut hits = 0u64;
        for j in 0..nq {
            let (_, top) = run16(j, 16, 100_000);
            hits += score(j, &top);
        }
        let wall = t0.elapsed().as_secs_f64();
        let rec = hits as f64 / nq as f64 / 10.0;
        println!("[FUSE] M=16 W=100k fp16 SIMD: recall@10={:.4}  {:.2}ms/q  ~{:.0} QPS (1 thread)",
                 rec, wall / nq as f64 * 1e3, nq as f64 / wall);
        assert!(rec >= 0.975 && rec <= 0.990, "GUARD FAIL fp16 recall {rec:.4} outside [0.975,0.990]");
        println!("[FUSE]   guard PASS: fp16 recall within [0.975,0.990]");
    }
    let t0 = Instant::now();
    let hits: u64 = std::thread::scope(|s| {
        let handles: Vec<_> = (0..12).map(|t| {
            s.spawn(move || {
                let mut h = 0u64;
                for j in (t..nq).step_by(12) {
                    let (_, top) = run(j, 16, 100_000, 1000);
                    h += score(j, &top);
                }
                h
            })
        }).collect();
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    });
    let wall = t0.elapsed().as_secs_f64();
    println!("[FUSE] M=16 W=100k pre=1000, 12-thread: recall@10={:.4}  {:.2}ms/q  ~{:.0} QPS",
             hits as f64 / nq as f64 / 10.0, wall / nq as f64 * 1e3, nq as f64 / wall);
    println!("[FUSE] DONE");
}
