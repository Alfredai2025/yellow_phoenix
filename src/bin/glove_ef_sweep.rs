// glove_ef_sweep.rs — find the smallest ef reaching recall@10 >= 0.95 on glove,
// and the QPS price at that point. Single thread (board-comparable basis).
// Usage: glove_ef_sweep <graph.bin> <queries.f32> <gt100.npy> [nq] [ef_list csv]
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 { eprintln!("usage: glove_ef_sweep <graph.bin> <queries.f32> <gt100.npy> [nq] [efs]"); std::process::exit(2); }
    let nq: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(1000);
    let efs: Vec<usize> = a.get(5).map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![128, 256, 512, 1024, 2048]);

    let mut g = pams::float_hnsw::FloatHNSW::load(&a[1]).expect("graph load");
    let dim = g.dim_of();
    println!("[sweep] graph n={} dim={} nq={}", g.len(), dim, nq);

    let qb = std::fs::read(&a[2]).expect("queries");
    let queries: Vec<Vec<f32>> = (0..nq).map(|j| qb[j * dim * 4..(j + 1) * dim * 4]
        .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()).collect();
    let gb = std::fs::read(&a[3]).expect("gt");
    let hlen = u16::from_le_bytes(gb[8..10].try_into().unwrap()) as usize;
    let off = 10 + hlen;
    let gt: Vec<Vec<u64>> = (0..nq).map(|j| (0..10)
        .map(|t| i64::from_le_bytes(gb[off + (j * 100 + t) * 8..off + (j * 100 + t) * 8 + 8].try_into().unwrap()) as u64)
        .collect()).collect();

    // warm
    for j in 0..50.min(nq) { let _ = g.search(&queries[j], 10); }

    let mut entry: Option<(usize, f64, f64)> = None;
    for &ef in &efs {
        g.set_ef_search(ef);
        let t0 = Instant::now();
        let mut hits = 0u64;
        for j in 0..nq {
            let res = g.search(&queries[j], 10);
            let ids: std::collections::HashSet<u64> = res.iter().map(|&(id, _)| id).collect();
            hits += gt[j].iter().filter(|&&v| ids.contains(&v)).count() as u64;
        }
        let wall = t0.elapsed().as_secs_f64();
        let recall = hits as f64 / (nq * 10) as f64;
        let qps = nq as f64 / wall;
        println!("[sweep] ef={} recall@10={:.4} qps={:.0} (single-thread M3)", ef, recall, qps);
        if entry.is_none() && recall >= 0.95 { entry = Some((ef, recall, qps)); }
    }
    match entry {
        Some((ef, r, q)) => println!("[sweep] ENTRY POINT: smallest ef>=0.95 is ef={} recall={:.4} qps={:.0} (M3; Xeon-eq ~{:.0})", ef, r, q, q / 2.4),
        None => println!("[sweep] ENTRY POINT: none of the swept ef reached 0.95 — extend the sweep"),
    }
    println!("=== SWEEP DONE ===");
}
