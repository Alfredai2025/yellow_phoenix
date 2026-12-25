// SPDX-License-Identifier: AGPL-3.0-or-later
// vibe_bench.rs — P25: VIBE-protocol bench (k=100, recall@100 + QPS,
// single core via YP_CROWN_THREADS=1). Fusion: crown route -> exact verify.
// Usage: vibe_bench <pack> <payload.f32> <gt100.npy> [nq] [m] [w]

use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: vibe_bench <pack> <payload.f32> <gt100.npy> [nq] [m] [w]");
        std::process::exit(2);
    }
    let nq: usize = a.get(4).map(|s| s.parse().unwrap_or(1000)).unwrap_or(1000);
    let m: usize = a.get(5).map(|s| s.parse().unwrap_or(16)).unwrap_or(16);
    let w: usize = a.get(6).map(|s| s.parse().unwrap_or(100000)).unwrap_or(100000);
    let pack = pams::crown::CrownPack::load(&a[1]).expect("pack load");
    let payload: Vec<f32> = std::fs::read(&a[2]).expect("payload").chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    // gt100.npy: numpy i64 (nq,100) — parse the npy header minimally
    let gb = std::fs::read(&a[3]).expect("gt read");
    assert_eq!(&gb[0..6], b"\x93NUMPY", "gt must be .npy");
    let hlen = u16::from_le_bytes(gb[8..10].try_into().unwrap()) as usize;
    let hdr = String::from_utf8_lossy(&gb[10..10 + hlen]).to_string();
    let shape: Vec<usize> = {
        let s = hdr.split("shape").nth(1).unwrap().split('(').nth(1).unwrap().split(')').next().unwrap();
        s.split(',').filter_map(|x| x.trim().parse().ok()).collect()
    };
    let _ = shape;
    let off = 10 + hlen;
    let gt: Vec<Vec<i64>> = (0..nq)
        .map(|j| (0..100).map(|k| i64::from_le_bytes(gb[off + (j * 100 + k) * 8..off + (j * 100 + k) * 8 + 8].try_into().unwrap())).collect())
        .collect();
    println!("[VIBE] pack n={} d={} nq={} m={} w={} k=100", pack.n, pack.d, nq, m, w);

    let t0 = Instant::now();
    let mut hits = 0u64;
    for j in 0..nq {
        let q = pack.query_vec(j).to_vec();
        let (top, _) = pack.query_topk_verify(&q, m, w, &payload, 0, 100);
        let g = &gt[j];
        hits += top.iter().filter(|&&id| g.contains(&(id as i64))).count() as u64;
    }
    let wall = t0.elapsed().as_secs_f64();
    let rec = hits as f64 / nq as f64 / 100.0;
    println!("[VIBE] recall@100={:.4}  {:.2}ms/q  ~{:.0} QPS (1 thread)", rec, wall / nq as f64 * 1e3, nq as f64 / wall);
    println!("[VIBE] DONE");
}
