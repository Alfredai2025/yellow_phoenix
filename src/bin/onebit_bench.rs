// SPDX-License-Identifier: AGPL-3.0-or-later
// onebit_bench.rs — P22: 1-bit two-tier pool filter on the fusion.
// Route pool (67k) -> rank by 1-bit hamming (16B/doc, NEON CNT) -> keep top-K
// -> exact L2 verify (f32 payload) -> top-10.
// Usage: onebit_bench <pack> <payload.f32> <1b.bin> <mid.f32> [nq]
// Locked registry: P22_ONEBIT_FILTER_20261012.md (seal 9b4365a92f9632f6).

use std::time::Instant;

/// Hamming via NEON CNT (aarch64); scalar fallback elsewhere.
#[inline]
fn hamming16(a: &[u8; 16], b: &[u8; 16]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let va = vld1q_u8(a.as_ptr());
        let vb = vld1q_u8(b.as_ptr());
        let x = veorq_u8(va, vb);
        vaddvq_u8(vcntq_u8(x)) as u32
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        a.iter().zip(b.iter()).map(|(&x, &y)| (x ^ y).count_ones()).sum()
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: onebit_bench <pack> <payload.f32> <1b.bin> <mid.f32> [nq]");
        std::process::exit(2);
    }
    let nq: usize = a.get(5).map(|s| s.parse().unwrap_or(1000)).unwrap_or(1000);
    let pack = pams::crown::CrownPack::load(&a[1]).expect("pack load");
    let payload: Vec<f32> = std::fs::read(&a[2]).expect("payload").chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let b1 = std::fs::read(&a[3]).expect("1b payload");
    let mid_b = std::fs::read(&a[4]).expect("mid");
    let mid: Vec<f32> = mid_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(b1.len(), pack.n * 16);
    assert_eq!(mid.len(), pack.d);
    println!("[P22] loaded: n={} d={} 1b={}MB mid={}", pack.n, pack.d, b1.len() / 1_000_000, mid.len());

    // sanity: guard that the unfiltered fusion cell still reads 0.9835
    {
        let mut hits = 0u64;
        for j in 0..50 {
            let q = pack.query_vec(j).to_vec();
            let (top, _) = pack.query_top10_verify(&q, 16, 100_000, &payload, 0);
            let g = pack.gt_vec(j);
            hits += top.iter().filter(|&&id| g.contains(&(id as i32))).count() as u64;
        }
        let rec = hits as f64 / 50.0 / 10.0;
        assert!(rec > 0.97, "GUARD: unfiltered fusion drifted ({rec:.4})");
        println!("[P22] guard PASS: unfiltered fusion {:.4} (nq=50)", rec);
    }

    let run = |j: usize, m: usize, w: usize, keep: usize| -> (usize, u32, [u32; 10]) {
        let q = pack.query_vec(j).to_vec();
        let d = pack.d;
        // query 1-bit encoding: same mapping as numpy packbits
        // (dim i -> byte i/8, bit 7-(i%8))
        let mut qbits = [0u8; 16];
        for dim in 0..d {
            if q[dim] >= mid[dim] {
                qbits[dim / 8] |= 1 << (7 - (dim % 8));
            }
        }
        let pool = pack.route_pool_pub(&q, m, w);
        // rank pool by hamming, keep smallest `keep`
        let mut scored: Vec<(u32, u32)> = pool
            .iter()
            .map(|&id| {
                let doc: &[u8; 16] = b1[id as usize * 16..id as usize * 16 + 16].try_into().unwrap();
                (hamming16(doc, &qbits), id)
            })
            .collect();
        if keep < scored.len() {
            scored.select_nth_unstable_by(keep, |x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)));
            scored.truncate(keep);
        }
        let mut top_s = [f32::MAX; 10];
        let mut top_i = [u32::MAX; 10];
        for &(_, id) in &scored {
            let base = id as usize * d;
            let dist = pams::crown::l2_exact_pub(&q, &payload[base..base + d]);
            if dist < top_s[9] {
                let mut k = 9;
                while k > 0 && dist < top_s[k - 1] {
                    top_s[k] = top_s[k - 1];
                    top_i[k] = top_i[k - 1];
                    k -= 1;
                }
                top_s[k] = dist;
                top_i[k] = id;
            }
        }
        (pool.len(), scored.len() as u32, top_i)
    };

    for &(m, w) in &[(16usize, 100_000usize), (8, 30_000)] {
        for &keep in &[2000usize, 5000, 10_000] {
            let t0 = Instant::now();
            let mut hits = 0u64;
            let mut plen = 0usize;
            let mut kept = 0u32;
            for j in 0..nq {
                let (p, k, top) = run(j, m, w, keep);
                plen += p;
                kept += k;
                let g = pack.gt_vec(j);
                hits += top.iter().filter(|&&id| g.contains(&(id as i32))).count() as u64;
            }
            let wall = t0.elapsed().as_secs_f64();
            println!("[P22] M={:>2} W={:>6} keep={:>5}: recall@10={:.4}  pool_avg={} keep_avg={}  {:.2}ms/q  ~{:.0} QPS (1 thread)",
                     m, w, keep, hits as f64 / nq as f64 / 10.0, plen / nq, kept as usize / nq,
                     wall / nq as f64 * 1e3, nq as f64 / wall);
        }
    }
    println!("[P22] DONE");
}
