//! GLASSFOOT X1 (gf_x1): offline landmark picker for multi-entry routing.
//!
//! Usage: gf_landmarks <payload.f32> <gorder_map.u32> <K> <out.txt> [iters=10] [sample=100000] [seed=20261022]
//!
//! Picks K landmarks over the raw payload as k-means centers (seeded k-means++
//! with a deterministic xorshift RNG), refined by Lloyd iterations over a
//! deterministic sample, then snaps each center to its NEAREST payload point
//! (a real point, not a mean — entries must be graph nodes). Emits the
//! landmarks as GRAPH-LOCAL indices (newpos in the gorder-relabeled graph),
//! one per line, in descending cluster-size order (big basins first, so the
//! nested prefix sets YP_GF_ENTRIES={4,8,16,32} all make sense).
//!
//! Map direction (verified in rq2_gorder.rs): map.u32 = newpos -> original
//! payload id; the inverse (payload id -> newpos) is built here.
//!
//! Own code, no dependencies beyond std. Not hot-path: runs once offline.

use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: {} <payload.f32> <gorder_map.u32> <K> <out.txt> [iters=10] [sample=100000] [seed=20261022]", a[0]);
        std::process::exit(2);
    }
    let payload = std::fs::read(&a[1]).expect("payload read");
    let map_raw = std::fs::read(&a[2]).expect("map read");
    let k: usize = a[3].parse().expect("K");
    let iters: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(10);
    let sample: usize = a.get(6).and_then(|s| s.parse().ok()).unwrap_or(100_000);
    let seed: u64 = a.get(7).and_then(|s| s.parse().ok()).unwrap_or(20261022);

    let dim = 128usize; // SIFT native payload; verified by size below
    let n = payload.len() / 4 / dim;
    assert_eq!(payload.len(), n * dim * 4, "payload size not a multiple of 128 f32 rows");
    assert_eq!(map_raw.len(), n * 4, "gorder map must be [N] u32");
    let row = |i: usize| -> &[f32] {
        let b = &payload[i * dim * 4..(i + 1) * dim * 4];
        unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, dim) }
    };

    // inverse map: payload id -> graph local index (newpos)
    let pos_of: Vec<u32> = {
        let mut v = vec![u32::MAX; n];
        for newpos in 0..n {
            let orig = u32::from_le_bytes(map_raw[newpos * 4..newpos * 4 + 4].try_into().unwrap());
            assert!((orig as usize) < n, "map out of range");
            v[orig as usize] = newpos as u32;
        }
        v
    };

    // deterministic xorshift64
    let mut rng = seed;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let sq = |x: &[f32], y: &[f32]| -> f32 {
        x.iter().zip(y.iter()).map(|(a, b)| {
            let d = a - b;
            d * d
        }).sum()
    };

    // k-means++ seeding over a small seed sample
    let seed_sample: Vec<usize> = (0..50_000.min(n)).map(|i| i * n / 50_000.min(n)).collect();
    let mut centers: Vec<Vec<f32>> = Vec::with_capacity(k);
    let c0 = seed_sample[(next() % seed_sample.len() as u64) as usize];
    centers.push(row(c0).to_vec());
    let mut min_d: Vec<f32> = seed_sample.iter().map(|&i| sq(row(i), &centers[0])).collect();
    while centers.len() < k {
        // weighted pick by min_d^2 (chi-square index), deterministic
        let total: f64 = min_d.iter().map(|&d| (d as f64) * (d as f64)).sum();
        let mut r = (next() as f64 / u64::MAX as f64) * total;
        let mut pick = seed_sample.len() - 1;
        for (j, &d) in min_d.iter().enumerate() {
            r -= (d as f64) * (d as f64);
            if r <= 0.0 {
                pick = j;
                break;
            }
        }
        let cnew = seed_sample[pick];
        centers.push(row(cnew).to_vec());
        if centers.len() == k {
            break;
        }
        for (j, &i) in seed_sample.iter().enumerate() {
            let d = sq(row(i), centers.last().unwrap());
            if d < min_d[j] {
                min_d[j] = d;
            }
        }
    }

    // Lloyd refinement over a deterministic sample
    let step = n / sample.max(1);
    let step = step.max(1);
    let samp: Vec<usize> = (0..n).step_by(step).take(sample).collect();
    let mut assign = vec![0u32; samp.len()];
    for it in 0..iters {
        // assignment
        for (si, &i) in samp.iter().enumerate() {
            let x = row(i);
            let mut best = 0usize;
            let mut bd = f32::INFINITY;
            for (c, cen) in centers.iter().enumerate() {
                let d = sq(x, cen);
                if d < bd {
                    bd = d;
                    best = c;
                }
            }
            assign[si] = best as u32;
        }
        // update = mean of assigned sample points
        let mut cnt = vec![0u64; k];
        let mut acc = vec![vec![0f64; dim]; k];
        for (si, &i) in samp.iter().enumerate() {
            let c = assign[si] as usize;
            cnt[c] += 1;
            let x = row(i);
            for (d, &v) in x.iter().enumerate() {
                acc[c][d] += v as f64;
            }
        }
        let mut moved = 0f64;
        for c in 0..k {
            if cnt[c] == 0 {
                continue;
            }
            for d in 0..dim {
                acc[c][d] /= cnt[c] as f64;
            }
            let mut m = 0f64;
            for d in 0..dim {
                let dd = acc[c][d] - centers[c][d] as f64;
                m += dd * dd;
            }
            moved += m.sqrt();
            centers[c] = acc[c].iter().map(|&v| v as f32).collect();
        }
        eprintln!("[gf_landmarks] iter {}: moved={:.3} sizes={:?}", it, moved,
            cnt.iter().map(|&c| c as usize).collect::<Vec<usize>>());
    }

    // snap each center to its nearest real payload point (search the sample;
    // a landmark must be an actual node). Cluster size decides output order.
    let mut cnt = vec![0u64; k];
    for &a2 in assign.iter() {
        cnt[a2 as usize] += 1;
    }
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&x, &y| cnt[y].cmp(&cnt[x]));

    let mut out = String::new();
    for &c in &order {
        let mut best = usize::MAX;
        let mut bd = f32::INFINITY;
        for &i in &samp {
            let d = sq(row(i), &centers[c]);
            if d < bd {
                bd = d;
                best = i;
            }
        }
        let gidx = pos_of[best];
        assert_ne!(gidx, u32::MAX, "landmark not in map");
        out.push_str(&format!("{}\n", gidx));
    }
    let mut f = std::fs::File::create(&a[4]).expect("out create");
    f.write_all(out.as_bytes()).expect("out write");
    eprintln!("[gf_landmarks] wrote {} landmarks (graph-local) -> {}", k, a[4]);
}
