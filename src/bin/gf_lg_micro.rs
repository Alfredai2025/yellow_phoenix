// SPDX-License-Identifier: AGPL-3.0-or-later
// gf_lg_micro.rs — LEECH-GOLAY L1 STAGE: per-query quantizer decode-cost
// micro-bench (the exact nearest-point encode a query would pay in the
// prep phase). SCOUT (M3 Pro single core; Xeon-equiv = /2.4, silicon
// asterisk per campaign rule).
//
// usage: gf_lg_micro <queries.f32> <o_norm.f32> <scale_idx 0..4> [reps]

#[path = "../gf_lg.rs"]
mod gf_lg;

use gf_lg::*;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(args.len() >= 4, "usage: gf_lg_micro <queries.f32> <o_norm.f32> <scale_idx> [reps]");
    let qpath = &args[1];
    let opath = &args[2];
    let si: usize = args[3].parse().unwrap();
    let reps: usize = if args.len() > 4 { args[4].parse().unwrap() } else { 3 };
    let scale = [0.5f32, 0.70710678, 1.0, 1.41421356, 2.0][si];

    let qbytes = std::fs::metadata(qpath).unwrap().len();
    let nq = (qbytes / (128 * 4)) as usize;
    let mut q = vec![0f32; nq * 128];
    {
        use std::io::Read;
        let mut f = std::fs::File::open(qpath).unwrap();
        f.read_exact(unsafe {
            std::slice::from_raw_parts_mut(q.as_mut_ptr() as *mut u8, q.len() * 4)
        })
        .unwrap();
    }
    // o_norm rows reused as query-like inputs (already in the quantizer basis)
    let mut o = vec![0f32; 1000 * 128];
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(opath).unwrap();
        f.seek(SeekFrom::Start((12345 * 128 * 4) as u64)).unwrap();
        f.read_exact(unsafe {
            std::slice::from_raw_parts_mut(o.as_mut_ptr() as *mut u8, o.len() * 4)
        })
        .unwrap();
    }

    let g = GolaySet::new();
    let words = g.words;
    let compact = golay_compact(&words);
    let h8 = h8_words();

    let mut times = Vec::new();
    for rep in 0..reps {
        let t = Instant::now();
        let mut acc = 0u64;
        let mut check = 0f64;
        // decode every query (unit-normalize like the query path would)
        for qi in 0..nq {
            let row = &q[qi * 128..qi * 128 + 128];
            let mut norm = 0f32;
            for i in 0..128 {
                norm += row[i] * row[i];
            }
            let inv = 1.0 / norm.sqrt().max(1e-12);
            let mut y = [0f32; 24];
            let mut tot_e = 0f64;
            // NOTE: the true query path also rotates by P^T and divides by
            // sigma (a 128x128 matvec ~5us, the same cost the champion's
            // prep pays) -- this bench isolates the LATTICE DECODE on top.
            for b in 0..5usize {
                for i in 0..24 {
                    y[i] = row[b * 24 + i] * inv;
                }
                let (ci, z, e) = encode_golay_block(&y, scale, &words, &compact);
                acc = acc.wrapping_add(ci as u64);
                tot_e += e as f64;
            }
            let mut y8 = [0f32; 8];
            for i in 0..8 {
                y8[i] = row[120 + i] * inv;
            }
            let (ci, _z, e) = encode_e8_block(&y8, scale, &h8);
            acc = acc.wrapping_add(ci as u64);
            tot_e += e as f64;
            check += tot_e;
        }
        let el = t.elapsed();
        times.push(el.as_nanos() as f64 / nq as f64);
        println!(
            "[gf_lg micro] rep {}: {:.0} ns/query ({} queries, {:.2}s) acc={} check={:.3}",
            rep,
            times[times.len() - 1],
            nq,
            el.as_secs_f64(),
            acc,
            check
        );
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = times[times.len() / 2];
    println!(
        "=== GF_LG MICRO (SCOUT M3*, Xeon=/2.4): scale_idx={} s={}: median {:.0} ns/query, min {:.0}, max {:.0} ===",
        si, scale, med, times[0], times[times.len() - 1]
    );
    // prep-budget context: campaign CELL#5 prep ~6.4-6.6 us/vector
    println!(
        "=== GF_LG MICRO vs PREP BUDGET: {:.1}x the ~6.5us prep class (single exact decode, no smart decoder) ===",
        med / 6500.0
    );
}
