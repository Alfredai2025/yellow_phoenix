// SPDX-License-Identifier: AGPL-3.0-or-later
// bit_gate.rs — THE COUNCIL RECALL GATE (BUILD PIVOT go/no-go, 2026-10-15).
// Paired run on the EXISTING yahoo graph (topology shared, both engines):
//   control: FloatHNSW (f32 nav, frozen engine, YPFL v2 graph)
//   bit:     BitHNSW (Hamming nav on 512-bit sign codes, query rotated with
//            the council recipe, seed-materialized sidecar)
// Both exact-verify top-200 on the raw payload (the oath applies to both).
// Verdict per council: |recall_bit - recall_f32| <= 0.005 at EVERY ef tier
// 16..512 on 150 queries. Any tier fails -> exact numbers reported, no patching.
// Usage: bit_gate <codes.u8> <signs.f32> <payload.f32> <gt100.npy> <graph.bin> [nq] [d]
// Env:   YP_COUNT_HOPS=1 (per-engine hop counters), YP_VERIFY (default 200)

use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 {
        eprintln!("usage: bit_gate <codes.u8> <signs.f32> <payload.f32> <gt100.npy> <graph.bin> [nq] [d]");
        std::process::exit(2);
    }
    let nq: usize = a.get(6).map(|s| s.parse().unwrap_or(150)).unwrap_or(150);
    assert!(nq > 0, "nq must be > 0"); // 2026-11-11 council guard (gate seat F15)
    let d: usize = a.get(7).map(|s| s.parse().unwrap_or(384)).unwrap_or(384);
    let kk: usize = std::env::var("YP_K").ok().and_then(|v| v.parse().ok()).unwrap_or(100);
    // YP_CAND: walk candidate count returned for verification (pool-depth
    // sweeps; ef per tier is max(tier, cand) internally).
    let cand: usize = std::env::var("YP_CAND").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
    let vlim: usize = std::env::var("YP_VERIFY").ok().and_then(|v| v.parse().ok()).unwrap_or(cand);
    // YP_EFS: comma-separated ef ladder override (default 16..512).
    let ef_ladder: Vec<usize> = std::env::var("YP_EFS").map(|s|
        s.split(',').filter_map(|t| t.trim().parse().ok()).collect()
    ).unwrap_or_else(|_| vec![16, 32, 64, 128, 256, 512]);
    assert!(!ef_ladder.is_empty(), "YP_EFS parsed to an EMPTY ef ladder"); // 2026-11-11 council guard (gate seat F5)

    let codes = std::fs::read(&a[1]).expect("codes.u8");
    let payload: Vec<f32> = std::fs::read(&a[3]).expect("payload").chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(payload.len() % d, 0);
    let n = payload.len() / d;

    let rot = pams::bit_hnsw::BitRotator::load(&a[2]).expect("signs sidecar");

    // corpus self-check (the day-one invariant, council member 1's
    // acceptance condition): rotating recon4b row i must reproduce codes row
    // i with Hamming 0. Usage: YP_ROT_CHECK=corpus YP_ROT_SRC=<recon.f32>
    // [YP_ROT_N=<rows, default 16>]
    if std::env::var("YP_ROT_CHECK").as_deref() == Ok("corpus") {
        let src = std::env::var("YP_ROT_SRC").expect("YP_ROT_SRC=<recon.f32> required");
        let rows: usize = std::env::var("YP_ROT_N").ok()
            .and_then(|v| v.parse().ok()).unwrap_or(16);
        let raw = std::fs::read(&src).expect("recon f32");
        let recon: Vec<f32> = raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert!(recon.len() % d == 0, "recon dims");
        let nrows = recon.len() / d;
        let mut bad = 0;
        let pick: Vec<usize> = (0..rows).map(|i| i * 9973 % nrows).collect();
        for &i in &pick {
            let bits = rot.rotate_sign(&recon[i * d..(i + 1) * d]);
            let file_row = &codes[i * 64..(i + 1) * 64];
            let mut ham = 0u32;
            for w in 0..8 {
                let fw = u64::from_be_bytes(file_row[w * 8..w * 8 + 8].try_into().unwrap());
                ham += (fw ^ bits[w]).count_ones();
            }
            if ham != 0 { bad += 1; }
            println!("[ROTCHECK] corpus row {i}: hamming {ham} {}", if ham == 0 { "OK" } else { "MISMATCH" });
        }
        println!("[ROTCHECK] CORPUS {}", if bad == 0 { "ALL OK" } else { "FAILED" });
        return;
    }

    // rotation cross-check mode: print Rust-rotated query codes as hex for
    // comparison against pack_bits1.py's recipe (bit-exactness check).
    if std::env::var("YP_ROT_CHECK").is_ok() {
        let qb = std::fs::read(&a[4].replace(".npy", ".queries.f32")).expect("queries");
        let qrow = d * 4;
        let nq_check: usize = std::env::var("YP_ROT_CHECK").ok()
            .and_then(|v| v.parse().ok()).unwrap_or(3);
        for j in 0..nq_check.min(1000) {
            let q: Vec<f32> = qb[j * qrow..(j + 1) * qrow].chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let bits = rot.rotate_sign(&q);
            let hex: String = bits.iter().map(|w| format!("{w:016x}")).collect();
            println!("[ROTCHECK] q{j} {hex}");
        }
        return;
    }

    // gt100 npy (i64), same reader as ypc_v1
    let gb = std::fs::read(&a[4]).expect("gt");
    let hlen = u16::from_le_bytes(gb[8..10].try_into().unwrap()) as usize;
    let off = 10 + hlen;
    let mut gt: Vec<Vec<i64>> = (0..nq).map(|j| (0..100)
        .map(|k| i64::from_le_bytes(gb[off + (j * 100 + k) * 8..off + (j * 100 + k) * 8 + 8].try_into().unwrap()))
        .collect()).collect();
    let qpath = a[4].replace(".npy", ".queries.f32");
    let qb = std::fs::read(&qpath).unwrap_or_else(|_| {
        eprintln!("need {qpath} (nq x {d} f32 queries)");
        std::process::exit(2);
    });
    let qrow = d * 4;
    let queries: Vec<Vec<f32>> = (0..nq).map(|j| qb[j * qrow..(j + 1) * qrow]
        .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()).collect();
    // gt rows sorted by true L2 on payload (identical to ypc_v1 protocol)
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
    println!("[GATE] n={} d={} nq={} k={} verify-limit={} (gt rows sorted)", n, d, nq, kk, vlim);

    // ---- control: frozen f32 engine on the existing graph ----
    // YP_SKIP_CTRL=1: bit-only sweep mode (control numbers already banked;
    // skips the 4-minute f32 load). Control row prints as "-".
    let skip_ctrl = std::env::var("YP_SKIP_CTRL").map(|v| v == "1").unwrap_or(false);
    let t0 = Instant::now();
    let mut control_opt = if skip_ctrl { None } else {
        Some(pams::float_hnsw::FloatHNSW::load(&a[5]).expect("control graph load"))
    };
    if let Some(c) = &control_opt {
        println!("[GATE] control graph loaded ({} nodes) [{:.1}s]", c.len(), t0.elapsed().as_secs_f64());
    }

    // ---- bit engine: same topology, 1-bit codes ----
    let t1 = Instant::now();
    let mut bit = pams::bit_hnsw::BitHNSW::from_codes(&codes);
    bit.load_ypfl(&a[5]).expect("bit topology load");
    println!("[GATE] bit engine loaded ({} nodes) [{:.1}s]", bit.len(), t1.elapsed().as_secs_f64());

    let hops_on = std::env::var("YP_COUNT_HOPS").map(|v| v == "1").unwrap_or(false);
    // 2026-11-11 council guard (gate seat F4): diluted timing lines self-mark.
    let tv = if hops_on { " TIMING-VOID" } else { "" };
    let mut all_pass = true;

    println!("[GATE] === ef ladder (paired, single thread) ===");
    for &ef in &ef_ladder {
        if let Some(c) = control_opt.as_mut() { c.set_ef_search(ef); }
        bit.set_ef_search(ef);

        // control row
        pams::float_hnsw::reset_hop_stats();
        let t0 = Instant::now();
        let mut hits = 0u64;
        let (rc, wc, hc, ec) = if let Some(c) = control_opt.as_mut() {
            for j in 0..nq {
                let res = c.search(&queries[j], cand);
                let res = &res[..res.len().min(vlim)];
                let mut scored: Vec<(f32, i64)> = res.iter().map(|&(id, _)| {
                    let base = id as usize * d;
                    (l2_exact(&queries[j], &payload[base..base + d]), id as i64)
                }).collect();
                scored.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
                let topk: std::collections::HashSet<i64> = scored.into_iter().take(kk).map(|(_, id)| id).collect();
                hits += gt[j].iter().take(kk).filter(|&&g| topk.contains(&g)).count() as u64;
            }
            let wc = t0.elapsed().as_secs_f64();
            let rc = hits as f64 / nq as f64 / kk as f64;
            let (hc, ec, _pc) = pams::float_hnsw::read_hop_stats();
            (rc, wc, hc, ec)
        } else { (f64::NAN, 0.0, 0, 0) };

        // bit row (queries rotated once per query, outside the timing? NO —
        // rotation is part of the engine's per-query cost; inside the timing,
        // exactly like the f32 engine pays its decode).
        pams::float_hnsw::reset_hop_stats();
        let t1 = Instant::now();
        let mut hits = 0u64;
        for j in 0..nq {
            let qbits = rot.rotate_sign(&queries[j]);
            let res = bit.search(&qbits, cand);
            let res = &res[..res.len().min(vlim)];
            let mut scored: Vec<(f32, i64)> = res.iter().map(|&(id, _)| {
                let base = id as usize * d;
                (l2_exact(&queries[j], &payload[base..base + d]), id as i64)
            }).collect();
            scored.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
            let topk: std::collections::HashSet<i64> = scored.into_iter().take(kk).map(|(_, id)| id).collect();
            hits += gt[j].iter().take(kk).filter(|&&g| topk.contains(&g)).count() as u64;
        }
        let wb = t1.elapsed().as_secs_f64();
        let rb = hits as f64 / nq as f64 / kk as f64;
        let (hb, eb, _pb) = pams::float_hnsw::read_hop_stats();

        let delta = rb - rc;
        let pass = !skip_ctrl && delta.abs() <= 0.005;
        if !skip_ctrl && !pass { all_pass = false; }
        let hopstr = if hops_on {
            format!(" | hops ctrl={:.0}n/{:.0}e bit={:.0}n/{:.0}e",
                    hc as f64 / nq as f64, ec as f64 / nq as f64,
                    hb as f64 / nq as f64, eb as f64 / nq as f64)
        } else { String::new() };
        let ctrl_str = if skip_ctrl {
            format!("f32 recall=- (skipped)")
        } else {
            format!("f32 recall={:.4} {:.2}ms ~{:>5.0} QPS", rc, wc / nq as f64 * 1e3, nq as f64 / wc)
        };
        println!("[GATE]{} ef={:>3}: {} | bit recall={:.4} {:.2}ms ~{:>5.0} QPS | d={:+.4} {} {}",
                 tv, ef, ctrl_str,
                 rb, wb / nq as f64 * 1e3, nq as f64 / wb,
                 delta, if pass { "PASS" } else { "FAIL" }, hopstr);
    }
    println!("[GATE] VERDICT: {}", if skip_ctrl {
        "SWEEP MODE (control skipped) — bit rows above"
    } else if all_pass && !skip_ctrl {
        "GATE PASSED — every ef tier within 0.005; the 1-bit walk is real"
    } else {
        "GATE FAILED — at least one tier outside 0.005; exact numbers above, no patching"
    });
    println!("[GATE] DONE");
}

/// Exact L2 on raw payload (the verify oath; same math as ypc_v1's
/// pams::crown::l2_exact_pub — kept local so the gate has no crown dependency).
#[inline]
fn l2_exact(q: &[f32], v: &[f32]) -> f32 {
    let mut s = 0f32;
    for i in 0..q.len() {
        let d = v[i] - q[i];
        s += d * d;
    }
    s
}
