// glove_vibe.rs — OFFICIAL-PROTOCOL runner (2026-12-02, pre-registered in
// COUNCIL_NIGHT_20261202.md): the VIBE measurement core replicated for the
// glove 2-bit engine so tonight's winners are banked on the official
// protocol, not our gate.
//
// REPLICATED from vibe/runner.py run_individual_query + results.py:
//   - per-query timing: prepare UNTIMED -> perf_counter around the full
//     answer-producing section (rotate + LUT prep + walk + exact rerank +
//     top-100 selection) -> results read UNTIMED
//   - full-set runs x N; per run search_time = MEAN per-query latency,
//     qps = 1/search_time; BEST_QPS = max over runs (their best-of-N)
//   - k=100 answer = exact-f32-reranked top-100 of the walk pool (the crown
//     entry's RERANK=1 pattern; raw-space L2 = the gt basis)
// SKIPPED (documented): apptainer container (env pinning only), serve-pipe
// IPC (~20-50us vs ~35-50ms queries ~0.1%), numa pinning, ef ladder sweep.
//
// Arms via the same env as glove_serve: GLOVE_ROW64 / GLOVE_HEAP4 /
// GLOVE_COLOC=<path> / GLOVE_NO_HP / GLOVE_NO_PF. Arm 2 only.
// usage: glove_vibe <arm:2> <ef> <nq> <runs> [data_dir]

use std::fs;
use std::time::Instant;

use pams::glove2_kernel::{build_lv2, greedy2, greedy2_h4, greedy2c, greedy2c_h4, Coloc2, Kernel2, BYTES2};
use pams::glove4_kernel::{advise_huge, parse_meta, select_kern, set_hugepages, Kern, Visited, DQ};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: {} <arm:2> <ef> <nq> <runs> [data_dir]", args[0]);
        std::process::exit(2);
    }
    let arm: u32 = args[1].parse().expect("arm");
    assert_eq!(arm, 2, "glove_vibe: arm 2 only (the board arm)");
    let ef: usize = args[2].parse().expect("ef");
    let nq_req: usize = args[3].parse().expect("nq");
    let runs: usize = args[4].parse().expect("runs");
    let d = args.get(5).map(|s| s.as_str()).unwrap_or("/data/glove_probe/data");
    const K: usize = 100; // official count

    let hp = std::env::var("GLOVE_NO_HP").map(|v| v != "1").unwrap_or(true);
    let pf = std::env::var("GLOVE_NO_PF").map(|v| v != "1").unwrap_or(true);
    set_hugepages(hp);
    let row64 = std::env::var("GLOVE_ROW64").map(|v| v == "1").unwrap_or(false);
    let heap4 = std::env::var("GLOVE_HEAP4").map(|v| v == "1").unwrap_or(false);
    let coloc_path = std::env::var("GLOVE_COLOC").ok();
    let kern: Kern = select_kern();
    eprintln!(
        "[glove_vibe] OFFICIAL-PROTOCOL arm=2 ef={} nq={} runs={} k={} kernel={} hp={} pf={} row64={} heap4={} coloc={:?}",
        ef, nq_req, runs, K, kern.name(), hp, pf, row64, heap4, coloc_path
    );

    // ---- untimed load phase (their fit/build phase) ----
    let graw = fs::read(format!("{}/graph_glove.ypfl", d)).expect("graph");
    let g = pams::glove4_kernel::load_graph(&graw).expect("parse graph");
    let codes = fs::read(format!("{}/codes2bit_glove.u8", d)).expect("codes");
    assert_eq!(codes.len(), g.n * BYTES2);
    let dn2raw = fs::read(format!("{}/dec_norm2_glove.f32", d)).expect("dn2");
    let dn2: Vec<f32> = dn2raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    advise_huge(&codes);
    advise_huge(&dn2);
    let meta = fs::read_to_string(format!("{}/est_meta_glove.json", d)).expect("meta");
    let (mu, sigma) = parse_meta(&meta).expect("parse meta");
    // raw queries + rotation P + precomputed rotated (tripwire reference)
    let qraw_b = fs::read(format!("{}/queries_glove.f32", d)).expect("raw queries");
    let nq_total = qraw_b.len() / (DQ * 4);
    let nq = nq_req.min(nq_total);
    let rotp_b = fs::read(format!("{}/rot_P_glove.f32", d)).expect("rot_P");
    assert_eq!(rotp_b.len(), DQ * DQ * 4, "rot_P size");
    let rotq_ref = fs::read(format!("{}/rot_queries_glove_f64.bin", d)).expect("rot queries ref");
    let rotqn2_ref = fs::read(format!("{}/rot_qn2_glove_f64.bin", d)).expect("rot qn2 ref");
    let gtraw = fs::read(format!("{}/gt100_glove.u32", d)).expect("gt");
    // payload (raw space, f32) for the exact rerank — mmap (untimed phase)
    let payload_file = fs::File::open(format!("{}/payload_glove.f32", d)).expect("payload");
    let payload: memmap2::Mmap = unsafe { memmap2::Mmap::map(&payload_file).expect("mmap payload") };
    assert_eq!(payload.len(), g.n * DQ * 4, "payload size");
    let coloc: Option<Coloc2> = coloc_path.as_deref().map(|p| {
        let raw = fs::read(p).expect("GLOVE_COLOC read");
        let c = Coloc2::parse(raw, &g, &codes, &dn2).unwrap_or_else(|e| {
            eprintln!("=== GLOVE_COLOC TRIPWIRE FAIL: {e} ===");
            std::process::exit(2);
        });
        advise_huge(&c.raw);
        eprintln!("[glove_vibe] COLOC ARMED: {} ({}MB, k={}, tripwire PASSED)", p, c.raw.len() >> 20, c.k);
        c
    });

    // rotation helpers (f64 accumulate — tripwire-verified below)
    let pf32: Vec<f32> = rotp_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let rotate = |q: &[f32]| -> (Vec<f64>, f64) {
        let mut qr = vec![0f64; DQ];
        for dd in 0..DQ {
            let mut s = 0f64;
            for j in 0..DQ {
                s += q[j] as f64 * pf32[dd * DQ + j] as f64;
            }
            qr[dd] = s;
        }
        let mut qn2 = 0f64;
        for &v in qr.iter() {
            qn2 += v * v;
        }
        (qr, qn2)
    };
    // TRIPWIRE: my rotation must reproduce the campaign's precomputed file
    {
        let q0: Vec<f32> = qraw_b[0..DQ * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let (qr, qn2) = rotate(&q0);
        let mut mx = 0f64;
        for dd in 0..DQ {
            let r = f64::from_le_bytes(rotq_ref[dd * 8..dd * 8 + 8].try_into().unwrap());
            mx = mx.max((qr[dd] - r).abs());
        }
        let qn2r = f64::from_le_bytes(rotqn2_ref[0..8].try_into().unwrap());
        assert!(mx < 1e-9, "rotation tripwire FAIL: max diff {mx}");
        assert!((qn2 - qn2r).abs() < 1e-6, "qn2 tripwire FAIL: {qn2} vs {qn2r}");
        eprintln!("[glove_vibe] rotation tripwire PASSED (max diff {mx:.2e}, qn2 match)");
    }

    // query slices (raw f32) — marshalled untimed per query, like prepare_query
    let qraw: Vec<f32> = qraw_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();

    // kernels
    let codes64: Option<Vec<u8>> = if row64 && coloc.is_none() {
        let mut v = vec![0u8; g.n * 64];
        for i in 0..g.n {
            v[i * 64..i * 64 + BYTES2].copy_from_slice(&codes[i * BYTES2..(i + 1) * BYTES2]);
            v[i * 64 + BYTES2..i * 64 + BYTES2 + 4].copy_from_slice(&dn2[i].to_le_bytes());
        }
        advise_huge(&v);
        Some(v)
    } else {
        None
    };
    let mut k2 = if codes64.is_none() {
        Some(Kernel2::<BYTES2, false>::new(&codes, &dn2, build_lv2(&mu, &sigma)))
    } else {
        None
    };
    let mut k2p = codes64
        .as_ref()
        .map(|c| Kernel2::<64, true>::new(c, &dn2, build_lv2(&mu, &sigma)));
    let mut visited = Visited::new(g.n);

    // exact f32 rerank (raw space = gt basis; the crown entry's RERANK=1
    // pattern). f32 arithmetic, ascending-d2 selection of the top-K.
    let rerank = |q: &[f32], pool: &[u32]| -> Vec<(f32, u32)> {
        let mut scored: Vec<(f32, u32)> = Vec::with_capacity(pool.len());
        for &id in pool.iter() {
            let base = id as usize * DQ * 4;
            // SAFETY: mmap len asserted == n*DQ*4 and id < n (walk invariant);
            // rows are 4-byte aligned (800B stride) and the file is f32 LE
            // (x86_64 LE host).
            let row: &[f32] = unsafe {
                std::slice::from_raw_parts(payload.as_ptr().add(base) as *const f32, DQ)
            };
            let mut s = 0f32;
            for j in 0..DQ {
                let df = row[j] - q[j];
                s += df * df;
            }
            scored.push((s, id));
        }
        scored
    };

    let mut ans_fnv: u64 = 0xcbf2_9ce4_8422_2325;
    let mut best_qps = 0f64;
    let mut best_search_ms = f64::INFINITY;
    let (mut rec_ret, mut rec_pool, mut rec_est) = (0f64, 0f64, 0f64);

    for run in 1..=runs {
        let mut lat_ms: Vec<f64> = Vec::with_capacity(nq);
        for qi in 0..nq {
            let q = &qraw[qi * DQ..(qi + 1) * DQ];
            let t0 = Instant::now();
            // ---- TIMED: rotate + prep + walk + rerank + top-100 ----
            let (qr, qn2) = rotate(q);
            let w = if let Some(cl) = coloc.as_ref() {
                let k = k2.as_mut().unwrap();
                k.prep(&qr);
                visited.clear();
                if heap4 {
                    greedy2c_h4(&g, k, cl, qn2, ef, &mut visited, kern, pf)
                } else {
                    greedy2c(&g, k, cl, qn2, ef, &mut visited, kern, pf)
                }
            } else if let Some(k) = k2.as_mut() {
                k.prep(&qr);
                visited.clear();
                if heap4 {
                    greedy2_h4(&g, k, qn2, ef, &mut visited, kern, pf)
                } else {
                    greedy2(&g, k, qn2, ef, &mut visited, kern, pf)
                }
            } else {
                let k = k2p.as_mut().unwrap();
                k.prep(&qr);
                visited.clear();
                if heap4 {
                    greedy2_h4(&g, k, qn2, ef, &mut visited, kern, pf)
                } else {
                    greedy2(&g, k, qn2, ef, &mut visited, kern, pf)
                }
            };
            let scored = rerank(q, &w.pool);
            let mut idx: Vec<usize> = (0..scored.len()).collect();
            let take = K.min(idx.len());
            idx.select_nth_unstable_by(take - 1, |&a, &b| scored[a].0.total_cmp(&scored[b].0));
            idx.truncate(take);
            let top: Vec<u32> = idx.iter().map(|&i| scored[i].1).collect();
            // ---- UNTIMED: record ----
            lat_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            let gt: Vec<u32> = (0..K)
                .map(|j| u32::from_le_bytes(gtraw[(qi * K + j) * 4..(qi * K + j) * 4 + 4].try_into().unwrap()))
                .collect();
            if run == 1 {
                rec_ret += top.iter().filter(|id| gt.contains(id)).count() as f64 / K as f64;
                rec_pool += w.pool.iter().filter(|id| gt.contains(id)).count() as f64 / K as f64;
                // est-key top-100 (rerank-less information point)
                let mut kidx: Vec<usize> = (0..w.pool.len()).collect();
                let ktake = K.min(kidx.len());
                kidx.select_nth_unstable_by(ktake - 1, |&a, &b| {
                    w.pool_keys[a].total_cmp(&w.pool_keys[b])
                });
                kidx.truncate(ktake);
                rec_est += kidx
                    .iter()
                    .filter(|&&i| gt.contains(&w.pool[i]))
                    .count() as f64
                    / K as f64;
            }
            let mut ids = top.clone();
            ids.sort_unstable();
            for &id in ids.iter() {
                ans_fnv ^= id as u64;
                ans_fnv = ans_fnv.wrapping_mul(0x0000_0100_0000_01b3);
            }
            ans_fnv ^= w.evals;
            ans_fnv = ans_fnv.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let search_ms = lat_ms.iter().sum::<f64>() / nq as f64;
        let qps = 1e3 / search_ms;
        if qps > best_qps {
            best_qps = qps;
            best_search_ms = search_ms;
        }
        println!(
            "[glove_vibe] run {}/{}: mean-latency={:.3}ms qps={:.2} (nq={}, 1 thread)",
            run, runs, search_ms, qps, nq
        );
    }

    println!(
        "[glove_vibe] BEST_QPS={:.2} (best_search_time={:.3}ms; official 1/mean-latency, best-of-{})",
        best_qps, best_search_ms, runs
    );
    println!(
        "[glove_vibe] recall@{} returned(exact-rerank, OFFICIAL basis)={:.5} pool-recall(E12 basis)={:.5} estkey-top{}(no-rerank, info)={:.5}",
        K,
        rec_ret / nq as f64,
        rec_pool / nq as f64,
        K,
        rec_est / nq as f64
    );
    println!("[glove_vibe] answer-fnv={:016x} (returned top-100 ids + evals, all runs)", ans_fnv);
}
