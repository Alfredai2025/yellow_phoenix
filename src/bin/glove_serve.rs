// glove_serve.rs — serving-grade glove walk harness (both arms, engine build).
// Single ef per invocation; multi-pass warm protocol: pass 1 = warm (excluded),
// passes 2..N = measured. Reports steady-state QPS, per-query p50/p99 latency,
// ns/eval, recall (bit-exact walks; recall identical every pass).
//
// Usage: glove_serve <arm:2|4> <ef> <nq> [passes] [data_dir]
//   e.g.: glove_serve 4 4700 1000 3
// Env: GLOVE2_KERNEL / GLOVE4_KERNEL = scalar|avx2|avx512 (default autodetect).

use std::fs;
use std::time::Instant;

use pams::glove2_kernel::{build_lv2, greedy2, Kernel2, BYTES2};
use pams::glove4_kernel::{
    advise_huge, build_lv, greedy, load_graph, parse_meta, select_kern, set_hugepages, Kernel,
    Kern, Visited, BYTES, DQ,
};

struct Query {
    qp: Vec<f64>,
    qn2: f64,
}

fn percentile(sorted_ms: &[f64], p: f64) -> f64 {
    if sorted_ms.is_empty() {
        return f64::NAN;
    }
    let rank = ((p / 100.0) * sorted_ms.len() as f64).ceil() as usize;
    sorted_ms[rank.max(1).min(sorted_ms.len()) - 1]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: glove_serve <arm:2|4> <ef> <nq> [passes] [margin] [data_dir]");
        std::process::exit(2);
    }
    let arm: u32 = args[1].parse().expect("arm must be 2 or 4");
    assert!(arm == 2 || arm == 4, "arm must be 2 or 4");
    let ef: usize = args[2].parse().expect("ef");
    let nq_req: usize = args[3].parse().expect("nq");
    let passes: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
    let margin: f64 = args
        .get(5)
        .and_then(|s| s.parse().ok())
        .or_else(|| std::env::var("GLOVE4_MARGIN").ok().and_then(|s| s.parse().ok()))
        .unwrap_or(0.0);
    let d = args.get(6).map(|s| s.as_str()).unwrap_or("/root/glove_probe/data");
    assert!(passes >= 1, "passes >= 1");
    if arm == 2 && margin != 0.0 {
        eprintln!("[glove_serve] WARNING: margin is arm-4 only in the engine; ignoring for arm 2");
    }
    let hp = std::env::var("GLOVE_NO_HP").map(|v| v != "1").unwrap_or(true);
    let pf = std::env::var("GLOVE_NO_PF").map(|v| v != "1").unwrap_or(true);
    set_hugepages(hp);

    let env_key = if arm == 2 { "GLOVE2_KERNEL" } else { "GLOVE4_KERNEL" };
    let kern = match std::env::var(env_key).as_deref() {
        Ok("scalar") => Kern::Scalar,
        Ok("avx2") => Kern::Avx2,
        Ok("avx512") => Kern::Avx512,
        Ok(other) => panic!("bad {}={}", env_key, other),
        Err(_) => select_kern(),
    };
    eprintln!(
        "[glove_serve] arm={} ef={} nq={} passes={} margin={} kernel={} hp={} pf={} data={}",
        arm, ef, nq_req, passes, margin, kern.name(), hp, pf, d
    );

    eprintln!("[glove_serve] loading graph...");
    let graw = fs::read(format!("{}/graph_glove.ypfl", d)).expect("read graph");
    let g = load_graph(&graw).expect("parse graph");
    eprintln!("[glove_serve] n={} medoid={} edges={}", g.n, g.medoid, g.to.len());

    let codes = fs::read(format!(
        "{}/{}",
        d,
        if arm == 2 { "codes2bit_glove.u8" } else { "codes4bit_glove.u8" }
    ))
    .expect("codes");
    let cbytes = if arm == 2 { BYTES2 } else { BYTES };
    assert_eq!(codes.len(), g.n * cbytes);
    let dn2raw = fs::read(format!("{}/dec_norm2_glove.f32", d)).expect("dn2");
    let dn2: Vec<f32> = dn2raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    advise_huge(&codes);
    advise_huge(&dn2);
    let qraw = fs::read(format!("{}/rot_queries_glove_f64.bin", d)).expect("queries");
    let qn2raw = fs::read(format!("{}/rot_qn2_glove_f64.bin", d)).expect("qn2");
    let gtraw = fs::read(format!("{}/gt100_glove.u32", d)).expect("gt");
    let meta = fs::read_to_string(format!("{}/est_meta_glove.json", d)).expect("est_meta");
    let (mu, sigma) = parse_meta(&meta).expect("parse meta");

    let nq_total = qraw.len() / (DQ * 8);
    let nq = nq_req.min(nq_total);
    let queries: Vec<Query> = (0..nq)
        .map(|qi| Query {
            qp: (0..DQ)
                .map(|j| f64::from_le_bytes(qraw[(qi * DQ + j) * 8..(qi * DQ + j) * 8 + 8].try_into().unwrap()))
                .collect(),
            qn2: f64::from_le_bytes(qn2raw[qi * 8..qi * 8 + 8].try_into().unwrap()),
        })
        .collect();

    let mut k4 = if arm == 4 { Some(Kernel::new(&codes, &dn2, build_lv(&mu, &sigma))) } else { None };
    let mut k2 = if arm == 2 { Some(Kernel2::new(&codes, &dn2, build_lv2(&mu, &sigma))) } else { None };
    let mut visited = Visited::new(g.n);

    let mut lat_ms: Vec<f64> = Vec::with_capacity(nq * passes.saturating_sub(1));
    let (mut wall_meas, mut evals_meas, mut rec_meas, mut n_meas) = (0.0f64, 0u64, 0.0f64, 0usize);

    for pass in 1..=passes {
        let measured = passes >= 2 && pass > 1;
        let t0 = Instant::now();
        let (mut rec_sum, mut evals_sum) = (0.0f64, 0u64);
        for qi in 0..nq {
            let q = &queries[qi];
            let tq = Instant::now();
            let w = if arm == 2 {
                let k = k2.as_mut().unwrap();
                k.prep(&q.qp);
                visited.clear();
                greedy2(&g, k, q.qn2, ef, &mut visited, kern, pf)
            } else {
                let k = k4.as_mut().unwrap();
                k.prep(&q.qp);
                visited.clear();
                greedy(&g, k, q.qn2, ef, &mut visited, kern, false, margin, pf)
            };
            if measured {
                lat_ms.push(tq.elapsed().as_secs_f64() * 1e3);
            }
            let gt: Vec<u32> = (0..100)
                .map(|j| u32::from_le_bytes(gtraw[(qi * 100 + j) * 4..(qi * 100 + j) * 4 + 4].try_into().unwrap()))
                .collect();
            let hits = w.pool.iter().filter(|id| gt.contains(id)).count();
            rec_sum += hits as f64 / 100.0;
            evals_sum += w.evals;
        }
        let dt = t0.elapsed().as_secs_f64();
        if measured {
            wall_meas += dt;
            evals_meas += evals_sum;
            rec_meas += rec_sum;
            n_meas += 1;
            println!(
                "[glove_serve] pass {}/{}: R@100={:.5} evals={:.0} ({:.1}s)",
                pass,
                passes,
                rec_sum / nq as f64,
                evals_sum as f64 / nq as f64,
                dt
            );
        } else {
            println!(
                "[glove_serve] pass {}/{} WARM: {}q in {:.1}s (excluded)",
                pass, passes, nq, dt
            );
        }
    }

    if n_meas > 0 {
        lat_ms.sort_unstable_by(|a, b| a.total_cmp(b));
        let qps = (nq * n_meas) as f64 / wall_meas;
        let ns_per_eval = wall_meas * 1e9 / evals_meas as f64;
        println!(
            "[glove_serve] STEADY arm={} ef={}: qps={:.1} p50={:.2}ms p99={:.2}ms ns/eval={:.1} R@100={:.5} evals={:.0} (passes 2..{}, nq={}, 1 thread)",
            arm,
            ef,
            qps,
            percentile(&lat_ms, 50.0),
            percentile(&lat_ms, 99.0),
            ns_per_eval,
            rec_meas / (nq * n_meas) as f64,
            evals_meas as f64 / (nq * n_meas) as f64,
            passes,
            nq
        );
    } else {
        println!("[glove_serve] no measured passes (passes=1 is warm-only; use passes>=2 for steady state)");
    }
}
