// glove4_sweep.rs — engine-side 4-bit glove walk sweep (single thread).
// Loads the YPFL v3 graph + codes4bit and runs the same protocol as the
// validated standalone bench (/data/glove_probe/glove4): recall@100, pops,
// evals, ns/eval, single-thread QPS per ef.
//
// Usage: glove4_sweep [efs_csv] [nq] [data_dir]
//   defaults: efs=1536,2048,3072  nq=500  data_dir=/data/glove_probe/data
// Env: GLOVE4_KERNEL=scalar|avx2|avx512 (default autodetect),
//      GLOVE4_FAST=1 (pair-add accumulator; NOT bit-exact; experiment only).

use std::fs;
use std::time::Instant;

use pams::glove4_kernel::{
    build_lv, greedy, load_graph, parse_meta, select_kern, set_hugepages, Kernel, Kern, Visited,
    BYTES, DQ,
};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let efs: Vec<usize> = args
        .get(1)
        .map(|s| s.as_str())
        .unwrap_or("1536,2048,3072")
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();
    let nq: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(500);
    let d = args.get(3).map(|s| s.as_str()).unwrap_or("/data/glove_probe/data");

    let fast = std::env::var("GLOVE4_FAST").map(|v| v == "1").unwrap_or(false);
    let pf = std::env::var("GLOVE_NO_PF").map(|v| v != "1").unwrap_or(true);
    set_hugepages(std::env::var("GLOVE_NO_HP").map(|v| v != "1").unwrap_or(true));
    let kern = match std::env::var("GLOVE4_KERNEL").as_deref() {
        Ok("scalar") => Kern::Scalar,
        Ok("avx2") => Kern::Avx2,
        Ok("avx512") => Kern::Avx512,
        Ok(other) => panic!("bad GLOVE4_KERNEL={}", other),
        Err(_) => select_kern(),
    };
    eprintln!(
        "[glove4_sweep] kernel={}{}",
        kern.name(),
        if fast { " FAST(pair-add, non-exact)" } else { "" }
    );

    eprintln!("[glove4_sweep] loading graph...");
    let graw = fs::read(format!("{}/graph_glove.ypfl", d)).expect("read graph");
    let g = load_graph(&graw).expect("parse graph");
    eprintln!(
        "[glove4_sweep] n={} medoid={} edges={} (4-bit arm)",
        g.n,
        g.medoid,
        g.to.len()
    );

    let codes = fs::read(format!("{}/codes4bit_glove.u8", d)).expect("codes");
    assert_eq!(codes.len(), g.n * BYTES);
    let dn2raw = fs::read(format!("{}/dec_norm2_glove.f32", d)).expect("dn2");
    let dn2: Vec<f32> = dn2raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let qraw = fs::read(format!("{}/rot_queries_glove_f64.bin", d)).expect("queries");
    let qn2raw = fs::read(format!("{}/rot_qn2_glove_f64.bin", d)).expect("qn2");
    let gtraw = fs::read(format!("{}/gt100_glove.u32", d)).expect("gt");
    let meta = fs::read_to_string(format!("{}/est_meta_glove.json", d)).expect("est_meta");
    let (mu, sigma) = parse_meta(&meta).expect("parse meta");
    let lv = build_lv(&mu, &sigma);

    let mut kern_state = Kernel::new(&codes, &dn2, lv);
    let mut visited = Visited::new(g.n);
    let nq_total = qraw.len() / (DQ * 8);
    let nq = nq.min(nq_total);

    for &ef in &efs {
        let t0 = Instant::now();
        let (mut rec_sum, mut pops_sum, mut evals_sum) = (0.0f64, 0u64, 0u64);
        for qi in 0..nq {
            let qp: Vec<f64> = (0..DQ)
                .map(|j| f64::from_le_bytes(qraw[(qi * DQ + j) * 8..(qi * DQ + j) * 8 + 8].try_into().unwrap()))
                .collect();
            let qn2 = f64::from_le_bytes(qn2raw[qi * 8..qi * 8 + 8].try_into().unwrap());
            kern_state.prep(&qp);
            visited.clear();
            let w = greedy(&g, &kern_state, qn2, ef, &mut visited, kern, fast, 0.0, pf);
            let gt: Vec<u32> = (0..100)
                .map(|j| u32::from_le_bytes(gtraw[(qi * 100 + j) * 4..(qi * 100 + j) * 4 + 4].try_into().unwrap()))
                .collect();
            let hits = w.pool.iter().filter(|id| gt.contains(id)).count();
            rec_sum += hits as f64 / 100.0;
            pops_sum += w.pops;
            evals_sum += w.evals;
        }
        let dt = t0.elapsed().as_secs_f64();
        let ns_per_eval = dt * 1e9 / evals_sum as f64;
        println!(
            "ef={}: R@100={:.5} pops={:.0} evals={:.0} ({:.1}s, {:.1} ns/eval, {:.1} qps, 1 thread)",
            ef,
            rec_sum / nq as f64,
            pops_sum as f64 / nq as f64,
            evals_sum as f64 / nq as f64,
            dt,
            ns_per_eval,
            nq as f64 / dt
        );
    }
}
