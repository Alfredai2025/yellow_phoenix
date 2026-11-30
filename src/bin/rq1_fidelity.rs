// SPDX-License-Identifier: AGPL-3.0-or-later
// rq1_fidelity.rs — BUILDER BLOCK 23 (D2): 1-bit YPT1 batch-kernel fidelity
// check. For random corpus nodes laid out as a synthetic 1536B block (32
// lanes = the same node repeated), compares rq1_batch32's dot against the
// engine's own scalar key() (inverted: dot = (nr2 - key) / (k_inv * nr_q)).
// Also times the kernel. Real assets, no graph needed.

fn read_f32(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).expect(path);
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let d = if a.len() > 1 { a[1].clone() } else { "/Users/mac/yp_ann/data/step4".into() };
    let codes = std::fs::read(format!("{d}/rabitq_codes_m1.u8")).expect("codes");
    let sv = read_f32(&format!("{d}/rabitq_sv_m1.f32"));
    let nr = read_f32(&format!("{d}/rabitq_norm_m1.f32"));
    let p = read_f32(&format!("{d}/rabitq_P_m1.f32"));
    let n = nr.len();
    let mut engine = pams::rabitq::Rabitq::from_files(&codes, &sv, &nr, &p);
    engine.set_rv_theory();

    // query prep from a real corpus row as a fake query
    let mut q = [0f32; 384];
    for j in 0..384 { q[j] = codes[12345 * 48 + j % 48] as f32 / 255.0 - 0.5; }
    let qq = engine.prep(&q);
    let nr_q = qq.nr_q;
    eprintln!("[rq1_fidelity] n={} nr_q={:.4} sum_qp={:+.6} kernel=neon(aarch64)/scalar",
        n, nr_q, qq.sum_qp[0]);

    // k_inv recompute (mirror of from_files m==1)
    let k_inv: Vec<f32> = nr.iter().zip(sv.iter()).map(|(&a, &b)| 2.0 * a / b).collect();

    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut max_rel = 0f32; // max ABS err
    let trials = 64;
    let mut block = [0u8; 1536];
    let mut nodes = [0usize; 32];
    for t in 0..trials {
        // DISTINCT node per lane (the real YPT1 pairing pattern) — a
        // same-node block cannot catch cross-lane mask bugs (2026-10-19).
        for lane in 0..32 {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17;
            nodes[lane] = (state % n as u64) as usize;
            for g in 0..48 { block[g * 32 + lane] = codes[nodes[lane] * 48 + g]; }
        }
        let mut dots = [0f32; 32];
        unsafe { pams::rabitq::rq1_batch32(&block, &qq.qp, qq.sum_qp[0], &mut dots) };
        for lane in 0..32 {
            let node = nodes[lane];
            let key = engine.key(node, &qq);
            let dot_expect = (nr[node] * nr[node] - key) / (k_inv[node] * nr_q);
            // ABS error is the meaningful metric (both sides sum in f32; the
            // kernel sums dim-ascending, key() bit-descending within a byte —
            // rel error explodes only when the divisor dot is ~0).
            let abs_e = (dots[lane] - dot_expect).abs();
            if abs_e > max_rel { max_rel = abs_e; }
            if t < 2 && lane < 4 {
                eprintln!("[rq1_fidelity] lane{} node {} kernel_dot {:+.8} key-derived {:+.8} abs {:.2e}",
                    lane, node, dots[lane], dot_expect, abs_e);
            }
        }
    }
    eprintln!("[rq1_fidelity] {} trials x 32 lanes, max ABS err {:.3e} (2-bit kernel ref class 6.5e-5)", trials, max_rel);
    assert!(max_rel < 5e-5, "rq1_batch32 diverges from scalar key()");

    // timing: synthetic block, many reps
    let t0 = std::time::Instant::now();
    let reps = 20000;
    let mut sink = [0f32; 32];
    for _ in 0..reps {
        unsafe { pams::rabitq::rq1_batch32(&block, &qq.qp, qq.sum_qp[0], &mut sink) };
    }
    let ns = t0.elapsed().as_nanos() as f64 / reps as f64;
    println!("{{\"kernel_ns_per_block\":{:.1},\"lanes\":32,\"bytes_per_block\":1536,\"trials\":{},\"max_rel\":{:.3e}}}",
        ns, trials, max_rel);
    println!("=== RQ1 FIDELITY PASS ===");
}
