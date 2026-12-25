// SPDX-License-Identifier: AGPL-3.0-or-later
// rq1_fidelity_g.rs — SIZE-DIAL 1b (b27, 2026-10-20): sub-48B 1-bit
// batch-kernel fidelity check. For random corpus rows laid out as a
// synthetic transposed block at the lane width (32 distinct lanes), compares
// rq1_batch32_disp (aarch64 NEON via the const-generic kernel; scalar
// elsewhere) against (a) the arch-neutral scalar reference rq1_batch32_scalar_g
// and (b) the engine's own scalar key() inverted through the admit formula
// (dot = (nr2 - key) / (k_inv * nr_q)) — the end-to-end prep/key/kernel
// consistency the walk relies on. Real assets, no graph needed.
//
// Usage: rq1_fidelity_g <codes.u8> <sv.f32> <nr.f32> <P.f32> <subrank.u32> <lane_bytes>

fn read_f32(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).expect(path);
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 7 {
        eprintln!("usage: rq1_fidelity_g <codes.u8> <sv.f32> <nr.f32> <P.f32> <subrank.u32> <lane_bytes>");
        std::process::exit(2);
    }
    eprintln!("[rq1_fidelity_g] SIZE-DIAL 1b fidelity argv={:?}", &a[1..]);
    let lane_bytes: usize = a[6].parse().expect("lane_bytes");
    assert!(matches!(lane_bytes, 24 | 32 | 40),
        "rq1_fidelity_g is the SUB-width check (24/32/40); the 48B arm is rq1_fidelity");
    let codes = std::fs::read(&a[1]).expect("codes");
    let sv = read_f32(&a[2]);
    let nr = read_f32(&a[3]);
    let p = read_f32(&a[4]);
    let raw_rank = std::fs::read(&a[5]).expect("subrank");
    let rank: Vec<u32> = raw_rank.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let n = nr.len();
    assert_eq!(codes.len(), n * lane_bytes, "codes n*row mismatch");
    assert_eq!(rank.len(), lane_bytes * 8, "subrank len != lane_bytes*8");

    let mut engine = pams::rabitq::Rabitq::from_files(&codes, &sv, &nr, &p);
    engine.set_rv_theory();
    engine.set_sub_rank(rank.clone());

    // query prep from real corpus code bytes as a fake query (same class as
    // rq1_fidelity — exercises the permuted prep path)
    let mut q = [0f32; 384];
    for j in 0..384 { q[j] = codes[12345 * lane_bytes + j % lane_bytes] as f32 / 255.0 - 0.5; }
    let qq = engine.prep(&q);
    let nr_q = qq.nr_q;
    assert_eq!(qq.qp.len(), lane_bytes * 8, "permuted qp length != stored dims");
    eprintln!("[rq1_fidelity_g] n={} lane_bytes={} k={} nr_q={:.4} sum_qp_stored={:+.6}",
        n, lane_bytes, rank.len(), nr_q, qq.sum_qp[0]);

    let k_inv: Vec<f32> = nr.iter().zip(sv.iter()).map(|(&a, &b)| 2.0 * a / b).collect();

    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut max_kernel_err = 0f32; // disp (NEON) vs scalar reference
    let mut max_key_err = 0f32;    // disp vs engine scalar key() inverted
    let trials = 64;
    let mut block = vec![0u8; lane_bytes * 32];
    let mut nodes = [0usize; 32];
    for t in 0..trials {
        // DISTINCT node per lane (the real pairing pattern — a same-node
        // block cannot catch cross-lane mask bugs, 2026-10-19 lesson)
        for lane in 0..32 {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17;
            nodes[lane] = (state % n as u64) as usize;
            for g in 0..lane_bytes {
                block[g * 32 + lane] = codes[nodes[lane] * lane_bytes + g];
            }
        }
        let mut dots = [0f32; 32];
        unsafe { pams::rabitq::rq1_batch32_disp(lane_bytes, &block, &qq.qp, qq.sum_qp[0], &mut dots, 384) };
        // arch-neutral scalar reference (the x86 ground-truth arm)
        let mut dots_ref = [0f32; 32];
        match lane_bytes {
            40 => pams::rabitq::rq1_batch32_scalar_g::<40>(
                block.as_slice().try_into().unwrap(), &qq.qp, qq.sum_qp[0], &mut dots_ref, 384),
            32 => pams::rabitq::rq1_batch32_scalar_g::<32>(
                block.as_slice().try_into().unwrap(), &qq.qp, qq.sum_qp[0], &mut dots_ref, 384),
            24 => pams::rabitq::rq1_batch32_scalar_g::<24>(
                block.as_slice().try_into().unwrap(), &qq.qp, qq.sum_qp[0], &mut dots_ref, 384),
            _ => unreachable!(),
        }
        for lane in 0..32 {
            let node = nodes[lane];
            let e_kernel = (dots[lane] - dots_ref[lane]).abs();
            if e_kernel > max_kernel_err { max_kernel_err = e_kernel; }
            let key = engine.key(node, &qq);
            let dot_expect = (nr[node] * nr[node] - key) / (k_inv[node] * nr_q);
            let e_key = (dots[lane] - dot_expect).abs();
            if e_key > max_key_err { max_key_err = e_key; }
            if t < 2 && lane < 4 {
                eprintln!("[rq1_fidelity_g] lane{} node {} kernel {:+.8} scalar {:+.8} key-derived {:+.8} abs(k/s) {:.2e}/{:.2e}",
                    lane, node, dots[lane], dots_ref[lane], dot_expect, e_kernel, e_key);
            }
        }
    }
    eprintln!("[rq1_fidelity_g] {} trials x 32 lanes: max ABS err kernel-vs-scalar {:.3e}, kernel-vs-key {:.3e} (48B ref class: 1e-7)",
        trials, max_kernel_err, max_key_err);
    assert!(max_kernel_err < 5e-5, "rq1_batch32_disp diverges from the scalar reference");
    assert!(max_key_err < 5e-5, "rq1_batch32_disp diverges from engine key()");

    // timing: synthetic block, many reps
    let t0 = std::time::Instant::now();
    let reps = 20000;
    let mut sink = [0f32; 32];
    for _ in 0..reps {
        unsafe { pams::rabitq::rq1_batch32_disp(lane_bytes, &block, &qq.qp, qq.sum_qp[0], &mut sink, 384) };
    }
    let ns = t0.elapsed().as_nanos() as f64 / reps as f64;
    println!("{{\"kernel_ns_per_block\":{:.1},\"lanes\":32,\"bytes_per_block\":{},\"trials\":{},\"max_kernel_err\":{:.3e},\"max_key_err\":{:.3e}}}",
        ns, lane_bytes * 32, trials, max_kernel_err, max_key_err);
    println!("=== RQ1 FIDELITY G PASS (lane_bytes={}) ===", lane_bytes);
}
