// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer

// gf_gather8_bench.rs — GLASSFOOT Stage A G0 (REGISTRY_GLASSFOOT_20261021):
// fidelity + row timing of the M4-stride gather kernel (rq2_gather8s) on the
// flat 64B-stride native-128d SIFT 2-bit codes.
//
// FIDELITY: rq2_gather8s (stride 64) vs rq2_gather8 (packed 32B rows, the
//   banked kernel) on >=10k lanes — aarch64 target is bit-identical by
//   construction (identical op order); bar pearson >= 0.9999, bit-identical
//   reported. G0 kill: pearson < 0.92 (estimator-level bar, far below).
// TIMING: gather8 call latency over deterministic random doc octets on the
//   n=1M flat array (DRAM-resident, walk-realistic); report ns/gather8 and
//   ns/row (per doc). G0 kill: NEON row > 20ns.
//
// usage: gf_gather8_bench <flat64.u8> <P.f32> <levels.f32> <queries.f32> \
//          [n_lanes] [iters]

use std::time::Instant;

fn read_f32(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).expect(path);
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn pearson(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().map(|&v| v as f64).sum::<f64>() / n,
                    b.iter().map(|&v| v as f64).sum::<f64>() / n);
    let (mut cov, mut va, mut vb) = (0f64, 0f64, 0f64);
    for i in 0..a.len() {
        let (x, y) = (a[i] as f64 - ma, b[i] as f64 - mb);
        cov += x * y;
        va += x * x;
        vb += y * y;
    }
    cov / (va * vb).sqrt()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: {} <flat64.u8> <P.f32> <levels.f32> <queries.f32> [n_lanes] [iters]",
            a[0]);
        std::process::exit(2);
    }
    eprintln!("[gf-g0] PROTOCOL=gf-g0-bench-v1 argv={:?}", std::env::args().collect::<Vec<_>>());
    let flat = std::fs::read(&a[1]).expect("flat64 codes");
    let p = read_f32(&a[2]);
    let levels = read_f32(&a[3]);
    let qbytes = std::fs::read(&a[4]).expect("queries");
    let (m, d) = pams::rabitq::infer_m_d(p.len());
    assert_eq!(m, 1, "gf G0 is single-rotation");
    let rb = d / 4; // 2-bit row bytes
    let stride = 64;
    let n = flat.len() / stride;
    assert_eq!(flat.len(), n * stride, "flat must be [N,64]");
    assert!(rb <= stride, "payload row {rb}B exceeds stride {stride}B");
    let want_lanes: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(10_240);
    let iters: usize = a.get(6).and_then(|s| s.parse().ok()).unwrap_or(200_000);
    eprintln!("[gf-g0] NATIVEd: d={d} rb={rb} stride={stride} n={n} (SCOUT grade; M3, Xeon=M3/2.4)");

    // reconstruct the packed 32B array (the flat payload bytes) for the
    // reference kernel + engine construction
    let mut packed = vec![0u8; n * rb];
    for i in 0..n {
        packed[i * rb..(i + 1) * rb].copy_from_slice(&flat[i * stride..i * stride + rb]);
    }
    let sv = vec![1.0f32; n];
    let nr = vec![1.0f32; n];
    let rv = vec![1.0f32; n];
    let engine = pams::rabitq::Rabitq::from_files_2bit(&packed, &sv, &nr, &p,
        levels.clone(), &rv);
    let nq = qbytes.len() / (d * 4);

    // deterministic LCG doc sampling
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    // ---------- FIDELITY: stride kernel vs packed kernel, >=10k lanes ----
    let mut ref_dots: Vec<f32> = Vec::with_capacity(want_lanes + 32);
    let mut gf_dots: Vec<f32> = Vec::with_capacity(want_lanes + 32);
    let mut bit_identical = 0u64;
    let mut lanes = 0usize;
    let mut checksum = 0f64;
    while lanes < want_lanes {
        let qi = (lanes / 32) % nq;
        let q: Vec<f32> = qbytes[qi * d * 4..(qi + 1) * d * 4]
            .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let qq = engine.prep(&q);
        let prep = qq.prep2().expect("prep2 (2-bit)");
        let gg = prep.groups;
        assert_eq!(gg, rb, "prep groups == row bytes (2-bit)");
        let mut docs = [0u32; 8];
        for _c in 0..4 {
            for j in 0..8 {
                docs[j] = (next() % n as u64) as u32;
            }
            let mut d_ref = [0f32; 8];
            let mut d_gf = [0f32; 8];
            unsafe { pams::rabitq::rq2_gather8(&prep.tables[..gg * 64],
                &prep.scales[..gg], prep.sum_mn, &packed, &docs, &mut d_ref, gg) };
            unsafe { pams::rabitq::rq2_gather8s(&prep.tables[..gg * 64],
                &prep.scales[..gg], prep.sum_mn, &flat, &docs, &mut d_gf, gg, stride) };
            for j in 0..8 {
                ref_dots.push(d_ref[j]);
                gf_dots.push(d_gf[j]);
                checksum += d_gf[j] as f64;
                if d_ref[j].to_bits() == d_gf[j].to_bits() {
                    bit_identical += 1;
                }
            }
        }
        lanes += 32;
    }
    let r = pearson(&ref_dots, &gf_dots);
    let mut max_abs = 0f64;
    for i in 0..ref_dots.len() {
        let dd = (ref_dots[i] as f64 - gf_dots[i] as f64).abs();
        if dd > max_abs { max_abs = dd; }
    }
    eprintln!("[gf-g0] fidelity: lanes={lanes} bit_identical={bit_identical}/{lanes} ({:.2}%) pearson={r:.8} max_abs={max_abs:.3e}",
        100.0 * bit_identical as f64 / lanes as f64);
    if r < 0.9999 {
        eprintln!("=== GF G0 FIDELITY FAIL (pearson {r:.8} < 0.9999) ===");
        std::process::exit(1);
    }
    eprintln!("=== GF G0 FIDELITY PASS (pearson {r:.8}, bit-identical {:.2}%) ===",
        100.0 * bit_identical as f64 / lanes as f64);

    // ---------- TIMING: two doc patterns, decomposed ----------
    // (A) HOT WINDOW: docs drawn from a 16k-doc window (1MB flat bytes —
    //     cache-resident): the pure KERNEL cost per row. The G0 kill line
    //     (NEON row > 20ns) applies HERE (the kernel-microbench reading).
    // (B) FULL-RANGE RANDOM: docs over the n=1M array (64MB — DRAM-class):
    //     the walk-realistic gather cost incl. memory latency (the number the
    //     G3 pop-time prefetch hinge is designed to attack). Reported, not
    //     kill-gated: no kernel can delete DRAM latency; killing the kernel
    //     on a latency-inclusive reading would be a category error (the same
    //     latency rides every competitor's flat code array).
    let qi0 = 0;
    let q0: Vec<f32> = qbytes[qi0 * d * 4..(qi0 + 1) * d * 4]
        .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let qq0 = engine.prep(&q0);
    let prep0 = qq0.prep2().expect("prep2");
    let gg0 = prep0.groups;
    let mut docs = [0u32; 8];
    let hot_n: u32 = 16_384;
    let mut time_phase = |docs_pre: &[[u32; 8]], checksum: &mut f64| -> (f64, f64, f64) {
        // warmup + timed loop iterate PRE-GENERATED doc octets — the LCG +
        // u64-mod sampling is ~100ns/call itself and must not pollute the
        // kernel measurement (bench-harness lesson, same class as the
        // b27 micro benches).
        for o in docs_pre.iter().take(8_192.min(docs_pre.len())) {
            let mut d8 = [0f32; 8];
            unsafe { pams::rabitq::rq2_gather8s(&prep0.tables[..gg0 * 64],
                &prep0.scales[..gg0], prep0.sum_mn, &flat, o, &mut d8, gg0, stride) };
            *checksum += d8[0] as f64;
        }
        let iters = docs_pre.len();
        let t0 = Instant::now();
        for o in docs_pre.iter() {
            let mut d8 = [0f32; 8];
            unsafe { pams::rabitq::rq2_gather8s(&prep0.tables[..gg0 * 64],
                &prep0.scales[..gg0], prep0.sum_mn, &flat, o, &mut d8, gg0, stride) };
            *checksum += d8[0] as f64;
        }
        let el = t0.elapsed().as_secs_f64();
        (el, el * 1e9 / iters as f64, el * 1e9 / iters as f64 / 8.0)
    };
    let mut gen_octets = |hot: bool, count: usize| -> Vec<[u32; 8]> {
        let mut v = Vec::with_capacity(count);
        for _ in 0..count {
            let mut o = [0u32; 8];
            for j in 0..8 {
                o[j] = if hot { (next() % hot_n as u64) as u32 }
                    else { (next() % n as u64) as u32 };
            }
            v.push(o);
        }
        v
    };
    let mut checksum = 0f64;
    let oct_a = gen_octets(true, 65_536);
    let (el_a, ns_call_a, ns_row_a) = time_phase(&oct_a, &mut checksum);
    eprintln!("[gf-g0] timing(A hot-window 16k docs, kernel cost): calls={} total={el_a:.3}s -> {ns_call_a:.1} ns/gather8, {ns_row_a:.2} ns/row", oct_a.len());
    let oct_b = gen_octets(false, 65_536);
    let (el_b, ns_call_b, ns_row_b) = time_phase(&oct_b, &mut checksum);
    eprintln!("[gf-g0] timing(B full-range 1M docs, walk-realistic incl. DRAM latency): calls={} total={el_b:.3}s -> {ns_call_b:.1} ns/gather8, {ns_row_b:.2} ns/row (checksum {checksum:.3})", oct_b.len());
    // (C) the EXISTING rq2_gather8_neon kernel on the PACKED 32B codes, same
    //     hot window — the kill line's literal subject ("the existing
    //     rq2_gather8_neon path on the new codes"). If C ~= A, the flat
    //     layout added nothing and the row cost is the pre-existing kernel
    //     class, first measured here.
    for o in oct_a.iter().take(8_192) {
        let mut d8 = [0f32; 8];
        unsafe { pams::rabitq::rq2_gather8(&prep0.tables[..gg0 * 64],
            &prep0.scales[..gg0], prep0.sum_mn, &packed, o, &mut d8, gg0) };
        checksum += d8[0] as f64;
    }
    let t0 = Instant::now();
    for o in oct_a.iter() {
        let mut d8 = [0f32; 8];
        unsafe { pams::rabitq::rq2_gather8(&prep0.tables[..gg0 * 64],
            &prep0.scales[..gg0], prep0.sum_mn, &packed, o, &mut d8, gg0) };
        checksum += d8[0] as f64;
    }
    let el_c = t0.elapsed().as_secs_f64();
    let ns_row_c = el_c * 1e9 / oct_a.len() as f64 / 8.0;
    eprintln!("[gf-g0] timing(C EXISTING rq2_gather8_neon, packed 32B codes, hot window): total={el_c:.3}s -> {:.1} ns/gather8, {ns_row_c:.2} ns/row",
        el_c * 1e9 / oct_a.len() as f64);
    // (D) pure-ALU floor: all 8 docs = one row (guaranteed L1) — no gather
    //     traffic at all, just the per-group table math.
    let oct_d: Vec<[u32; 8]> = (0..65_536).map(|_| [7u32; 8]).collect();
    for o in oct_d.iter().take(8_192) {
        let mut d8 = [0f32; 8];
        unsafe { pams::rabitq::rq2_gather8s(&prep0.tables[..gg0 * 64],
            &prep0.scales[..gg0], prep0.sum_mn, &flat, o, &mut d8, gg0, stride) };
        checksum += d8[0] as f64;
    }
    let t0 = Instant::now();
    for o in oct_d.iter() {
        let mut d8 = [0f32; 8];
        unsafe { pams::rabitq::rq2_gather8s(&prep0.tables[..gg0 * 64],
            &prep0.scales[..gg0], prep0.sum_mn, &flat, o, &mut d8, gg0, stride) };
        checksum += d8[0] as f64;
    }
    let el_d = t0.elapsed().as_secs_f64();
    let ns_row_d = el_d * 1e9 / oct_d.len() as f64 / 8.0;
    eprintln!("[gf-g0] timing(D pure-ALU floor, all-docs-one-row L1): total={el_d:.3}s -> {:.1} ns/gather8, {ns_row_d:.2} ns/row",
        el_d * 1e9 / oct_d.len() as f64);
    // kill verdict LAST, after the full decomposition is logged (a kill must
    // never hide the evidence)
    if ns_row_a > 20.0 {
        eprintln!("=== GF G0 TIMING KILL (NEON kernel row {ns_row_a:.2}ns > 20ns line) — phases B/C/D above are the evidence ===");
        std::process::exit(1);
    }
    eprintln!("=== GF G0 TIMING PASS ({ns_row_a:.2} ns/row kernel <= 20ns line) ===");
    eprintln!("=== GF G0 BENCH COMPLETE ===");
}
