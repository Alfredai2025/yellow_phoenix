// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer

// b27_lightfoot_fidelity.rs — LIGHTFOOT gate 0 (REGISTRY_LIGHTFOOT_20261020
// INTEGRITY gate): the gather-ADC kernel's scores vs the batch kernel's
// scores on >=10k lanes, BEFORE any timing. Pass bar: pearson >= 0.9999
// (max_abs reported either way; the aarch64 target is bit-identical by
// construction — this gate proves it on real data).
//
// usage: b27_lightfoot_fidelity <codes.u8> <sv.f32> <norm.f32> <P.f32> \
//          <levels.f32> <queries.f32> [n_lanes]
//
// Method: for each of the first Q queries (engine.prep -> the REAL RqPrep
// the walk uses), sample deterministic 32-doc lane groups; score them with
// (a) rq2_batch32 (the batch dispatcher — NEON on aarch64, the champion's
// kernel) over a synthetic transposed block built from the flat rows, and
// (b) rq2_gather8 over the same docs. Compare lane by lane.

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
    if a.len() < 6 {
        eprintln!("usage: {} <codes.u8> <sv.f32> <norm.f32> <P.f32> <levels.f32> <queries.f32> [n_lanes]",
            a[0]);
        std::process::exit(2);
    }
    eprintln!("[lf-fidelity] PROTOCOL=b27-lightfoot-fidelity-v1 argv={:?}",
        std::env::args().collect::<Vec<_>>());
    let codes = std::fs::read(&a[1]).expect("codes");
    let sv = read_f32(&a[2]);
    let nr = read_f32(&a[3]);
    let p = read_f32(&a[4]);
    let levels = read_f32(&a[5]);
    assert_eq!(levels.len(), 4, "fidelity gate is 2-bit-only (registry phase 1)");
    let qbytes = std::fs::read(&a[6]).expect("queries");
    let want_lanes: usize = a.get(7).and_then(|s| s.parse().ok()).unwrap_or(10_240);
    let n = nr.len();
    assert_eq!(codes.len(), n * 96, "codes must be [N,96]");
    let engine = pams::rabitq::Rabitq::from_files_2bit(&codes, &sv, &nr, &p,
        levels.to_vec(), &vec![1.0f32; n]);

    let nq = qbytes.len() / (384 * 4);
    let mut batch_dots: Vec<f32> = Vec::with_capacity(want_lanes + 32);
    let mut gather_dots: Vec<f32> = Vec::with_capacity(want_lanes + 32);
    let mut bit_identical = 0u64;
    let mut lanes = 0usize;
    // deterministic LCG for doc sampling (no RNG dependency)
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut groups = 0usize;
    while lanes < want_lanes {
        let qi = groups % nq;
        let q: Vec<f32> = qbytes[qi * 384 * 4..(qi + 1) * 384 * 4]
            .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let qq = engine.prep(&q);
        let prep = qq.prep2().expect("prep2 (2-bit)");
        // 32 docs -> synthetic transposed block (the batch kernel's layout)
        let mut docs = [0u32; 32];
        for d in docs.iter_mut() {
            *d = (next() % n as u64) as u32;
        }
        let mut block = [0u8; 96 * 32];
        for g in 0..96 {
            for lane in 0..32 {
                block[g * 32 + lane] = codes[docs[lane] as usize * 96 + g];
            }
        }
        let mut b32 = [0f32; 32];
        unsafe { pams::rabitq::rq2_batch32(&prep.tables, &prep.scales, prep.sum_mn,
            &block, &mut b32) };
        // same 32 docs through the gather kernel in chunks of 8
        for c in 0..4 {
            let mut d8 = [0f32; 8];
            let mut doc8 = [0u32; 8];
            doc8.copy_from_slice(&docs[c * 8..c * 8 + 8]);
            unsafe { pams::rabitq::rq2_gather8(&prep.tables[..96 * 64],
                &prep.scales[..96], prep.sum_mn, &codes, &doc8, &mut d8, 96) };
            for j in 0..8 {
                batch_dots.push(b32[c * 8 + j]);
                gather_dots.push(d8[j]);
                if b32[c * 8 + j].to_bits() == d8[j].to_bits() {
                    bit_identical += 1;
                }
            }
        }
        lanes += 32;
        groups += 1;
    }
    let r = pearson(&batch_dots, &gather_dots);
    let mut max_abs = 0f64;
    for i in 0..batch_dots.len() {
        let d = (batch_dots[i] as f64 - gather_dots[i] as f64).abs();
        if d > max_abs { max_abs = d; }
    }
    let bar = 0.9999f64;
    eprintln!("[lf-fidelity] lanes={} groups={} queries_used={} bit_identical={}/{} ({:.2}%)",
        lanes, groups, (groups - 1).min(nq - 1) + 1, bit_identical, lanes,
        100.0 * bit_identical as f64 / lanes as f64);
    eprintln!("[lf-fidelity] pearson={:.8} max_abs={:.3e} (bar: pearson >= {bar})",
        r, max_abs);
    if r >= bar {
        eprintln!("=== LIGHTFOOT FIDELITY PASS (pearson {r:.8} >= {bar}) ===");
    } else {
        eprintln!("=== LIGHTFOOT FIDELITY FAIL (pearson {r:.8} < {bar}) — DO NOT TIME ===");
        std::process::exit(1);
    }
}
