// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer

// b27_codec_fidelity.rs — CODEC DUEL 1.5b gate 0 (REGISTRY_CODEC_20261020
// INTEGRITY gate): the new LIGHTFOOT 48B gather arms' scores vs their scalar
// references on >=10k lanes, BEFORE any timing. Pass bar: pearson >= 0.9999
// (max_abs reported either way).
//
//   rq1 mode: rq1_gather8 (arm A, 48B sign-bit rows) vs the banked batch
//             kernel rq1_batch32_disp over synthetic transposed blocks built
//             from the SAME gathered rows (the b27_lightfoot_fidelity shape).
//   pq mode:  pq_gather8 (arm B, crown's adc8 gather-ADC on the 48B PQ nibble
//             pack) vs the engine's scalar key() estimator (the naive LUT
//             reference, same per-doc ascending-subq summation).
//
// usage:
//   b27_codec_fidelity rq1 <codes.u8> <sv.f32> <norm.f32> <P.f32> <queries.f32> [n_lanes]
//   b27_codec_fidelity pq  <codes.u8> <cb.f32> <raw 0|1> <norm.f32> <P.f32> <queries.f32> [n_lanes]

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

fn report(tag: &str, lanes: usize, ref_dots: &[f32], got_dots: &[f32]) {
    let r = pearson(ref_dots, got_dots);
    let mut max_abs = 0f64;
    let mut bit_identical = 0u64;
    for i in 0..ref_dots.len() {
        let d = (ref_dots[i] as f64 - got_dots[i] as f64).abs();
        if d > max_abs { max_abs = d; }
        if ref_dots[i].to_bits() == got_dots[i].to_bits() { bit_identical += 1; }
    }
    let bar = 0.9999f64;
    eprintln!("[codec-fidelity:{tag}] lanes={lanes} bit_identical={}/{} ({:.2}%)",
        bit_identical, lanes, 100.0 * bit_identical as f64 / lanes as f64);
    eprintln!("[codec-fidelity:{tag}] pearson={:.8} max_abs={:.3e} (bar: pearson >= {bar})",
        r, max_abs);
    if r >= bar {
        eprintln!("=== CODEC FIDELITY PASS {tag} (pearson {r:.8} >= {bar}) ===");
    } else {
        eprintln!("=== CODEC FIDELITY FAIL {tag} (pearson {r:.8} < {bar}) — DO NOT TIME ===");
        std::process::exit(1);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: {} rq1 <codes.u8> <sv.f32> <norm.f32> <P.f32> <queries.f32> [n_lanes] \
                   | pq <codes.u8> <cb.f32> <raw 0|1> <norm.f32> <P.f32> <queries.f32> [n_lanes]",
            a[0]);
        std::process::exit(2);
    }
    let mode = a[1].clone();
    eprintln!("[codec-fidelity] PROTOCOL=b27-codec-fidelity-v1 mode={mode} argv={:?}",
        std::env::args().collect::<Vec<_>>());
    match mode.as_str() {
        "rq1" => {
            if a.len() < 7 {
                eprintln!("usage: {} rq1 <codes.u8> <sv.f32> <norm.f32> <P.f32> <queries.f32> [n_lanes]", a[0]);
                std::process::exit(2);
            }
            let codes = std::fs::read(&a[2]).expect("codes");
            let sv = read_f32(&a[3]);
            let nr = read_f32(&a[4]);
            let p = read_f32(&a[5]);
            let qbytes = std::fs::read(&a[6]).expect("queries");
            let want_lanes: usize = a.get(7).and_then(|s| s.parse().ok()).unwrap_or(10_240);
            let n = nr.len();
            assert_eq!(codes.len(), n * 48, "codes must be [N,48]");
            let engine = pams::rabitq::Rabitq::from_files(&codes, &sv, &nr, &p);
            let nq = qbytes.len() / (384 * 4);
            let mut ref_dots: Vec<f32> = Vec::with_capacity(want_lanes + 32);
            let mut got_dots: Vec<f32> = Vec::with_capacity(want_lanes + 32);
            let mut state = 0x9E37_79B9_7F4A_7C15u64;
            let mut next = move || {
                state ^= state << 13; state ^= state >> 7; state ^= state << 17; state
            };
            let mut lanes = 0usize;
            let mut groups = 0usize;
            while lanes < want_lanes {
                let qi = groups % nq;
                let q: Vec<f32> = qbytes[qi * 384 * 4..(qi + 1) * 384 * 4]
                    .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                let qq = engine.prep(&q);
                // 32 docs -> synthetic transposed block (the banked batch kernel's layout)
                let mut docs = [0u32; 32];
                for d in docs.iter_mut() { *d = (next() % n as u64) as u32; }
                let mut block = [0u8; 48 * 32];
                for g in 0..48 {
                    for lane in 0..32 {
                        block[g * 32 + lane] = codes[docs[lane] as usize * 48 + g];
                    }
                }
                let mut b32 = [0f32; 32];
                unsafe { pams::rabitq::rq1_batch32_disp(48, &block,
                    &qq.qp, qq.sum_qp[0], &mut b32, 384) };
                // the same 32 docs through the gather arm in chunks of 8
                for c in 0..4 {
                    let mut d8 = [0f32; 8];
                    let mut doc8 = [0u32; 8];
                    doc8.copy_from_slice(&docs[c * 8..c * 8 + 8]);
                    unsafe { pams::rabitq::rq1_gather8_disp(48, &codes,
                        &qq.qp, qq.sum_qp[0], &doc8, &mut d8, 384) };
                    for j in 0..8 {
                        ref_dots.push(b32[c * 8 + j]);
                        got_dots.push(d8[j]);
                    }
                }
                lanes += 32;
                groups += 1;
            }
            report("rq1-gather48", lanes, &ref_dots, &got_dots);
        }
        "pq" => {
            if a.len() < 8 {
                eprintln!("usage: {} pq <codes.u8> <cb.f32> <raw 0|1> <norm.f32> <P.f32> <queries.f32> [n_lanes]", a[0]);
                std::process::exit(2);
            }
            let codes = std::fs::read(&a[2]).expect("codes");
            let cb = read_f32(&a[3]);
            let raw = a[4] == "1";
            let nr = read_f32(&a[5]);
            let p = read_f32(&a[6]);
            let qbytes = std::fs::read(&a[7]).expect("queries");
            let want_lanes: usize = a.get(8).and_then(|s| s.parse().ok()).unwrap_or(10_240);
            let n = nr.len();
            assert_eq!(codes.len(), n * 48, "codes must be [N,48]");
            assert_eq!(cb.len(), 96 * 16 * 4, "codebook must be 96*16*4");
            let mut engine = pams::rabitq::Rabitq::from_files(&codes,
                &vec![1.0f32; n], &nr, &p);
            engine.set_pq(cb, raw);
            let nq = qbytes.len() / (384 * 4);
            let mut ref_dots: Vec<f32> = Vec::with_capacity(want_lanes + 32);
            let mut got_dots: Vec<f32> = Vec::with_capacity(want_lanes + 32);
            let mut state = 0x9E37_79B9_7F4A_7C15u64;
            let mut next = move || {
                state ^= state << 13; state ^= state >> 7; state ^= state << 17; state
            };
            let mut lanes = 0usize;
            let mut groups = 0usize;
            while lanes < want_lanes {
                let qi = groups % nq;
                let q: Vec<f32> = qbytes[qi * 384 * 4..(qi + 1) * 384 * 4]
                    .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                let qq = engine.prep(&q);
                let lut = qq.pq_lut().expect("pq lut");
                // chunks of 8 sampled docs: pq_gather8 vs the NAIVE LUT
                // reference — the registry's gate contract. The naive sum is
                // the exact estimator core of engine.key() (per-doc ascending
                // subq, crown packed4 nibbles), minus the rank affine map.
                for _c in 0..4 {
                    let mut d8 = [0f32; 8];
                    let mut doc8 = [0u32; 8];
                    for j in 0..8 {
                        doc8[j] = (next() % n as u64) as u32;
                        let row = &codes[doc8[j] as usize * 48..doc8[j] as usize * 48 + 48];
                        let mut dot = 0f32;
                        for t in 0..48usize {
                            let b = row[t];
                            dot += lut[2 * t * 16 + (b & 0x0F) as usize];
                            dot += lut[(2 * t + 1) * 16 + (b >> 4) as usize];
                        }
                        ref_dots.push(dot);
                    }
                    unsafe { pams::rabitq::pq_gather8(&codes, lut, &doc8, &mut d8) };
                    for j in 0..8 { got_dots.push(d8[j]); }
                }
                lanes += 32;
                groups += 1;
            }
            report("pq-gather48", lanes, &ref_dots, &got_dots);
        }
        other => {
            eprintln!("=== CODEC FIDELITY HARD FAIL: unknown mode {other} (want rq1|pq) ===");
            std::process::exit(2);
        }
    }
}
