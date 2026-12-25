// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer
//
// step4_tripwire.rs — RaBitQ re-encode bit-agreement tripwire (DAY 1, council
// build list §6 v2, item 12). Re-encodes sampled payload rows through the
// Rust f32 path (center → unit-normalize → rotate by P → sign → packbits)
// and asserts byte-level agreement with the python packer's corpus codes plus
// s_v agreement. ONE bit convention end-to-end:
//   bit=1 ⟺ rotated coord >= 0; byte i//8, bit 7-(i%8) (MSB-first, = bits1).
//
// Usage: step4_tripwire <payload.f32> <mean.f32> <P_m.f32> <codes_m.u8>
//                      <sv_m.f32> <n> <m> <n_samples>
// Exit 0 + === TRIPWIRE PASS === only if every check passes.

use std::process::exit;

fn read_f32(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    assert!(b.len() % 4 == 0, "{path}: byte len not multiple of 4");
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 9 {
        eprintln!("usage: {} <payload.f32> <mean.f32> <P_m.f32> <codes_m.u8> <sv_m.f32> <n> <m> <n_samples>",
                  a[0]);
        exit(2);
    }
    let payload = &a[1];
    let mean = read_f32(&a[2]);
    let p = read_f32(&a[3]);
    let codes = std::fs::read(&a[4]).unwrap();
    let sv = read_f32(&a[5]);
    let n: usize = a[6].parse().unwrap();
    let m: usize = a[7].parse().unwrap();
    let ns: usize = a[8].parse().unwrap();
    let d = mean.len();
    assert!(p.len() == m * d * d, "P file len {} != m*d*d {}", p.len(), m * d * d);
    assert!(codes.len() == m * n * 48, "codes len {} != m*n*48 {}", codes.len(), m * n * 48);
    assert!(sv.len() == n * m, "sv len {} != n*m {}", sv.len(), n * m);
    let pb = std::fs::read(payload).unwrap();
    assert!(pb.len() == n * d * 4, "payload size mismatch");
    eprintln!("[tripwire] n={n} d={d} m={m} samples={ns}");

    // LCG sample (numerical recipes); any random rows serve the purpose.
    let mut state: u64 = 0x9E3779B97F4A7C15;
    let mut next = move || { state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (state >> 33) as usize };

    let inv_sqrt_d = (d as f64).sqrt().recip() as f32;
    let mut bit_total = 0u64;
    let mut bit_mismatch = 0u64;
    let mut sv_maxerr = 0f32;
    let mut checked = 0usize;
    for _ in 0..ns {
        let row = next() % n;
        let base = row * d * 4;
        let mut x = vec![0f32; d];
        for j in 0..d {
            x[j] = f32::from_le_bytes(pb[base + j * 4..base + j * 4 + 4].try_into().unwrap()) - mean[j];
        }
        let mut norm = 0f32;
        for j in 0..d { norm += x[j] * x[j]; }
        let norm = norm.sqrt().max(1e-12);
        for j in 0..d { x[j] /= norm; }
        for rot in 0..m {
            // o_r = P^T x  (P stored row-major [m,d,d]; o_r[i] = <P[rot,i,:], x>)
            let mut bits = [false; 384];
            let mut sel = 0f32;
            let mut tot = 0f32;
            for i in 0..d {
                let pr = &p[(rot * d + i) * d..(rot * d + i) * d + d];
                let mut s = 0f32;
                for j in 0..d { s += pr[j] * x[j]; }
                let b = s >= 0.0;
                bits[i] = b;
                if b { sel += s; }
                tot += s;
            }
            let sv_r = (2.0 * sel - tot) * inv_sqrt_d;
            let sv_p = sv[row * m + rot];
            sv_maxerr = sv_maxerr.max((sv_r - sv_p).abs());
            // compare against packer bytes: byte i//8, bit 7-(i%8)
            for i in 0..d {
                let byte = codes[(rot * n + row) * 48 + i / 8];
                let bit = (byte >> (7 - (i % 8))) & 1 == 1;
                bit_total += 1;
                if bit != bits[i] { bit_mismatch += 1; }
            }
        }
        checked += 1;
    }
    let agree = 1.0 - bit_mismatch as f64 / bit_total as f64;
    println!("[tripwire] rows={checked} bits={bit_total} mismatches={bit_mismatch} agree={agree:.8}");
    println!("[tripwire] s_v max|Δ| = {sv_maxerr:.3e}");
    let pass = agree >= 1.0 - 1e-6 && sv_maxerr < 1e-4;
    if pass {
        println!("=== TRIPWIRE PASS ===");
    } else {
        println!("=== TRIPWIRE FAIL ===");
        exit(1);
    }
}
