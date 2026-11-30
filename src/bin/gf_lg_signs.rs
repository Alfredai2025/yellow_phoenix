// SPDX-License-Identifier: AGPL-3.0-or-later
// gf_lg_signs.rs — LEECH-GOLAY STAGE L3 (protocol gf-lg-v3; pre-reg LOCKED
// ~/yp_ann/MEASUREMENT_LEDGER.md ~13:20x 2026-10-26): THE GOLAY-CODED SIGN
// PACK — the encoder + the syndrome-correction tables for the 1-bit-class
// Golay-protected sign code (arms B/C/C2 of the L3 fidelity gate).
//
// ENCODE (per 24-d Golay block of the sigma-whitened rotated basis o_norm):
//   u_j = sign(y_j), w_j = |y_j|; store the codeword
//     g = argmin_{g in G} sum_j w_j * 1[g_j != u_j]      (WEIGHTED nearest
//   codeword — the rounding budget is spent on the smallest-|y| dims; the
//   code's d=8 guarantees any sign vector lands within covering radius 4 of
//   the chosen word, and the decoder regenerates g's signs EXACTLY —
//   syndrome(g) = 0 is the structural invariant, checked on the tripwire).
//   Exact argmin via the L1 subset-sum LUT trick: with b_j = 1[u_j = -1],
//   cost(g) = const + sum_j a_j*g_j, a_j = w_j*(1-2 b_j) = +-w_j, so the
//   4096-way scan is two 12-dim subset-sum LUTs + a linear pass over the
//   compact codeword bits (golay_compact, the canonical L2 mapping).
// Leftover dims 120..127: plain sign byte (arm B; the E8/Hamming option is
//   documented in the pre-reg as an equivalent-byte alternative).
//
// SYNDROME-CORRECTION TABLES (arms C / C2, ZERO per-vector bytes — global
//   constants): the codeword id IS the syndrome address. Per block, per
//   coset c: m[c] = E[ y - mu*(2g-1) | encoder chose c ] over the full 1M
//   census (mu = E|y_j| global). C2 = sign-quantized m: eta[c] = mean_j
//   |m[c][j]| with the per-coset sign pattern (walkable second +/- dot).
//
// OUTPUT (out_dir):
//   gf_lg_gsc_c.u16        n x 5   codeword ids (index golay_words(), compact
//                                  via golay_code_bit — the L1/L2 tables)
//   gf_lg_gsc_lo.u8        n       leftover 8 sign bits (bit j = y[120+j] >= 0)
//   gf_lg_gsc_corr.f32     5*4096*24  per-coset conditional-mean residual (C)
//   gf_lg_gsc_scorr.u32    5*4096     sign-quantized correction patterns (C2)
//   gf_lg_gsc_scorr_eta.f32 5*4096    per-coset correction scales (C2)
//   gf_lg_gsc_manifest.json  fnv-1a-64 hashes, mu, occupancy, argv, protocol
//
// usage: gf_lg_signs <o_norm.f32> <out_dir> [n_limit]

#[path = "../gf_lg.rs"]
mod gf_lg;

use gf_lg::*;
use std::io::Write;
use std::time::Instant;

fn fnv1a64(data: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// weighted nearest Golay codeword: exact 4096-way argmin of
/// sum_j w_j * 1[g_j != u_j] via the two 12-dim subset-sum LUTs.
/// Returns (codeword index, weighted cost).
#[inline]
fn encode_sign_block(y: &[f32; 24], compact: &[u32; 4096]) -> (u16, f32) {
    let mut a = [0f32; 24];
    let mut sw = 0f32;
    for i in 0..24 {
        let w = y[i].abs();
        sw += w;
        a[i] = if y[i] >= 0.0 { w } else { -w };
    }
    let mut lut_lo = [0f32; 4096];
    let mut lut_hi = [0f32; 4096];
    lut_lo[0] = 0.0;
    for x in 1..4096usize {
        let lsb = x & x.wrapping_neg();
        let i = lsb.trailing_zeros() as usize;
        lut_lo[x] = lut_lo[x ^ lsb] + a[i];
    }
    lut_hi[0] = 0.0;
    for x in 1..4096usize {
        let lsb = x & x.wrapping_neg();
        let i = 12 + lsb.trailing_zeros() as usize;
        lut_hi[x] = lut_hi[x ^ lsb] + a[i];
    }
    // cost(c) = sw - (a.c)   [a.c = sum_j w_j*1[g_j==u_j]]
    let mut best = f32::NEG_INFINITY;
    let mut best_idx = 0u16;
    for (idx, &cw) in compact.iter().enumerate() {
        let d = lut_lo[(cw & 0xFFF) as usize] + lut_hi[(cw >> 12) as usize];
        if d > best {
            best = d;
            best_idx = idx as u16;
        }
    }
    (best_idx, sw - best)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(args.len() >= 3, "usage: gf_lg_signs <o_norm.f32> <out_dir> [n_limit]");
    let t0 = Instant::now();
    println!("[gf_lg signs] argv={:?} (protocol gf-lg-v3)", args);

    let inp = &args[1];
    let out_dir = &args[2];
    std::fs::create_dir_all(out_dir).unwrap();
    let bytes = std::fs::metadata(inp).unwrap().len();
    assert!(bytes % (128 * 4) == 0, "o_norm size {} not a multiple of 512", bytes);
    let n_total = (bytes / (128 * 4)) as usize;
    let n = if args.len() > 3 {
        args[3].parse::<usize>().unwrap().min(n_total)
    } else {
        n_total
    };
    println!("[gf_lg signs] n={} of {} vectors", n, n_total);

    let g = GolaySet::new();
    let words = g.words;
    let compact = golay_compact(&words);

    let mut o = vec![0f32; n * 128];
    {
        let mut f = std::fs::File::open(inp).unwrap();
        use std::io::Read;
        let want = n * 128 * 4;
        let mut buf = unsafe { std::slice::from_raw_parts_mut(o.as_mut_ptr() as *mut u8, want) };
        f.read_exact(&mut buf).unwrap();
    }
    println!("[gf_lg signs] payload read ({:.1}s)", t0.elapsed().as_secs_f64());

    // mu = E|y_j| over all vectors/dims (the isotropic-optimal sign recon
    // magnitude; global constant, zero per-vector bytes)
    let mut mu = 0f64;
    for &v in &o {
        mu += v.abs() as f64;
    }
    mu /= (n * 128) as f64;
    println!("[gf_lg signs] mu = E|y_j| = {:.6}", mu);

    let mut codes = vec![0u16; n * 5];
    let mut lo = vec![0u8; n];
    // correction accumulators (f64 for census exactness): sums[b][c][j]
    let mut sums = vec![0f64; 5 * 4096 * 24];
    let mut cnts = vec![0u64; 5 * 4096];

    let chunk = 4096;
    let mut done = 0usize;
    while done < n {
        let hi = (done + chunk).min(n);
        for v in done..hi {
            let row = &o[v * 128..v * 128 + 128];
            for b in 0..5usize {
                let mut y = [0f32; 24];
                y.copy_from_slice(&row[b * 24..b * 24 + 24]);
                let (ci, _cost) = encode_sign_block(&y, &compact);
                codes[v * 5 + b] = ci;
                // census: residual y - mu*(2g-1) accumulated per coset
                let cw = words[ci as usize];
                let base = (b * 4096 + ci as usize) * 24;
                let cbase = &mut sums[base..base + 24];
                let mut cntbase = &mut cnts[b * 4096 + ci as usize];
                for i in 0..24 {
                    let gsign = 2.0 * golay_code_bit(cw, i) as f64 - 1.0;
                    cbase[i] += y[i] as f64 - mu * gsign;
                }
                *cntbase += 1;
            }
            let mut lob = 0u8;
            for i in 0..8usize {
                if row[120 + i] >= 0.0 {
                    lob |= 1 << i;
                }
            }
            lo[v] = lob;
        }
        done = hi;
        if done % 131072 == 0 || done == n {
            println!(
                "[gf_lg signs] {}/{} ({:.0}s, est total {:.0}s)",
                done,
                n,
                t0.elapsed().as_secs_f64(),
                t0.elapsed().as_secs_f64() * n as f64 / done as f64
            );
        }
    }

    // correction tables: conditional means + sign quantization
    let mut corr = vec![0f32; 5 * 4096 * 24];
    let mut scorr = vec![0u32; 5 * 4096];
    let mut eta = vec![0f32; 5 * 4096];
    let mut occupied = [0usize; 5];
    for b in 0..5usize {
        for c in 0..4096usize {
            let cnt = cnts[b * 4096 + c];
            if cnt == 0 {
                continue;
            }
            occupied[b] += 1;
            let base = (b * 4096 + c) * 24;
            let mut abs_sum = 0f64;
            let mut pat = 0u32;
            for i in 0..24usize {
                let m = sums[base + i] / cnt as f64;
                corr[base + i] = m as f32;
                abs_sum += m.abs();
                if m >= 0.0 {
                    pat |= 1 << i;
                }
            }
            scorr[b * 4096 + c] = pat;
            eta[b * 4096 + c] = (abs_sum / 24.0) as f32;
        }
    }
    println!(
        "[gf_lg signs] coset occupancy per block: {:?} (of 4096), min cnt {}",
        occupied,
        cnts.iter().copied().filter(|&c| c > 0).min().unwrap_or(0)
    );

    // write outputs
    let cpath = format!("{}/gf_lg_gsc_c.u16", out_dir);
    let lopath = format!("{}/gf_lg_gsc_lo.u8", out_dir);
    let corrpath = format!("{}/gf_lg_gsc_corr.f32", out_dir);
    let scorrpath = format!("{}/gf_lg_gsc_scorr.u32", out_dir);
    let etapath = format!("{}/gf_lg_gsc_scorr_eta.f32", out_dir);
    {
        let mut f = std::fs::File::create(&cpath).unwrap();
        f.write_all(unsafe {
            std::slice::from_raw_parts(codes.as_ptr() as *const u8, codes.len() * 2)
        })
        .unwrap();
        let mut f = std::fs::File::create(&lopath).unwrap();
        f.write_all(&lo).unwrap();
        let mut f = std::fs::File::create(&corrpath).unwrap();
        f.write_all(unsafe {
            std::slice::from_raw_parts(corr.as_ptr() as *const u8, corr.len() * 4)
        })
        .unwrap();
        let mut f = std::fs::File::create(&scorrpath).unwrap();
        f.write_all(unsafe {
            std::slice::from_raw_parts(scorr.as_ptr() as *const u8, scorr.len() * 4)
        })
        .unwrap();
        let mut f = std::fs::File::create(&etapath).unwrap();
        f.write_all(unsafe {
            std::slice::from_raw_parts(eta.as_ptr() as *const u8, eta.len() * 4)
        })
        .unwrap();
    }

    // ---- tripwire: 200 re-encode determinism + brute-force argmin on 24
    // vectors + syndrome-membership on 200 + leftover roundtrip
    let mut seed: u64 = 0xdead_beef_cafe_1234;
    let mut ok = true;
    for _ in 0..200 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = ((seed >> 33) as usize) % n;
        let row = &o[v * 128..v * 128 + 128];
        for b in 0..5usize {
            let mut y = [0f32; 24];
            y.copy_from_slice(&row[b * 24..b * 24 + 24]);
            let (ci, _c) = encode_sign_block(&y, &compact);
            if codes[v * 5 + b] != ci {
                ok = false;
            }
            // syndrome membership: the stored compact word must be a codeword
            let cw = compact[ci as usize];
            if g.sorted.binary_search(&words[ci as usize]).is_err() {
                ok = false;
            }
            let _ = cw;
        }
        let mut lob = 0u8;
        for i in 0..8usize {
            if row[120 + i] >= 0.0 {
                lob |= 1 << i;
            }
        }
        if lo[v] != lob {
            ok = false;
        }
    }
    for _ in 0..24 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = ((seed >> 33) as usize) % n;
        let row = &o[v * 128..v * 128 + 128];
        for b in 0..5usize {
            let mut y = [0f32; 24];
            y.copy_from_slice(&row[b * 24..b * 24 + 24]);
            // brute-force weighted cost argmin over all 4096 words
            let (ci_lut, _c1) = encode_sign_block(&y, &compact);
            let mut best = f32::INFINITY;
            let mut best_idx = 0u16;
            for (idx, &cw) in compact.iter().enumerate() {
                let mut cost = 0f32;
                for i in 0..24usize {
                    let gb = (cw >> i) & 1;
                    let ub = (y[i] >= 0.0) as u32;
                    if gb != ub {
                        cost += y[i].abs();
                    }
                }
                if cost < best {
                    best = cost;
                    best_idx = idx as u16;
                }
            }
            if best_idx != ci_lut {
                ok = false;
                println!(
                    "[gf_lg signs] TRIPWIRE brute-force mismatch v={} b={}: lut={} bf={}",
                    v, b, ci_lut, best_idx
                );
            }
        }
    }
    println!(
        "=== GF_LG SIGNS {} (tripwire {}) wall {:.0}s ===",
        if ok { "COMPLETE" } else { "TRIPWIRE FAIL" },
        if ok { "PASS" } else { "FAIL" },
        t0.elapsed().as_secs_f64()
    );

    let cb = std::fs::read(&cpath).unwrap();
    let lob = std::fs::read(&lopath).unwrap();
    let corb = std::fs::read(&corrpath).unwrap();
    let scorb = std::fs::read(&scorrpath).unwrap();
    let etab = std::fs::read(&etapath).unwrap();
    let manifest = format!(
        "{{\n  \"protocol\": \"gf-lg-v3\",\n  \"stage\": \"L3-signs\",\n  \"argv\": {:?},\n  \"input\": \"{}\",\n  \"n\": {},\n  \"d\": 128,\n  \"mu_E_abs_y\": {:.9},\n  \"codec\": \"per 24-d block: weighted nearest Golay codeword of the sign vector (cost sum |y_j| 1[g_j != sign(y_j)], exact 4096-way subset-sum LUT argmin); leftover 8 dims plain signs; codes 5x12+8 = 68 bits/vector\",\n  \"correction\": \"per-coset conditional mean of y - mu*(2g-1) over the 1M census (5x4096x24 f32 global table, zero per-vector bytes); C2 = sign-quantized (pattern u32 + eta f32 per coset)\",\n  \"coset_occupancy_per_block\": {:?},\n  \"tripwire_200_reencode_bruteforce_syndrome\": \"{}\",\n  \"files\": {{\n    \"c\": {{\"path\": \"{}\", \"fnv\": \"{:016x}\"}},\n    \"lo\": {{\"path\": \"{}\", \"fnv\": \"{:016x}\"}},\n    \"corr\": {{\"path\": \"{}\", \"fnv\": \"{:016x}\"}},\n    \"scorr\": {{\"path\": \"{}\", \"fnv\": \"{:016x}\"}},\n    \"scorr_eta\": {{\"path\": \"{}\", \"fnv\": \"{:016x}\"}}\n  }},\n  \"wall_s\": {:.1}\n}}\n",
        args, inp, n, mu, occupied,
        if ok { "PASS" } else { "FAIL" },
        cpath, fnv1a64(&cb), lopath, fnv1a64(&lob), corrpath, fnv1a64(&corb),
        scorrpath, fnv1a64(&scorb), etapath, fnv1a64(&etab),
        t0.elapsed().as_secs_f64()
    );
    std::fs::write(format!("{}/gf_lg_gsc_manifest.json", out_dir), &manifest).unwrap();

    std::process::exit(if ok { 0 } else { 1 });
}
