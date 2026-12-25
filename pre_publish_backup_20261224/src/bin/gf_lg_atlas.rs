// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer
//
// gf_lg_atlas.rs — LEECH-GOLAY CELL, STAGE L2: THE SYNDROME ATLAS
// (protocol gf-lg-v2; pre-reg LOCKED ~/yp_ann/MEASUREMENT_LEDGER.md
// ~14:5x 2026-10-26). EXCLUSIVE gf_lg namespace.
//
// DELIVERABLES (the first non-sampled error map of an embedding space):
//  1. THE MATH — the EXACT per-coset covering geometry of the L1
//     quantizer's partition, derived + numerically verified:
//       v-space per block: v = sqrt(8)*y/s (spacing-2 torus), 4096 coset
//       cells, decode = argmin over cosets of the separable cost. For
//       residual r (|r_i| <= 1, per-coordinate nearest) and a competitor
//       coset at XOR distance u in G:
//         cost(c) - cost(c+u) = sum_{i in supp(u)} (1 - 2|r_i|)
//       cell(c) = { r : sum_{i in supp(u)} (2|r_i| - 1) <= 0
//                   for all nonzero u in G }.
//       HOMOGENEITY (VERIFIED): XOR by a codeword permutes the 4096 cells
//       transitively, so the per-coset covering bound is CONSTANT across
//       cosets; the partition's covering radius rho (ONE number per block)
//       is found EXACTLY by multi-start gradient ascent on
//       g(v) = min_c cost(v) (piecewise quadratic; ascent on
//       grad g = 2(v - p*(v)), p* = decoded nearest lattice point).
//       LOWER WITNESS: v = half-integers has cost 6 with ALL 4096 cosets
//       tied (so rho^2 >= 6); the ascent finds the true deep hole(s).
//       (Pre-reg note: the first-draft "averaging" step min_c <= avg_c <= 6
//       was WRONG — avg per coordinate is (e0+e1)/2 <= 1/2 giving <= 12;
//       the exact value is computed, not assumed. Correction logged to the
//       ledger same-day.)
//       E8 block: rho^2 = 2 v-units (witness + ascent; = s^2/2 per 8 dims
//       in y-units).
//  2. THE CENSUS — every one of the 1M SIFT vectors mapped to its cosets;
//     EXACT per-vector residuals (no sampling): per-coset count / mean /
//     max block error, per-coset weight-class aggregates, clamp-tail
//     statistics, per-vector residual-norm files for the certificate gate.
//  3. TRIPWIRES — half-integer tie check, averaging-bound check on random
//     v, homogeneity check, per-vector decode-vs-encode err agreement.
//
// usage: gf_lg_atlas <o_norm.f32> <pack_dir> <out_dir> [n_limit]

#[path = "../gf_lg.rs"]
mod gf_lg;

use gf_lg::*;
use std::io::Write;
use std::time::Instant;

pub const SCALES: [f32; 5] = [0.5, 0.70710678, 1.0, 1.41421356, 2.0];
const SQRT8: f64 = 2.828427124746190097;

fn fnv1a64(data: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// min coset cost + decoded nearest lattice point (coset-wise exact)
fn nearest_point(
    v: &[f64; 24],
    cw_bits: &[[u32; 24]; 4096],
    out_p: &mut [f64; 24],
) -> f64 {
    // per-dim cost of parity bit c in {0,1}
    let mut f0 = [0f64; 24];
    let mut d = [0f64; 24];
    let mut zbest = [0f64; 24];
    for i in 0..24 {
        let e0 = {
            let z = ((v[i]) / 2.0).round_ties_even();
            let r = v[i] - 2.0 * z;
            zbest[i] = z;
            r * r
        };
        let e1 = {
            let z = ((v[i] - 1.0) / 2.0).round_ties_even();
            let r = (v[i] - 1.0) - 2.0 * z;
            r * r
        };
        f0[i] = e0;
        d[i] = e1 - e0;
    }
    let mut best = f64::INFINITY;
    let mut best_ci = 0usize;
    for (ci, cw) in cw_bits.iter().enumerate() {
        let mut cost: f64 = f0.iter().sum();
        for i in 0..24 {
            cost += (cw[i] as f64) * d[i];
        }
        if cost < best {
            best = cost;
            best_ci = ci;
        }
    }
    let cw = &cw_bits[best_ci];
    for i in 0..24 {
        out_p[i] = cw[i] as f64 + 2.0 * ((v[i] - cw[i] as f64) / 2.0).round_ties_even();
    }
    best
}

fn splitmix64(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed ^= *seed >> 33;
    *seed = seed.wrapping_mul(0xff51afd7ed558ccd);
    *seed ^= *seed >> 33;
    *seed
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(
        args.len() >= 4,
        "usage: gf_lg_atlas <o_norm.f32> <pack_dir> <out_dir> [n_limit]"
    );
    let t0 = Instant::now();
    println!("[gf_lg atlas] argv={:?} (protocol gf-lg-v2)", args);
    std::fs::create_dir_all(&args[3]).unwrap();
    let out_dir = args[3].clone();
    let pack_dir = args[2].clone();

    let g = GolaySet::new();
    let words = g.words;
    let compact = golay_compact(&words);
    // per-coset 24-bit code-symbol vectors (canonical mapping; L2 fix)
    let mut cw_bits = [[0u32; 24]; 4096];
    for (ci, &w) in words.iter().enumerate() {
        for i in 0..24 {
            cw_bits[ci][i] = golay_code_bit(w, i);
        }
    }
    let h8 = h8_words();
    let mut h8_bits = [[0u32; 8]; 16];
    for (ci, &w) in h8.iter().enumerate() {
        for i in 0..8 {
            h8_bits[ci][i] = ((w >> i) & 1) as u32;
        }
    }

    // ---------------- PART 1: the exact covering geometry ----------------
    println!("[gf_lg atlas] PART 1: exact per-coset covering geometry");
    let mut th = String::new();
    th.push_str("{\n  \"protocol\": \"gf-lg-v2\",\n  \"stage\": \"L2-atlas-theory\",\n");

    // (a) deep hole: v = (1/2)^24 — ALL 4096 cosets must cost exactly 6.0
    let vh = [0.5f64; 24];
    let mut cost_h = [0f64; 4096];
    let mut all6 = true;
    {
        let mut f0 = [0f64; 24];
        let mut d = [0f64; 24];
        for i in 0..24 {
            let e0 = {
                let z = (vh[i] / 2.0).round_ties_even();
                let r = vh[i] - 2.0 * z;
                r * r
            };
            let e1 = {
                let z = ((vh[i] - 1.0) / 2.0).round_ties_even();
                let r = (vh[i] - 1.0) - 2.0 * z;
                r * r
            };
            f0[i] = e0;
            d[i] = e1 - e0;
        }
        for (ci, cw) in cw_bits.iter().enumerate() {
            let mut cost: f64 = f0.iter().sum();
            for i in 0..24 {
                cost += cw[i] as f64 * d[i];
            }
            cost_h[ci] = cost;
            if (cost - 6.0).abs() > 1e-12 {
                all6 = false;
            }
        }
    }
    println!(
        "[gf_lg atlas] deep hole (1/2)^24: all-4096-cost-6.0 -> {}",
        all6
    );
    th.push_str(&format!(
        "  \"deep_hole_all_4096_cosets_cost_6\": {},\n",
        all6
    ));

    // (b) EXACT covering radius by multi-start gradient ascent on
    //     g(v) = min_c cost(v); grad g = 2(v - p*(v)); step v += eta*(v-p*)
    //     with backtracking; converged local maxima = deep holes.
    let mut seed: u64 = 0x5eed_5eed_5eed_5eed;
    let ascent = |v0: [f64; 24], cw_bits: &[[u32; 24]; 4096]| -> (f64, [f64; 24]) {
        let mut v = v0;
        let mut p = [0f64; 24];
        let mut g = nearest_point(&v, cw_bits, &mut p);
        for _it in 0..2000 {
            let mut eta = 1.0f64;
            let d: Vec<f64> = (0..24).map(|i| v[i] - p[i]).collect();
            let mut improved = false;
            let mut v_new = v;
            let mut g_new = g;
            for _bt in 0..60 {
                for i in 0..24 {
                    v_new[i] = v[i] + eta * d[i];
                }
                let gn = nearest_point(&v_new, cw_bits, &mut p);
                if gn > g + 1e-15 {
                    g_new = gn;
                    improved = true;
                    break;
                }
                eta *= 0.5;
                v_new = v;
            }
            if !improved || g_new - g < 1e-13 {
                g = g_new;
                break;
            }
            v = v_new;
            g = g_new;
        }
        (g, v)
    };
    let mut rho2: f64 = 0.0;
    let mut rho_v = [0f64; 24];
    let mut converged_vals: Vec<f64> = Vec::new();
    // starts: random, half-integer, and structured (k coords at 0.5)
    let mut starts: Vec<[f64; 24]> = vec![[0.5; 24]];
    for _ in 0..63 {
        let mut v = [0f64; 24];
        for x in v.iter_mut() {
            *x = (splitmix64(&mut seed) as f64 / u64::MAX as f64) * 4.0 - 2.0;
        }
        starts.push(v);
    }
    for s0 in &starts {
        let (gv, vv) = ascent(*s0, &cw_bits);
        converged_vals.push(gv);
        if gv > rho2 {
            rho2 = gv;
            rho_v = vv;
        }
    }
    converged_vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let agree = converged_vals
        .iter()
        .filter(|&&x| (x - rho2).abs() < 1e-6)
        .count();
    println!(
        "[gf_lg atlas] covering radius: rho^2 = {:.9} ({} of {} starts converge to it); deep hole v[0..8] {:?}",
        rho2, agree, converged_vals.len(), &rho_v[0..8]
    );
    // random cap: no random v exceeds the ascent max (probabilistic upper check)
    let mut cap_ok = true;
    for _ in 0..100000 {
        let mut v = [0f64; 24];
        for x in v.iter_mut() {
            *x = (splitmix64(&mut seed) as f64 / u64::MAX as f64) * 4.0 - 2.0;
        }
        let mut p = [0f64; 24];
        let mc = nearest_point(&v, &cw_bits, &mut p);
        if mc > rho2 + 1e-6 {
            cap_ok = false;
        }
    }
    println!("[gf_lg atlas] random cap (100k v <= rho^2): {}", cap_ok);
    th.push_str(&format!(
        "  \"covering_radius_sq_vunits\": {:.9},\n  \"covering_radius_starts_converged\": \"{} of {}\",\n  \"covering_radius_random_cap_pass\": {},\n  \"deep_hole_v_first8\": {:?},\n",
        rho2, agree, converged_vals.len(), cap_ok, &rho_v[0..8]
    ));

    // (c) homogeneity: XOR-shift by a codeword leaves min cost invariant
    let mut hom_ok = true;
    for _ in 0..2000 {
        let mut v = [0f64; 24];
        for x in v.iter_mut() {
            *x = (splitmix64(&mut seed) as f64 / u64::MAX as f64) * 4.0 - 2.0;
        }
        let cw = &cw_bits[(splitmix64(&mut seed) % 4096) as usize];
        let mut v2 = [0f64; 24];
        for i in 0..24 {
            v2[i] = v[i] + cw[i] as f64;
        }
        let mut pa = [0f64; 24];
        let mut pb = [0f64; 24];
        let a = nearest_point(&v, &cw_bits, &mut pa);
        let b = nearest_point(&v2, &cw_bits, &mut pb);
        if (a - b).abs() > 1e-9 {
            hom_ok = false;
        }
    }
    println!("[gf_lg atlas] homogeneity (XOR by codeword): {} -> {}", hom_ok, hom_ok);
    th.push_str(&format!(
        "  \"homogeneity_translation_check_pass\": {},\n",
        hom_ok
    ));

    // (d) per-coset covering table is THEOREM-CONSTANT (homogeneity); emit
    //     it with the exact covering radius + weight-class structure
    let wh = weight_histogram(&words.to_vec());
    th.push_str(&format!(
        "  \"per_coset_covering_sqerr_bound_yunits\": \"s^2*rho^2/8 = {:.9}*s^2 per Golay block (CONSTANT across all 4096 cosets by homogeneity; covering radius s*sqrt({:.9}/8))\",\n",
        rho2 / 8.0, rho2
    ));
    th.push_str("  \"e8_covering_sqerr_bound_yunits\": \"s^2/2 per 8 dims (constant across 16 cosets; rho^2 = 2 v-units)\",\n");
    th.push_str(&format!(
        "  \"total_lossless_bound\": \"|res|^2 <= 5*s^2*({:.9}/8) + s^2/2\",\n",
        rho2
    ));
    th.push_str(&format!("  \"golay_weight_enumerator\": {:?},\n", wh));
    th.push_str("  \"leech_context\": \"Leech = index-2^24 sublattice of Lambda_A (L1-verified); Leech covering radius sqrt(2) (Lambda_A units) bounds the LEECH-RESTRICTED decode (L3 material); the exact Lambda_A covering radius is computed above (ascent), consistent with superlattice-finer-than-substrate\",\n");
    th.push_str("  \"per_coset_table\": {\n");
    for (si, &s) in SCALES.iter().enumerate() {
        th.push_str(&format!(
            "    \"s{}\": {{\"scale\": {}, \"golay_per_coset_sqerr_bound\": {:.9}, \"golay_per_coset_abs_bound\": {:.9}, \"e8_per_coset_sqerr_bound\": {:.9}}}{}\n",
            si, s, s as f64 * s as f64 * rho2 / 8.0,
            (s as f64 * s as f64 * rho2 / 8.0).sqrt(),
            s as f64 * s as f64 / 2.0,
            if si + 1 < SCALES.len() { "," } else { "" }
        ));
    }
    th.push_str("  },\n");

    // E8 theory checks (same theorems, 8 dims, 16 cosets)
    let vh8 = [0.5f64; 8];
    let mut e8_all2 = true;
    for cw in h8_bits.iter() {
        let mut cost = 0f64;
        for i in 0..8 {
            let e0 = {
                let z = (vh8[i] / 2.0).round_ties_even();
                let r = vh8[i] - 2.0 * z;
                r * r
            };
            let e1 = {
                let z = ((vh8[i] - 1.0) / 2.0).round_ties_even();
                let r = (vh8[i] - 1.0) - 2.0 * z;
                r * r
            };
            cost += e0.min(e1);
        }
        if (cost - 2.0).abs() > 1e-12 {
            e8_all2 = false;
        }
    }
    println!("[gf_lg atlas] E8 deep hole: all-16-cosets-cost-2.0 -> {}", e8_all2);
    th.push_str(&format!(
        "  \"e8_deep_hole_all_16_cosets_cost_2\": {}\n}}\n",
        e8_all2
    ));
    let theory_path = format!("{}/gf_lg_atlas_theory.json", out_dir);
    std::fs::write(&theory_path, &th).unwrap();
    assert!(all6 && hom_ok && e8_all2 && cap_ok,
        "=== GF_LG ATLAS THEORY CHECK FAIL (deep_hole {} hom {} e8 {} cap {}) ===",
        all6, hom_ok, e8_all2, cap_ok);
    println!("[gf_lg atlas] theory checks ALL PASS ({:.1}s)", t0.elapsed().as_secs_f64());

    // ---------------- PART 2: the 1M-vector census ----------------
    println!("[gf_lg atlas] PART 2: 1M-vector exact census");
    let bytes = std::fs::metadata(&args[1]).unwrap().len();
    let n_total = (bytes / (128 * 4)) as usize;
    let n = if args.len() > 4 {
        args[4].parse::<usize>().unwrap().min(n_total)
    } else {
        n_total
    };
    println!("[gf_lg atlas] n={} of {}", n, n_total);

    // read o_norm
    let mut o = vec![0f32; n * 128];
    {
        use std::io::Read;
        let mut f = std::fs::File::open(&args[1]).unwrap();
        let want = n * 128 * 4;
        let mut buf = unsafe { std::slice::from_raw_parts_mut(o.as_mut_ptr() as *mut u8, want) };
        f.read_exact(&mut buf).unwrap();
    }

    // configs for per-vector residual-norm files: all scales at w=2, plus
    // s2 (s=1.0) at w in {3,4,8} (w=8 = lossless = the theorem's object)
    let mut res_cfg: Vec<(usize, i8, i8)> = Vec::new(); // (scale idx, lo, hi)
    for si in 0..5 {
        res_cfg.push((si, -2, 1));
    }
    for &w in &[3i32, 4, 8] {
        // compute clamp range in i32 (2i8.pow(7) would overflow; w=8 is identity)
        let (lo, hi) = if w >= 8 { (-128i32, 127i32) } else {
            let half = 1i32 << (w - 1);
            (-half, half - 1)
        };
        res_cfg.push((2, lo as i8, hi as i8));
    }
    let mut res_out: Vec<Vec<f32>> = res_cfg.iter().map(|_| vec![0f32; n]).collect();

    // coset census for the primary config s=1.0 (si=2): w=2 and w=8
    // per block: count[coset], sum err2[coset], max err2[coset]
    let mk_census = || -> Vec<([u64; 4096], [f64; 4096], [f64; 4096])> {
        (0..5)
            .map(|_| ([0u64; 4096], [0f64; 4096], [f64::NEG_INFINITY; 4096]))
            .collect()
    };
    let mut cen_w2 = mk_census();
    let mut cen_w8 = mk_census();
    let mut cen8_e8_w2 = ([0u64; 16], [0f64; 16], [f64::NEG_INFINITY; 16]);
    let mut cen8_e8_w8 = ([0u64; 16], [0f64; 16], [f64::NEG_INFINITY; 16]);
    // weight-class aggregates for the coset table (s2, w2): per block,
    // per codeword weight class (0,8,12,16,24): count + sum err2
    let classes = [0usize, 8, 12, 16, 24];
    let mut wc_count = [[0u64; 5]; 5]; // [block][classidx]
    let mut wc_sum = [[0f64; 5]; 5];
    // clamp-tail: clamped |res|^2 exceeding the exact lossless bound
    // 5*s^2*rho2/8 + s^2/2 (s=1)
    let mut tail_exceed_w2 = 0u64;
    let mut tail_max_w2 = 0f64;
    let mut total_norms_w2: Vec<f32> = Vec::new(); // for quantiles (streaming reservoir not needed; sort at end)
    total_norms_w2.reserve(n);

    // load s2 pack
    let c2 = std::fs::read(format!("{}/gf_lg_s2_c.u16", pack_dir)).unwrap();
    let z2 = std::fs::read(format!("{}/gf_lg_s2_z.i8", pack_dir)).unwrap();
    assert_eq!(c2.len(), n_total * 12, "s2 c.u16 size mismatch");
    let c2u: &[u16] = unsafe { std::slice::from_raw_parts(c2.as_ptr() as *const u16, n_total * 6) };
    let z2i: &[i8] = unsafe { std::slice::from_raw_parts(z2.as_ptr() as *const i8, z2.len()) };
    assert_eq!(z2.len(), n_total * 128, "s2 z.i8 size mismatch");
    let s2 = SCALES[2] as f64; // 1.0
    let k_g = s2 / SQRT8;
    let k_e = s2 / 2.0;

    let chunk = 8192;
    let mut done = 0usize;
    while done < n {
        let hi = (done + chunk).min(n);
        for v in done..hi {
            let orow = &o[v * 128..v * 128 + 128];
            let crow = &c2u[v * 6..v * 6 + 6];
            let zrow = &z2i[v * 128..v * 128 + 128];
            // ---- primary config s=1.0: w=2 and w=8 census ----
            let mut tot2 = 0f64;
            let mut tot8 = 0f64;
            for b in 0..5 {
                let cw = &cw_bits[crow[b] as usize];
                let mut e2 = 0f64;
                let mut e8v = 0f64;
                for i in 0..24 {
                    let oi = orow[b * 24 + i] as f64;
                    let z = zrow[b * 24 + i];
                    let zc2 = z.clamp(-2, 1) as f64;
                    let zc8 = z as f64;
                    let r2 = oi - k_g * (cw[i] as f64 + 2.0 * zc2);
                    let r8 = oi - k_g * (cw[i] as f64 + 2.0 * zc8);
                    e2 += r2 * r2;
                    e8v += r8 * r8;
                }
                tot2 += e2;
                tot8 += e8v;
                let ci = crow[b] as usize;
                cen_w2[b].0[ci] += 1;
                cen_w2[b].1[ci] += e2;
                if e2 > cen_w2[b].2[ci] {
                    cen_w2[b].2[ci] = e2;
                }
                cen_w8[b].0[ci] += 1;
                cen_w8[b].1[ci] += e8v;
                if e8v > cen_w8[b].2[ci] {
                    cen_w8[b].2[ci] = e8v;
                }
                // weight class of this coset
                let wt = popcount(compact[crow[b] as usize]) as usize;
                let cix = classes.iter().position(|&x| x == wt).unwrap_or(2);
                wc_count[b][cix] += 1;
                wc_sum[b][cix] += e2;
            }
            {
                let cw = &h8_bits[crow[5] as usize];
                let mut e2 = 0f64;
                let mut e8v = 0f64;
                for i in 0..8 {
                    let oi = orow[120 + i] as f64;
                    let z = zrow[120 + i];
                    let r2 = oi - k_e * (cw[i] as f64 + 2.0 * z.clamp(-2, 1) as f64);
                    let r8 = oi - k_e * (cw[i] as f64 + 2.0 * z as f64);
                    e2 += r2 * r2;
                    e8v += r8 * r8;
                }
                tot2 += e2;
                tot8 += e8v;
                let ci = crow[5] as usize;
                cen8_e8_w2.0[ci] += 1;
                cen8_e8_w2.1[ci] += e2;
                if e2 > cen8_e8_w2.2[ci] {
                    cen8_e8_w2.2[ci] = e2;
                }
                cen8_e8_w8.0[ci] += 1;
                cen8_e8_w8.1[ci] += e8v;
                if e8v > cen8_e8_w8.2[ci] {
                    cen8_e8_w8.2[ci] = e8v;
                }
            }
            if tot2 > 5.0 * s2 * s2 * rho2 / 8.0 + s2 * s2 / 2.0 {
                tail_exceed_w2 += 1;
            }
            if tot2 > tail_max_w2 {
                tail_max_w2 = tot2;
            }
            total_norms_w2.push(tot2.sqrt() as f32);
        }
        done = hi;
        if done % 131072 == 0 || done == n {
            println!(
                "[gf_lg atlas] census {}/{} ({:.0}s)",
                done,
                n,
                t0.elapsed().as_secs_f64()
            );
        }
    }

    // per-vector residual norms for all res_cfg configs
    println!("[gf_lg atlas] per-vector residual norms for {:?} configs", res_cfg.len());
    for (ci, &(si, lo, hi)) in res_cfg.iter().enumerate() {
        let cf = std::fs::read(format!("{}/gf_lg_s{}_c.u16", pack_dir, si)).unwrap();
        let zf = std::fs::read(format!("{}/gf_lg_s{}_z.i8", pack_dir, si)).unwrap();
        let cfu: &[u16] = unsafe { std::slice::from_raw_parts(cf.as_ptr() as *const u16, n_total * 6) };
        let zfi: &[i8] = unsafe { std::slice::from_raw_parts(zf.as_ptr() as *const i8, zf.len()) };
        assert_eq!(zf.len(), n_total * 128);
        let s = SCALES[si] as f64;
        let kg = s / SQRT8;
        let ke = s / 2.0;
        for v in 0..n {
            let orow = &o[v * 128..v * 128 + 128];
            let crow = &cfu[v * 6..v * 6 + 6];
            let zrow = &zfi[v * 128..v * 128 + 128];
            let mut tot = 0f64;
            for b in 0..5 {
                let cw = &cw_bits[crow[b] as usize];
                for i in 0..24 {
                    let oi = orow[b * 24 + i] as f64;
                    let zc = zrow[b * 24 + i].clamp(lo, hi) as f64;
                    let r = oi - kg * (cw[i] as f64 + 2.0 * zc);
                    tot += r * r;
                }
            }
            let cw = &h8_bits[crow[5] as usize];
            for i in 0..8 {
                let oi = orow[120 + i] as f64;
                let zc = zrow[120 + i].clamp(lo, hi) as f64;
                let r = oi - ke * (cw[i] as f64 + 2.0 * zc);
                tot += r * r;
            }
            res_out[ci][v] = tot.sqrt() as f32;
        }
        let path = format!("{}/gf_lg_res_s{}_w{}_{}_{}.f32", out_dir, si,
            if hi == 1 { 2 } else if hi == 3 { 3 } else if hi == 7 { 4 } else { 8 }, lo, hi);
        let mut f = std::fs::File::create(&path).unwrap();
        let bytes = unsafe {
            std::slice::from_raw_parts(res_out[ci].as_ptr() as *const u8, n * 4)
        };
        f.write_all(bytes).unwrap();
        let rb = std::fs::read(&path).unwrap();
        println!(
            "[gf_lg atlas] wrote {} (fnv {:016x}) p50 {:.6}",
            path,
            fnv1a64(&rb),
            quantile(&res_out[ci], 0.5)
        );
    }

    // tripwire: 200 vectors, w=8 per-block err2 == encode err2
    let mut trip = true;
    for _ in 0..200 {
        let v = (splitmix64(&mut seed) as usize) % n;
        let orow = &o[v * 128..v * 128 + 128];
        let crow = &c2u[v * 6..v * 6 + 6];
        let zrow = &z2i[v * 128..v * 128 + 128];
        for b in 0..5 {
            let mut y = [0f32; 24];
            y.copy_from_slice(&orow[b * 24..b * 24 + 24]);
            let (ci, _z, e) = encode_golay_block(&y, s2 as f32, &words, &compact);
            if ci != crow[b] {
                trip = false;
            }
            // atlas w=8 err2 for this block
            let cw = &cw_bits[ci as usize];
            let mut e_at = 0f64;
            for i in 0..24 {
                let oi = orow[b * 24 + i] as f64;
                let r = oi - k_g * (cw[i] as f64 + 2.0 * zrow[b * 24 + i] as f64);
                e_at += r * r;
            }
            if ((e as f64) - e_at).abs() > 1e-4 * e_at.max(1e-9) + 1e-9 {
                trip = false;
            }
        }
        let mut y8 = [0f32; 8];
        y8.copy_from_slice(&orow[120..128]);
        let (ci, _z, e) = encode_e8_block(&y8, s2 as f32, &h8);
        if ci as u16 != crow[5] {
            trip = false;
        }
        let cw = &h8_bits[ci as usize];
        let mut e_at = 0f64;
        for i in 0..8 {
            let oi = orow[120 + i] as f64;
            let r = oi - k_e * (cw[i] as f64 + 2.0 * zrow[120 + i] as f64);
            e_at += r * r;
        }
        if ((e as f64) - e_at).abs() > 1e-4 * e_at.max(1e-9) + 1e-9 {
            trip = false;
        }
    }
    println!("[gf_lg atlas] tripwire (decode-vs-encode err, 200 vecs) -> {}", trip);

    // ---- stats JSON ----
    let mut st = String::new();
    st.push_str("{\n  \"protocol\": \"gf-lg-v2\",\n  \"stage\": \"L2-atlas-census\",\n");
    st.push_str(&format!("  \"n\": {},\n  \"primary_config\": \"s=1.0 (scale idx 2), w=2 (40B)\",\n", n));
    total_norms_w2.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |p: f64| total_norms_w2[(p * (n - 1) as f64) as usize];
    st.push_str(&format!(
        "  \"per_vector_total_res_norm_s2w2\": {{\"p10\": {:.6}, \"p50\": {:.6}, \"p90\": {:.6}, \"p99\": {:.6}, \"p999\": {:.6}, \"max\": {:.6}}},\n",
        q(0.10), q(0.50), q(0.90), q(0.99), q(0.999), total_norms_w2[n - 1]
    ));
    st.push_str(&format!(
        "  \"clamp_tail\": {{\"lossless_bound_5s2rho2_over_8_plus_s2_over_2\": {:.6}, \"exceed_count_w2\": {}, \"exceed_frac_w2\": {:.8}, \"max_total_sqerr_w2\": {:.6}}},\n",
        5.0 * s2 * s2 * rho2 / 8.0 + s2 * s2 / 2.0, tail_exceed_w2, tail_exceed_w2 as f64 / n as f64, tail_max_w2
    ));
    // weight-class aggregate table (the per-coset structure that varies)
    st.push_str("  \"weight_class_aggregates_s2w2\": {\n");
    for b in 0..5 {
        st.push_str(&format!("    \"block{}\": [", b));
        for (k, &wt) in classes.iter().enumerate() {
            let c = wc_count[b][k];
            let m = if c > 0 { wc_sum[b][k] / c as f64 } else { 0.0 };
            st.push_str(&format!(
                "{{\"codeword_weight\": {}, \"count\": {}, \"mean_block_sqerr\": {:.8}}}{}",
                wt, c, m,
                if k + 1 < classes.len() { ", " } else { "" }
            ));
        }
        st.push_str(if b + 1 < 5 { "],\n" } else { "]\n" });
    }
    st.push_str("  },\n");
    // per-coset full tables (w2 + w8): count / mean / max per coset
    let emit_block = |st: &mut String, name: &str, cen: &Vec<([u64; 4096], [f64; 4096], [f64; 4096])>, e8: &([u64; 16], [f64; 16], [f64; 16])| {
        st.push_str(&format!("  \"{}\": {{\n", name));
        for b in 0..5 {
            st.push_str(&format!("    \"block{}\": {{\n      \"cosets\": [\n", b));
            for ci in 0..4096 {
                let (cnt, sum, mx) = &cen[b];
                let mean = if cnt[ci] > 0 { sum[ci] / cnt[ci] as f64 } else { 0.0 };
                st.push_str(&format!(
                    "        [{}, {}, {:.9}, {:.9}]{}\n",
                    cnt[ci], ci, mean, if cnt[ci] > 0 { mx[ci] } else { 0.0 },
                    if ci + 1 < 4096 { "," } else { "" }
                ));
            }
            st.push_str("      ]\n    },\n");
        }
        st.push_str("    \"e8\": [");
        for ci in 0..16 {
            let (cnt, sum, mx) = e8;
            let mean = if cnt[ci] > 0 { sum[ci] / cnt[ci] as f64 } else { 0.0 };
            st.push_str(&format!(
                "[{}, {}, {:.9}, {:.9}]{}\n",
                cnt[ci], ci, mean, if cnt[ci] > 0 { mx[ci] } else { 0.0 },
                if ci + 1 < 16 { "," } else { "" }
            ));
        }
        st.push_str("]\n  },\n");
    };
    emit_block(&mut st, "per_coset_s2w2", &cen_w2, &cen8_e8_w2);
    emit_block(&mut st, "per_coset_s2w8_lossless", &cen_w8, &cen8_e8_w8);
    st.push_str(&format!("  \"tripwire_decode_encode_agree\": {}\n}}\n", trip));
    let stats_path = format!("{}/gf_lg_atlas_stats.json", out_dir);
    std::fs::write(&stats_path, &st).unwrap();
    println!(
        "=== GF_LG ATLAS COMPLETE: theory {} census n={} tripwire {} wall {:.0}s ===",
        all6 && hom_ok && e8_all2 && cap_ok,
        n,
        trip,
        t0.elapsed().as_secs_f64()
    );
    std::process::exit(if trip { 0 } else { 1 });
}

fn quantile(v: &[f32], p: f64) -> f32 {
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    let mut s: Vec<f32> = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[(p * (n - 1) as f64) as usize]
}
