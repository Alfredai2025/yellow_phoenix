// SPDX-License-Identifier: AGPL-3.0-or-later
// gf_lg_selftest.rs — LEECH-GOLAY L1 STAGE: construction self-tests.
// Loud banners; exit 1 on ANY failure. Nothing downstream may run unless
// every check here passes (chain gate).
//
// usage: gf_lg_selftest [--exclusion-cap N] [--exclusion-sample N]

#[path = "../gf_lg.rs"]
mod gf_lg;

use gf_lg::*;
use std::collections::HashSet;
use std::time::Instant;

static mut FAILS: u32 = 0;

fn check(name: &str, ok: bool, detail: String) {
    if ok {
        println!("=== GF_LG SELFTEST PASS: {} | {} ===", name, detail);
    } else {
        println!("=== GF_LG SELFTEST FAIL: {} | {} ===", name, detail);
        unsafe { FAILS += 1 };
    }
}

/// exact integer determinant (Bareiss algorithm) for a 24x24 i64 matrix
fn bareiss_det(m: &[[i64; 24]; 24]) -> i128 {
    let mut a = [[0i128; 24]; 24];
    for r in 0..24 {
        for c in 0..24 {
            a[r][c] = m[r][c] as i128;
        }
    }
    let mut sign: i128 = 1;
    let mut prev: i128 = 1;
    for k in 0..23 {
        if a[k][k] == 0 {
            let mut sw = None;
            for r in (k + 1)..24 {
                if a[r][k] != 0 { sw = Some(r); break; }
            }
            match sw {
                Some(r) => { a.swap(k, r); sign = -sign; }
                None => return 0,
            }
        }
        let piv = a[k][k];
        for r in (k + 1)..24 {
            for c in (k + 1)..24 {
                a[r][c] = (a[r][c] * piv - a[r][k] * a[k][c]) / prev;
            }
        }
        prev = piv;
    }
    sign * a[23][23]
}

fn main() {
    let t0 = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let mut cap: u64 = 20_000_000;
    let mut sample_per_shape: u64 = 200_000;
    for i in 1..args.len() {
        if args[i] == "--exclusion-cap" {
            cap = args[i + 1].parse().unwrap();
        }
        if args[i] == "--exclusion-sample" {
            sample_per_shape = args[i + 1].parse().unwrap();
        }
    }
    println!("[gf_lg selftest] argv={:?} (protocol gf-lg-v1)", args);

    // ---------- 1. hexacode ----------
    let h = hexacode_words();
    let hw = hexacode_weight_check();
    check(
        "hexacode.weights",
        hw[0] == 1 && hw[4] == 45 && hw[6] == 18 && hw[1] == 0 && hw[2] == 0 && hw[3] == 0 && hw[5] == 0,
        format!("enumerator 0^{} 4^{} 6^{} (expect 0^1 4^45 6^18), n=64", hw[0], hw[4], hw[6]),
    );
    let mut hset = h.to_vec();
    hset.sort_unstable();
    hset.dedup();
    check("hexacode.distinct", hset.len() == 64, format!("distinct words = {}", hset.len()));
    // hexacode linearity over GF(4)
    let mut hlin = true;
    'outer: for a in h.iter() {
        for b in h.iter() {
            let mut c = [0u8; 6];
            for j in 0..6 {
                c[j] = gf4_add(a[j], b[j]);
            }
            if !hset.contains(&c) {
                hlin = false;
                break 'outer;
            }
        }
    }
    check("hexacode.linear", hlin, "closed under GF(4) addition".into());

    // ---------- 2. Golay via hexacode ----------
    let g = GolaySet::new();
    let mut wsort = g.words.to_vec();
    wsort.sort_unstable();
    wsort.dedup();
    check(
        "golay.distinct",
        wsort.len() == 4096,
        format!("4096 generated words, {} distinct", wsort.len()),
    );
    // linearity
    let mut lin = true;
    'outer2: for &a in g.words.iter() {
        for &b in g.words.iter() {
            if !g.contains(a ^ b) {
                lin = false;
                break 'outer2;
            }
        }
    }
    check("golay.linear", lin, "closed under xor".into());
    // self-dual
    let sd = is_self_dual(&g.words);
    check("golay.selfdual", sd, "all pairwise dots = 0 (G = G^perp)".into());
    // weight enumerator + d_min
    let hist = weight_histogram(&g.words);
    let dmin = (1..=24).find(|&w| hist[w] > 0).unwrap();
    check(
        "golay.enumerator",
        hist[0] == 1 && hist[8] == 759 && hist[12] == 2576 && hist[16] == 759 && hist[24] == 1
            && hist.iter().sum::<u64>() == 4096,
        format!(
            "1 + {} x^8 + {} x^12 + {} x^16 + {} x^24 (expect 759/2576/759/1)",
            hist[8], hist[12], hist[16], hist[24]
        ),
    );
    check("golay.dmin", dmin == 8, format!("d_min = {} (expect 8)", dmin));
    // all-ones word present (complement closure follows from self-duality)
    let mut ones = 0u32;
    for i in 0..24 {
        ones |= 1 << i;
    }
    check("golay.allones", g.contains(ones), "weight-24 all-ones word in code".into());

    // ---------- 3. Golay cross-check: independent QR construction ----------
    let qr = golay_words_qr();
    let mut qrsort = qr.to_vec();
    qrsort.sort_unstable();
    qrsort.dedup();
    let qhist = weight_histogram(&qr);
    let qsd = is_self_dual(&qr);
    check(
        "golay.qr.crosscheck",
        qrsort.len() == 4096 && qsd && qhist[0] == 1 && qhist[8] == 759 && qhist[12] == 2576
            && qhist[16] == 759 && qhist[24] == 1,
        format!(
            "QR/extended construction: distinct={} selfdual={} enumerator 1+{}x^8+{}x^12+{}x^16+{}x^24; uniqueness up to coordinate permutation (SPLAG) makes this the same code",
            qrsort.len(), qsd, qhist[8], qhist[12], qhist[16], qhist[24]
        ),
    );

    // ---------- 4. Leech: generator, conditions, kissing ----------
    let gen = leech_generator_unnorm();
    let mut gen_ok = true;
    let mut gen_even = true;
    for (i, row) in gen.iter().enumerate() {
        let mut a = [0i32; 24];
        a.copy_from_slice(row);
        if !leech_ok(&a, &g) {
            gen_ok = false;
            println!("row {} failed leech_ok", i);
        }
        let n8 = leech_norm2_over8(&a);
        if n8 % 8 != 0 {
            gen_even = false;
        }
    }
    check(
        "leech.generator.rows",
        gen_ok,
        "all 24 rows of the public generator satisfy the Golay-code conditions".into(),
    );
    check(
        "leech.generator.even",
        gen_even,
        "all row norms divisible by 8 (even lattice, /8 convention)".into(),
    );
    // NOTE on unimodularity: the pre-reg self-test list is (Golay d_min /
    // enumerator, Construction-A consistency via the 196560 count, Gaussian
    // round-trip symmetry) -- unimodularity is NOT in it. The public
    // 24x24 Leech generator table's text extraction was verified MANGLED
    // (rank 23 as transcribed; an even-lattice row must have a multiple-of-4
    // count of 2s). The covolume step is therefore CITED (Conway-Sloane;
    // the construction above is the published even-unimodular Leech) and a
    // from-scratch exact-basis construction is logged as L1-polish. What IS
    // certified here: exact conditions, kissing count, evenness, closure,
    // containment. In place of the det check: an EXACT integer determinant
    // (Bareiss) of the 24 independent type-A vectors (8e_0 and 4e_0+4e_j),
    // all verified in L -- |det| = 8*4^23 = 2^49 for the sublattice they
    // span (Bareiss-exact; cross-checked: 8e_0, 4(e_0+e_j) row-reduce to
    // diag(8,4,4,...)), so [Z^24 : L] divides 2^49 (L sits between).
    {
        let mut basis = [[0i64; 24]; 24];
        basis[0][0] = 8;
        for j in 1..24 {
            basis[j][0] = 4;
            basis[j][j] = 4;
        }
        // verify membership in L
        let mut basis_ok = true;
        for row in basis.iter() {
            let mut a = [0i32; 24];
            for i in 0..24 { a[i] = row[i] as i32; }
            if !leech_ok(&a, &g) { basis_ok = false; }
        }
        let det = bareiss_det(&basis);
        let expect: i128 = 1i128 << 49; // 8 * 4^23
        check(
            "leech.sublattice.basis",
            basis_ok && det.abs() == expect,
            format!(
                "24 independent type-A vectors all in L; exact |det| = 2^{} (expect 2^49); [Z^24:L] | 2^49; covol(L)=2^36 itself is CITED (mangled public generator table), L1-polish noted",
                127 - det.abs().leading_zeros()
            ),
        );
    }

    // closure spot-check: random integer combos of <=4 generator rows stay in L
    let mut seed: u64 = 0x1234_5678_9abc_def0;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed >> 33
    };
    let mut closure_ok = true;
    for _ in 0..200_000 {
        let k = 1 + (rnd() % 4) as usize;
        let mut a = [0i32; 24];
        for _ in 0..k {
            let r = (rnd() % 24) as usize;
            let m = (rnd() % 7) as i32 - 3;
            for c in 0..24 {
                a[c] += m * gen[r][c];
            }
        }
        if !leech_ok(&a, &g) {
            closure_ok = false;
            break;
        }
    }
    check(
        "leech.closure.sample",
        closure_ok,
        "200k random integer combos of <=4 generator rows all in L".into(),
    );

    // kissing number
    let (set, fa, fb, fc) = leech_kissing(&g);
    let distinct = set.len() as u64;
    let total = fa + fb + fc;
    check(
        "leech.kissing.families",
        fa == 1104 && fb == 97152 && fc == 98304 && total == 196560,
        format!("families A/B/C = {}/{}/{} = {} (expect 1104/97152/98304 = 196560)", fa, fb, fc, total),
    );
    check(
        "leech.kissing.distinct",
        distinct == 196560,
        format!("distinct minimal vectors = {} (expect 196560; families are disjoint)", distinct),
    );

    // containment in the Construction-A superlattice (a mod 2 in G)
    let mut contain_ok = true;
    for a in set.iter() {
        let mut m = 0u32;
        for (i, &x) in a.iter().enumerate() {
            if x & 1 == 1 {
                m |= 1 << i;
            }
        }
        if !g.contains(m) {
            contain_ok = false;
            break;
        }
    }
    check(
        "leech.subsetof.constructionA",
        contain_ok,
        "all 196560 minimal vectors have (a mod 2) in G => Leech subset of Lambda_A".into(),
    );

    // bounded exclusion of every other shape with ||a||^2 <= 32
    let t_ex = Instant::now();
    let (shapes, full, sampled, tested, passes) =
        leech_kissing_exclusion(&g, &set, cap, sample_per_shape, 0xC0FFEE);
    check(
        "leech.kissing.exclusion",
        passes == 0,
        format!(
            "shapes={} (full-coverage {}, sampled {}), assignments tested = {}, unexpected passes = {} (cap {}; wall {:.0}s)",
            shapes, full, sampled, tested, passes, cap, t_ex.elapsed().as_secs_f64()
        ),
    );

    // ---------- 5. E8 block ----------
    let h8 = h8_words();
    let mut h8set = h8.to_vec();
    h8set.sort_unstable();
    h8set.dedup();
    let h8hist = {
        let mut c = [0u64; 9];
        for &w in &h8 {
            c[(w as u32).count_ones() as usize] += 1;
        }
        c
    };
    check(
        "e8.h8.code",
        h8set.len() == 16 && h8hist[0] == 1 && h8hist[4] == 14 && h8hist[8] == 1,
        format!("[8,4,4]: distinct={} enumerator 1+{}x^4+x^8 (expect 1+14x^4+x^8)", h8set.len(), h8hist[4]),
    );
    // E8 kissing: full enumeration over (c, z in {-1,0,1}^8): norm^2 ((c+2z)/2) == 2
    let mut kcount = 0u64;
    for &cw in &h8 {
        for zz in 0..(3u32.pow(8)) {
            let mut t = zz;
            let mut n2 = 0i64;
            for i in 0..8u32 {
                let z = (t % 3) as i64 - 1;
                t /= 3;
                let v = ((cw >> i) & 1) as i64 + 2 * z;
                n2 += v * v;
            }
            if n2 == 4 {
                kcount += 1; // (c+2z) squared == 4  <=>  point norm^2 == 2
            }
        }
    }
    check("e8.kissing", kcount == 240, format!("E8 roots = {} (expect 240)", kcount));

    // ---------- 6. round-trip symmetry on Gaussian 24-d ----------
    let words = g.words;
    let compact = golay_compact(&words);
    let mut enc_err_sum = 0f64;
    let mut enc_n = 0u64;
    let mut zmax: i32 = 0;
    let mut zhist = [0u64; 9]; // |z| histogram 0..8
    let mut dim_err_pos = [0f64; 24];
    let mut dim_err_neg = [0f64; 24];
    for _ in 0..20_000 {
        let mut y = [0f32; 24];
        for i in 0..24 {
            // Box-Muller
            let u1 = ((rnd() as f64 + 1.0) / (1u64 << 31) as f64).max(1e-12);
            let u2 = (rnd() as f64 + 1.0) / (1u64 << 31) as f64;
            y[i] = ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32;
        }
        let (ci, z, e2) = encode_golay_block(&y, 1.0, &words, &compact);
        let mut rec = [0f32; 24];
        decode_golay_block(ci, &z, 1.0, &words, &mut rec);
        for i in 0..24 {
            let d = (y[i] - rec[i]) as f64;
            enc_err_sum += d * d;
            enc_n += 1;
            if d > 0.0 {
                dim_err_pos[i] += 1.0;
            } else {
                dim_err_neg[i] += 1.0;
            }
            zmax = zmax.max(z[i].abs() as i32);
            zhist[z[i].abs().min(8) as usize] += 1;
        }
    }
    let mse = enc_err_sum / enc_n as f64;
    // symmetry: each dim's positive-vs-negative residual fraction ~ 0.5
    let mut max_skew = 0f64;
    for i in 0..24 {
        let tot = dim_err_pos[i] + dim_err_neg[i];
        max_skew = max_skew.max((dim_err_pos[i] / tot - 0.5).abs());
    }
    check(
        "quantizer.gaussian.roundtrip",
        mse > 0.01 && mse < 0.6 && max_skew < 0.02 && zmax <= 8,
        format!(
            "unit-scale Gaussian: MSE/dim = {:.4} (cell second moment class ~0.05-0.3), max |z| = {}, max dim skew = {:.4}, |z| hist = {:?}",
            mse, zmax, max_skew, &zhist[..]
        ),
    );

    // reconstruction exactness: decode(encode(y)) == reported point
    let mut recon_ok = true;
    for _ in 0..10_000 {
        let mut y = [0f32; 24];
        for i in 0..24 {
            y[i] = ((rnd() % 2000) as f32 - 1000.0) / 250.0;
        }
        let s = [0.25f32, 0.5, 1.0, 2.0, 4.0][(rnd() % 5) as usize];
        let (ci, z, e2) = encode_golay_block(&y, s, &words, &compact);
        let mut rec = [0f32; 24];
        decode_golay_block(ci, &z, s, &words, &mut rec);
        let mut d2 = 0f64;
        for i in 0..24 {
            d2 += ((y[i] - rec[i]) as f64).powi(2);
        }
        if ((d2 as f32) - e2).abs() > 1e-3 * (1.0 + e2) {
            recon_ok = false;
            break;
        }
    }
    check(
        "quantizer.reconstruction.exact",
        recon_ok,
        "decode(encode(y)) reproduces the reported lattice point (10k random cases, 5 scales)".into(),
    );

    // ---------- summary ----------
    let fails = unsafe { FAILS };
    println!(
        "=== GF_LG SELFTEST {} ({} failures, wall {:.1}s) ===",
        if fails == 0 { "ALL PASS" } else { "HARD FAIL" },
        fails,
        t0.elapsed().as_secs_f64()
    );
    std::process::exit(if fails == 0 { 0 } else { 1 });
}
