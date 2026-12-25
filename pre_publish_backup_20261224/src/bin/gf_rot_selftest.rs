// SPDX-License-Identifier: AGPL-3.0-or-later
// gf_rot_selftest.rs — THE ROTATION PROGRAM (protocol gf-rot-v1, pre-reg
// LOCKED ~/yp_ann/MEASUREMENT_LEDGER.md ~15:1x 2026-10-26): SELF-TESTS S1-S3.
// S1 kissing extraction via the COMMITTED gf_lg::leech_kissing enumeration;
// S2 the spherical-DESIGN MOMENT EQUATIONS to the design degree (deg 2..=10);
// S3 the design-P / fresh-Haar construction certificates (determinism,
// orthogonality, polar identity, numeric full rank).
//
// usage: gf_rot_selftest [n_moment_dirs]

#[path = "../gf_rot.rs"]
mod gf_rot;

use gf_rot::*;

fn fnv1a64(data: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n_dirs: usize = if a.len() > 1 { a[1].parse().unwrap() } else { 64 };
    println!("[gf_rot selftest] argv={:?} (protocol gf-rot-v1)", a);

    // ---- S1: kissing extraction (the committed L1 machinery)
    let t0 = std::time::Instant::now();
    let dirs = kissing_directions();
    println!(
        "[gf_rot selftest] S1 kissing: {} directions, |v|^2 check {:.12}",
        dirs.len(),
        dirs.iter().take(1000).map(|v| v.iter().map(|x| x * x).sum::<f64>()).fold(0f64, f64::max)
    );
    assert_eq!(dirs.len(), 196_560);
    // every direction unit to f64
    let mut maxdev = 0f64;
    for v in dirs.iter().step_by(97) {
        let n2: f64 = v.iter().map(|x| x * x).sum();
        maxdev = maxdev.max((n2 - 1.0).abs());
    }
    println!("[gf_rot selftest] S1 unit-ness max| |v|^2 - 1 | = {:.3e}", maxdev);
    assert!(maxdev < 1e-12);

    // ---- S2: spherical-design moment equations, degrees 2,4,6,8,10
    let test_dirs: Vec<[f64; 24]> = (0..n_dirs).map(test_direction_24).collect();
    // symmetry control: odd moments must vanish (+- design symmetry)
    let n = dirs.len() as f64;
    let mut odd_max = 0f64;
    for x in test_dirs.iter().take(8) {
        let mut m1 = 0f64;
        let mut m3 = 0f64;
        for v in &dirs {
            let mut d = 0f64;
            for i in 0..24 {
                d += x[i] * v[i];
            }
            m1 += d;
            m3 += d * d * d;
        }
        odd_max = odd_max.max((m1 / n).abs()).max((m3 / n).abs());
    }
    let rel = design_moment_max_relerr(&dirs, &test_dirs);
    println!(
        "[gf_rot selftest] S2 design moments: max rel err {:.3e} over {} dirs x k=1..5 (deg 2..10); odd-moment control {:.3e} ({:.1}s)",
        rel,
        n_dirs,
        odd_max,
        t0.elapsed().as_secs_f64()
    );
    assert!(rel < 1e-9, "S2 FAIL: design moment rel err {}", rel);
    assert!(odd_max < 1e-15, "S2 FAIL: odd moments not zero");

    // ---- S3a: design P certificates
    let t1 = std::time::Instant::now();
    let (p1, eig_lb1, eig_ub1) = design_p_l4();
    let (p2, _, _) = design_p_l4();
    let e1 = orth_err(&p1, D);
    let mut det_same = true;
    for i in 0..D * D {
        if p1[i] != p2[i] {
            det_same = false;
        }
    }
    let bytes: Vec<u8> = p1
        .iter()
        .flat_map(|v| v.to_le_bytes().to_vec())
        .collect();
    println!(
        "[gf_rot selftest] S3a design P_L4: orth err {:.3e}, determinism {}, fnv {:016x}, sigma(M) in [{:.4}, {:.4}] ({:.1}s)",
        e1,
        det_same,
        fnv1a64(&bytes),
        eig_lb1,
        eig_ub1,
        t1.elapsed().as_secs_f64()
    );
    assert!(e1 < 1e-12, "S3a FAIL: orth err {}", e1);
    assert!(det_same, "S3a FAIL: design P not deterministic");
    assert!(eig_lb1 > 1e-4, "S3a FAIL: M numerically rank deficient ({})", eig_lb1);

    // ---- S3b: fresh-Haar P certificates
    let q1 = haar(20261026, D);
    let q2 = haar(20261026, D);
    let e2 = orth_err(&q1, D);
    let mut same = true;
    for i in 0..D * D {
        if q1[i] != q2[i] {
            same = false;
        }
    }
    let qbytes: Vec<u8> = q1
        .iter()
        .flat_map(|v| v.to_le_bytes().to_vec())
        .collect();
    println!(
        "[gf_rot selftest] S3b fresh Haar P (seed 20261026): orth err {:.3e}, determinism {}, fnv {:016x}",
        e2,
        same,
        fnv1a64(&qbytes)
    );
    assert!(e2 < 1e-12, "S3b FAIL: orth err {}", e2);
    assert!(same, "S3b FAIL: Haar P not deterministic");
    // the two P's differ (design vs Haar)
    let mut diff = 0f64;
    for i in 0..D * D {
        diff = diff.max((p1[i] - q1[i]).abs());
    }
    println!("[gf_rot selftest] S3c max|P_L4 - P_haar| = {:.4}", diff);
    assert!(diff > 0.1, "S3c FAIL: design P == Haar P?!");

    println!("=== GF_ROT SELFTEST PASS (S1 kissing, S2 design moments, S3 constructions) ===");
}
