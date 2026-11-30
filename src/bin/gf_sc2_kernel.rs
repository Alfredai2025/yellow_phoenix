// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer
//
// gf_sc2_kernel.rs — TRACK A SC2-c kernel micro-bench + fidelity gate
// (protocol gf-sc2c-v1, PRE-REG ledger 2026-10-25 ~01:5x).
//
// MISSION: (1) FIDELITY — the batch int SIMD kernel (sc2_kernel, the SAME
// body the YP_CORE=3 walk arm calls) must equal the scalar int dot EXACTLY
// (max|delta| = 0) on >=20M real (query,node) dots; (2) MICRO — ns/eval of
// the kernel vs the scalar reference on staged-block-shaped batches (32 ids)
// over the real 1M corpus, sidecar stride AND (if argv[10] given) the fused
// 320B SC2-row stride (codes at +256, the SC2-d substrate); (3) droplet leg
// pairing: this bin is the M3 arm of the cross-arch pair (the droplet runs
// the standalone twin; x86 numbers are SCOUT/non-bankable).
//
// usage: gf_sc2_kernel <codes.u8> <sv.f32> <norm.f32> <P.f32> <levels.f32> \
//                      <rv.f32> <queries.f32> [nq] [evals_per_q] [sc2rows]

use std::convert::TryInto;
use std::time::Instant;

const S_BITS: i32 = 8;   // SC2 frozen algebra (SC2_0_SPEC)
const E_REF: i32 = 7;    // SCALE_REF = 2^7 (data-derived, this corpus)

fn read_f32(path: &str) -> Vec<f32> {
    std::fs::read(path).expect("read f32 file").chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

struct IntPrep {
    t01: Vec<i16>,
    t23: Vec<i16>,
    p_sel: i32,
}

/// SC2 int query prep — verbatim the sc_core::sc2_prep table algebra
/// (s = 8, the P balance/fit loop, i16 pair tables, asserted bounds).
fn int_prep(qp: &[f32], lv: &[f32], gg: usize) -> IntPrep {
    let mut lint = [0i32; 4];
    for c in 0..4 { lint[c] = (lv[c] as f64 * (1i64 << S_BITS) as f64).round() as i32; }
    assert_eq!(lint, [-34, -10, 10, 34], "frozen L mismatch");
    let abs_l: [i32; 4] = [lint[0].abs(), lint[1].abs(), lint[2].abs(), lint[3].abs()];
    let max_abs_l = *abs_l.iter().max().unwrap();
    let dd = gg * 4;
    let l1_abs: f64 = qp[..dd].iter().map(|&v| (v as f64).abs()).sum();
    let max_qp = qp[..dd].iter().map(|&v| v.abs()).fold(0f32, f32::max) as f64;
    let mut psel: i32 = 1;
    for p in 1..=12i32 {
        let term_q = (1u64 << (p - 1).max(0)) as f64 * l1_abs;
        let bal_ok = term_q <= dd as f64 * max_abs_l as f64 / 2.0;
        let qpq_max = (max_qp * (1u64 << p) as f64 + 0.5).ceil();
        let fit_ok = 2.0 * max_abs_l as f64 * qpq_max <= i16::MAX as f64;
        if bal_ok && fit_ok { psel = p; } else { break; }
    }
    let sc = (1i64 << psel) as f64;
    let mut qpq = vec![0i32; dd];
    for j in 0..dd { qpq[j] = (qp[j] as f64 * sc).round() as i32; }
    let mut t01 = vec![0i16; gg * 16];
    let mut t23 = vec![0i16; gg * 16];
    for g in 0..gg {
        for ci in 0..4 { for cj in 0..4 {
            let a01 = lint[ci] * qpq[4 * g] + lint[cj] * qpq[4 * g + 1];
            let a23 = lint[ci] * qpq[4 * g + 2] + lint[cj] * qpq[4 * g + 3];
            assert!(a01.abs() <= i16::MAX as i32 && a23.abs() <= i16::MAX as i32, "table overflow");
            t01[g * 16 + (ci << 2) + cj] = a01 as i16;
            t23[g * 16 + (ci << 2) + cj] = a23 as i16;
        }}
    }
    IntPrep { t01, t23, p_sel: psel }
}

fn main() {
    eprintln!("[gate] PROTOCOL=gf-sc2c-v1 (SC2-c batch int SIMD kernel micro+fidelity) argv={:?}",
        std::env::args().collect::<Vec<_>>());
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 8 {
        eprintln!("usage: {} <codes.u8> <sv.f32> <norm.f32> <P.f32> <levels.f32> <rv.f32> \
                   <queries.f32> [nq] [evals_per_q] [sc2rows]", a[0]);
        std::process::exit(2);
    }
    let codes = std::fs::read(&a[1]).expect("codes");
    let sv = read_f32(&a[2]);
    let nr = read_f32(&a[3]);
    let p_mat = read_f32(&a[4]);
    let lv_full = read_f32(&a[5]);
    assert!(lv_full.len() == 4, "SC2 is 2-bit (4 levels)");
    let rv = read_f32(&a[6]);
    let (m, d) = pams::rabitq::infer_m_d(p_mat.len());
    assert!(m == 1, "single rotation (m==1)");
    let n = nr.len();
    let gg = d / 4;
    assert!(codes.len() == n * gg, "codes must be [N, d/4]");
    eprintln!("[gate] NATIVEd: d={d} n={n} gg={gg} row_bytes={gg}");

    let qbytes = std::fs::read(&a[7]).expect("queries.f32");
    assert!(qbytes.len() % (d * 4) == 0, "queries file not d-aligned");
    let nq_all = qbytes.len() / (d * 4);
    let nq: usize = a.get(8).and_then(|s| s.parse().ok()).unwrap_or(8).min(nq_all);
    let evals_per_q: usize = a.get(9).and_then(|s| s.parse().ok()).unwrap_or(2_600_000);
    let rows: Option<Vec<u8>> = a.get(10).filter(|s| !s.is_empty()).map(|s| std::fs::read(s).expect("sc2rows"));
    if let Some(r) = &rows {
        assert!(r.len() == n * 320 + 64, "sc2rows size != 64 + N*320");
    }
    eprintln!("[gate] nq={nq} evals_per_q={evals_per_q} -> {:.1}M fidelity dots{}",
        nq as f64 * evals_per_q as f64 / 1e6,
        if rows.is_some() { " + fused-320B leg" } else { "" });

    let engine = pams::rabitq::Rabitq::from_files_2bit(&codes, &sv, &nr, &p_mat, lv_full.clone(), &rv);

    // x86 split-table prep (built once per query, walk-class cost).
    #[cfg(target_arch = "x86_64")]
    eprintln!("[gate] arch=x86_64 (AVX2 arm when detected; VNNI garnish runtime-gated)");
    #[cfg(target_arch = "aarch64")]
    eprintln!("[gate] arch=aarch64 (NEON vqtbl1q arm)");

    let mut fid_max_delta = 0i64;
    let mut fid_dots = 0u64;
    let mut kernel_ns: Vec<f64> = Vec::new();
    let mut scalar_ns: Vec<f64> = Vec::new();
    let mut kernel_ns_fused: Vec<f64> = Vec::new();
    let mut t_fid_us = 0f64;
    let mut warm = 0i64;

    for qi in 0..nq {
        let q: Vec<f32> = qbytes[qi * d * 4..(qi + 1) * d * 4]
            .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let qq = engine.prep(&q);
        let qp = &qq.qp[..d];
        let prep = int_prep(qp, &lv_full, gg);
        if qi == 0 {
            eprintln!("[gate] P={} (query 0); table build OK", prep.p_sel);
        }
        let xprep = pams::rabitq::sc2_kernel::build_split_prep(&prep.t01, &prep.t23, gg);
        #[cfg(target_arch = "x86_64")]
        let pairs01 = pams::rabitq::sc2_kernel::build_vnni_pairs(&prep.t01, gg);
        #[cfg(target_arch = "x86_64")]
        let pairs23 = pams::rabitq::sc2_kernel::build_vnni_pairs(&prep.t23, gg);

        // deterministic id blocks (identical for every leg/arch — paired).
        let nblocks = evals_per_q / 32;
        let mut ids: Vec<u32> = Vec::with_capacity(nblocks * 32);
        let mut x: u64 = 0x9E3779B97F4A7C15u64.wrapping_add(qi as u64);
        for _ in 0..nblocks * 32 {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            ids.push((x % n as u64) as u32);
        }

        let mut out_k = [0i32; 32];
        let mut out_s = [0i32; 32];
        let mut out_v = [0i32; 32];

        // ---- fidelity: kernel == scalar EXACTLY (R5-class contract) ----
        let t0 = Instant::now();
        for blk in ids.chunks_exact(32) {
            pams::rabitq::sc2_kernel::dot_int_rows_scalar(
                &codes, blk, gg, 0, gg, &prep.t01, &prep.t23, &mut out_s);
            unsafe {
                #[cfg(target_arch = "aarch64")]
                pams::rabitq::sc2_kernel::dot_int_batch(
                    &xprep, &codes, blk, gg, 0, gg, &mut out_k);
                #[cfg(target_arch = "x86_64")]
                pams::rabitq::sc2_kernel::dot_int_batch_x86(
                    &xprep, &prep.t01, &prep.t23, &codes, blk, gg, 0, gg, &mut out_k);
            }
            for j in 0..32 {
                let dl = (out_k[j] as i64 - out_s[j] as i64).abs();
                if dl > fid_max_delta { fid_max_delta = dl; }
            }
            fid_dots += 32;
            warm = warm.wrapping_add(out_k[0] as i64);
        }
        t_fid_us += t0.elapsed().as_secs_f64() * 1e6;

        // ---- timing: scalar reference ----
        let t0 = Instant::now();
        let mut chk = 0i64;
        for blk in ids.chunks_exact(32) {
            pams::rabitq::sc2_kernel::dot_int_rows_scalar(
                &codes, blk, gg, 0, gg, &prep.t01, &prep.t23, &mut out_s);
            chk = chk.wrapping_add(out_s[0] as i64);
        }
        let el = t0.elapsed().as_secs_f64();
        scalar_ns.push(el * 1e9 / evals_per_q as f64);

        // ---- timing: batch kernel (sidecar stride) ----
        let t0 = Instant::now();
        for blk in ids.chunks_exact(32) {
            unsafe {
                #[cfg(target_arch = "aarch64")]
                pams::rabitq::sc2_kernel::dot_int_batch(
                    &xprep, &codes, blk, gg, 0, gg, &mut out_k);
                #[cfg(target_arch = "x86_64")]
                pams::rabitq::sc2_kernel::dot_int_batch_x86(
                    &xprep, &prep.t01, &prep.t23, &codes, blk, gg, 0, gg, &mut out_k);
            }
            chk = chk.wrapping_add(out_k[0] as i64);
        }
        let el = t0.elapsed().as_secs_f64();
        kernel_ns.push(el * 1e9 / evals_per_q as f64);

        // ---- x86: VNNI garnish leg (fidelity + timing, when detected) ----
        #[cfg(target_arch = "x86_64")]
        {
            let ran = unsafe {
                pams::rabitq::sc2_kernel::dot_int_batch_vnni_dispatch(
                    &pairs01, &pairs23, &prep.t01, &prep.t23, &codes,
                    &ids[..32], gg, 0, gg, &mut out_v)
            };
            if ran {
                let mut vm = 0i64;
                pams::rabitq::sc2_kernel::dot_int_rows_scalar(
                    &codes, &ids[..32], gg, 0, gg, &prep.t01, &prep.t23, &mut out_s);
                for j in 0..32 { vm = vm.max((out_v[j] as i64 - out_s[j] as i64).abs()); }
                if vm > fid_max_delta { fid_max_delta = vm; }
                let t0 = Instant::now();
                for blk in ids.chunks_exact(32) {
                    unsafe {
                        pams::rabitq::sc2_kernel::dot_int_batch_vnni_dispatch(
                            &pairs01, &pairs23, &prep.t01, &prep.t23, &codes,
                            blk, gg, 0, gg, &mut out_v);
                    }
                    chk = chk.wrapping_add(out_v[0] as i64);
                }
                let el = t0.elapsed().as_secs_f64();
                eprintln!("[gate] q{} VNNI-garnish leg: {:.1}ns/eval (fidelity max|d|={} this leg)",
                    qi, el * 1e9 / evals_per_q as f64, vm);
            }
        }

        // ---- fused-320B leg (timing + fidelity; the SC2-d substrate) ----
        if let Some(r) = &rows {
            let t0 = Instant::now();
            for blk in ids.chunks_exact(32) {
                unsafe {
                    #[cfg(target_arch = "aarch64")]
                    pams::rabitq::sc2_kernel::dot_int_batch(
                        &xprep, r, blk, 320, 256, gg, &mut out_k);
                    #[cfg(target_arch = "x86_64")]
                    pams::rabitq::sc2_kernel::dot_int_batch_x86(
                        &xprep, &prep.t01, &prep.t23, r, blk, 320, 256, gg, &mut out_k);
                }
                chk = chk.wrapping_add(out_k[0] as i64);
            }
            let el = t0.elapsed().as_secs_f64();
            kernel_ns_fused.push(el * 1e9 / evals_per_q as f64);
            // fused-stride fidelity on a sample of blocks
            let mut fm = 0i64;
            for blk in ids.chunks_exact(32).take(64) {
                pams::rabitq::sc2_kernel::dot_int_rows_scalar(
                    r, blk, 320, 256, gg, &prep.t01, &prep.t23, &mut out_s);
                unsafe {
                    #[cfg(target_arch = "aarch64")]
                    pams::rabitq::sc2_kernel::dot_int_batch(
                        &xprep, r, blk, 320, 256, gg, &mut out_k);
                    #[cfg(target_arch = "x86_64")]
                    pams::rabitq::sc2_kernel::dot_int_batch_x86(
                        &xprep, &prep.t01, &prep.t23, r, blk, 320, 256, gg, &mut out_k);
                }
                for j in 0..32 { fm = fm.max((out_k[j] as i64 - out_s[j] as i64).abs()); }
            }
            if fm > fid_max_delta { fid_max_delta = fm; }
            fid_dots += 64 * 32;
        }
        warm = warm.wrapping_add(chk);
    }

    kernel_ns.sort_by(|x, y| x.partial_cmp(y).unwrap());
    scalar_ns.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let med = |v: &[f64]| v[v.len() / 2];
    eprintln!("[gate] FIDELITY: dots={} max|kernel-scalar|={} (0 required) t={:.0}us",
        fid_dots, fid_max_delta, t_fid_us);
    eprintln!("[gate] TIMING (M3 SCOUT*, Xeon=M3/2.4): scalar={:.1} ns/eval (median {:.1}, min {:.1})",
        med(&scalar_ns), med(&scalar_ns), scalar_ns[0]);
    eprintln!("[gate] TIMING: batch-kernel={:.1} ns/eval (median {:.1}, min {:.1}) speedup={:.2}x",
        med(&kernel_ns), med(&kernel_ns), kernel_ns[0], med(&scalar_ns) / med(&kernel_ns));
    if !kernel_ns_fused.is_empty() {
        kernel_ns_fused.sort_by(|x, y| x.partial_cmp(y).unwrap());
        eprintln!("[gate] TIMING: batch-kernel FUSED-320B={:.1} ns/eval (median {:.1}, min {:.1})",
            med(&kernel_ns_fused), med(&kernel_ns_fused), kernel_ns_fused[0]);
    }
    let micro_pass = med(&kernel_ns) <= 60.0;
    let fid_pass = fid_max_delta == 0;
    eprintln!("[gate] VERDICT micro<={}60ns: {} | fidelity EXACT: {} | checksum={}",
        if micro_pass { "" } else { "NOT " },
        if micro_pass { "PASS" } else { "FAIL" },
        if fid_pass { "PASS" } else { "FAIL" }, warm);
    if !(micro_pass && fid_pass) { std::process::exit(1); }
}
