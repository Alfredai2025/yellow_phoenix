// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer
//
// gf_b_kernel.rs — TRACK B B-phase-2 GATE B2: the K1 int-gather batch kernel
// micro-bench + fidelity gate (protocol gf-b-v1; design doc
// ~/yp_ann/DESIGN_GF_B_KERNEL_20261025.md — the M f32 epilogue resolution
// BINDS; B2/B3 predictions locked there BEFORE any gate run).
//
// MISSION: (1) FIDELITY — the M=4 batch kernel (gf_b_kernel, the SAME body
// the B3 walk calls) must equal the scalar doubled-table int gather EXACTLY
// (max|delta| = 0) on >=20M real (query,node,rotation) dots; (2) MICRO —
// ns/eval of the kernel vs the scalar reference on staged-block-shaped
// batches (32 ids) over the real 1M corpus M=4 codes (64B interleaved
// rows), plus the M f32 FMA epilogue leg (fused est + K recon, the B3
// per-lane cost); (3) droplet leg pairing: this bin is the M3 arm of the
// cross-arch pair (the droplet runs the standalone twin; x86 numbers are
// SCOUT/non-bankable).
//
// BAR (pre-reg locked): kernel <= 1.5x the 2-bit SC2-c kernel's 17.0 ns/eval
// = 25.5 ns/eval on M3 (prediction 20-30 ns); droplet x86 leg labeled.
//
// usage: gf_b_kernel <codes_m4.u8> <sv_m4.f32> <norm.f32> <P_m4.f32> \
//                    <queries.f32> [nq] [evals_per_q]

use std::convert::TryInto;
use std::time::Instant;

#[path = "../gf_b_kernel.rs"]
mod gf_b_kernel;

const D: usize = 128;
const M: usize = 4;
const PLANE: usize = D / 8; // 16B per rotation plane
const ROWB: usize = M * PLANE; // 64B interleaved row
const E_REF: i32 = 7;      // SCALE_REF = 2^7 (banked SC2 manifest; B's K
                           // coefficient 2*nr <= the champion's k_inv=2nr/sv
                           // => the same e_ref is strictly INSIDE headroom)
const SQRT_D: f32 = 11.3137085; // sqrt(128)

fn read_f32(path: &str) -> Vec<f32> {
    std::fs::read(path).expect("read f32 file").chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

struct Lcg(u64);
impl Lcg {
    fn next_n(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % n
    }
}

/// Per-query prep (the design doc estimator, int form):
///   qhat = q/nr_q; per rotation qp = P_m qhat (f32 sgemv, B1 verbatim);
///   ONE global P per query (A1.1); qp_q = round(qp*2^P) (i32);
///   doubled nibble tables thi/tlo (i16, the SC2-c class);
///   sq_m = sum_j qp_q[j] (the kernel's `- sq_m` epilogue constant).
fn main() {
    eprintln!("[gate] PROTOCOL=gf-b-v1 (TRACK B K1 kernel micro+fidelity, gate B2) argv={:?}",
        std::env::args().collect::<Vec<_>>());
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 {
        eprintln!("usage: {} <codes_m4.u8> <sv_m4.f32> <norm.f32> <P_m4.f32> \
                   <queries.f32> [nq] [evals_per_q]", a[0]);
        std::process::exit(2);
    }
    let planes = std::fs::read(&a[1]).expect("codes");
    let sv = read_f32(&a[2]);
    let nr = read_f32(&a[3]);
    let p_mat = read_f32(&a[4]);
    let n = nr.len();
    assert!(planes.len() == M * n * PLANE, "codes must be [M,N,16] plane-major");
    assert!(sv.len() == n * M, "sv must be [N,M]");
    assert!(p_mat.len() == M * D * D, "P must be [M,D,D]");

    // ---- interleave to [n][64] rows (the design doc's ONE-LINE layout) +
    // a sampled T-load tripwire (256 rows, bit_agree == 1.0 vs the planes).
    let mut codes = vec![0u8; n * ROWB];
    for m in 0..M {
        for i in 0..n {
            codes[i * ROWB + m * PLANE..i * ROWB + (m + 1) * PLANE]
                .copy_from_slice(&planes[m * n * PLANE + i * PLANE..m * n * PLANE + (i + 1) * PLANE]);
        }
    }
    drop(planes);
    {
        // T-load tripwire (T3 class): 256 sampled (row, plane) slices
        // re-read FROM DISK and byte-compared against the interleaved rows.
        let disk = std::fs::read(&a[1]).expect("codes re-read");
        let mut lcg = Lcg(0x9e3779b97f4a7c15);
        let mut bad = 0usize;
        for _ in 0..256 {
            let m = lcg.next_n(M);
            let i = lcg.next_n(n);
            if codes[i * ROWB + m * PLANE..i * ROWB + (m + 1) * PLANE]
                != disk[m * n * PLANE + i * PLANE..m * n * PLANE + (i + 1) * PLANE] {
                bad += 1;
            }
        }
        assert_eq!(bad, 0, "T-load tripwire: interleave corrupted ({} bad)", bad);
        eprintln!("[gate] T-load: interleaved [n][64B] rows built, 256-slice disk re-read PASS");
    }

    let qbytes = std::fs::read(&a[5]).expect("queries.f32");
    assert!(qbytes.len() % (D * 4) == 0, "queries file not d-aligned");
    let nq_all = qbytes.len() / (D * 4);
    let nq: usize = a.get(6).and_then(|s| s.parse().ok()).unwrap_or(8).min(nq_all);
    let evals_per_q: usize = a.get(7).and_then(|s| s.parse().ok()).unwrap_or(2_600_000);
    eprintln!("[gate] n={n} nq={nq} evals_per_q={evals_per_q} -> {:.1}M pairs = {:.1}M rotation-dots",
        nq as f64 * evals_per_q as f64 / 1e6,
        nq as f64 * evals_per_q as f64 * M as f64 / 1e6);

    // ---- the B3 factors (the epilogue leg's K-recon substrate):
    // NR2 = round(nr^2 * 2^E_REF); C = max(1, round(2*nr * 2^10)) — the
    // design-doc slotting with the 2*nr coefficient folded OFFLINE (nr is
    // NOT resident hot; the doc's 92B row is 64B codes + 16B sv + 8B here).
    let scale = (1i64 << E_REF) as f64;
    let nr2_i: Vec<i32> = nr.iter().map(|&v| (v as f64 * v as f64 * scale).round() as i32).collect();
    let c_i: Vec<i32> = nr.iter()
        .map(|&v| ((2.0 * v as f64 * 1024.0).round() as i64).max(1) as i32).collect();
    let mut k_abs_max = 0i64;
    for i in 0..n { k_abs_max = k_abs_max.max(nr2_i[i] as i64); }
    eprintln!("[gate] factors: |NR2|max={} |C|max={} (i32 headroom OK)", k_abs_max,
        c_i.iter().map(|&v| v as i64).max().unwrap());

    #[cfg(target_arch = "x86_64")]
    eprintln!("[gate] arch=x86_64 (AVX2 arm when detected)");
    #[cfg(target_arch = "aarch64")]
    eprintln!("[gate] arch=aarch64 (NEON vqtbl1q arm)");

    let mut fid_max_delta = 0i64;
    let mut fid_dots = 0u64;
    let mut kernel_ns: Vec<f64> = Vec::new();
    let mut scalar_ns: Vec<f64> = Vec::new();
    let mut epi_ns: Vec<f64> = Vec::new();
    let mut p_min = i32::MAX; let mut p_max = i32::MIN;
    let mut warm = 0i64;

    for qi in 0..nq {
        let q: Vec<f32> = qbytes[qi * D * 4..(qi + 1) * D * 4]
            .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let (bp, nr_q) = gf_b_kernel::b_prep(&q, &p_mat);
        p_min = p_min.min(bp.p_sel); p_max = p_max.max(bp.p_sel);
        if qi == 0 { eprintln!("[gate] P in [{},{max}]", bp.p_sel, max = bp.p_sel); }
        let gamma = nr_q as f64 * 2f64.powi(E_REF - 10);
        let cm_pre = 1.0 / (M as f32 * (1i64 << bp.p_sel) as f32 * SQRT_D);

        // deterministic id blocks (identical for every leg/arch — paired)
        let nblocks = evals_per_q / 32;
        let mut ids: Vec<u32> = Vec::with_capacity(nblocks * 32);
        let mut x: u64 = 0x9E3779B97F4A7C15u64.wrapping_add(qi as u64);
        for _ in 0..nblocks * 32 {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            ids.push((x % n as u64) as u32);
        }

        let mut out_k = [0i32; 32 * 4];
        let mut out_s = [0i32; 32 * 4];
        let mut one = [0i32; 32];
        #[cfg(target_arch = "x86_64")]
        let mut t_all = [[0i16; 512]; M];
        #[cfg(target_arch = "x86_64")]
        for m in 0..M {
            t_all[m][..256].copy_from_slice(&bp.thi[m]);
            t_all[m][256..].copy_from_slice(&bp.tlo[m]);
        }

        macro_rules! run_kernel {
            ($blk:ident) => {
                unsafe {
                    #[cfg(target_arch = "aarch64")]
                    gf_b_kernel::dot_b_batch(&bp.preps, &codes, $blk, ROWB, PLANE, &mut out_k);
                    #[cfg(target_arch = "x86_64")]
                    gf_b_kernel::dot_b_batch_x86(&bp.preps, &t_all, &codes, $blk, ROWB, PLANE, &mut out_k);
                    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                    gf_b_kernel::dot_b_batch(&bp.preps, &t_all, &codes, $blk, ROWB, PLANE, &mut out_k);
                }
            };
        }

        // ---- fidelity: kernel == scalar EXACTLY, per rotation ----
        let t0 = Instant::now();
        for blk in ids.chunks_exact(32) {
            run_kernel!(blk);
            for m in 0..M {
                gf_b_kernel::dot_b_rows_scalar(&codes, blk, ROWB, m * PLANE, PLANE,
                                               &bp.thi[m], &bp.tlo[m], &mut one);
                for j in 0..32 { out_s[j * 4 + m] = one[j]; }
            }
            for j in 0..32 * 4 {
                let dl = (out_k[j] as i64 - out_s[j] as i64).abs();
                if dl > fid_max_delta { fid_max_delta = dl; }
            }
            fid_dots += 32 * M as u64;
            warm = warm.wrapping_add(out_k[0] as i64);
        }
        let t_fid = t0.elapsed();

        // ---- timing: scalar reference (4 rotations) ----
        let t0 = Instant::now();
        let mut chk = 0i64;
        for blk in ids.chunks_exact(32) {
            for m in 0..M {
                gf_b_kernel::dot_b_rows_scalar(&codes, blk, ROWB, m * PLANE, PLANE,
                                               &bp.thi[m], &bp.tlo[m], &mut one);
                for j in 0..32 { out_s[j * 4 + m] = one[j]; }
            }
            chk = chk.wrapping_add(out_s[0] as i64);
        }
        scalar_ns.push(t0.elapsed().as_secs_f64() * 1e9 / evals_per_q as f64);

        // ---- timing: batch kernel (all 4 rotations) ----
        let t0 = Instant::now();
        for blk in ids.chunks_exact(32) {
            run_kernel!(blk);
            chk = chk.wrapping_add(out_k[0] as i64);
        }
        kernel_ns.push(t0.elapsed().as_secs_f64() * 1e9 / evals_per_q as f64);

        // ---- timing: kernel + the M f32 FMA epilogue + K recon (B3 lane cost) ----
        let t0 = Instant::now();
        let mut kchk = 0i64;
        for blk in ids.chunks_exact(32) {
            run_kernel!(blk);
            for j in 0..32 {
                let t = blk[j] as usize;
                let svrow = &sv[t * M..t * M + M];
                let mut fused = 0f32;
                for m in 0..M {
                    let dot_int = out_k[j * 4 + m] - bp.sq[m];
                    fused += dot_int as f32 * (cm_pre / svrow[m]);
                }
                let k = nr2_i[t] as i64
                    - (gamma * c_i[t] as f64 * fused as f64).round() as i64;
                kchk = kchk.wrapping_add(k);
            }
        }
        epi_ns.push(t0.elapsed().as_secs_f64() * 1e9 / evals_per_q as f64);
        warm = warm.wrapping_add(chk.wrapping_add(kchk));
        if qi == 0 {
            eprintln!("[gate] fidelity leg t={:.0}us ({} dots)", t_fid.as_secs_f64() * 1e6, fid_dots);
        }
    }

    kernel_ns.sort_by(|x, y| x.partial_cmp(y).unwrap());
    scalar_ns.sort_by(|x, y| x.partial_cmp(y).unwrap());
    epi_ns.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let med = |v: &[f64]| v[v.len() / 2];
    eprintln!("[gate] P in [{p_min},{p_max}]");
    eprintln!("[gate] FIDELITY: rotation-dots={} max|kernel-scalar|={} (0 required)",
        fid_dots, fid_max_delta);
    eprintln!("[gate] TIMING (M3 SCOUT*, Xeon=M3/2.4): scalar={:.1} ns/eval (median, min {:.1})",
        med(&scalar_ns), scalar_ns[0]);
    eprintln!("[gate] TIMING: batch-kernel={:.1} ns/eval (median, min {:.1}) speedup={:.2}x",
        med(&kernel_ns), kernel_ns[0], med(&scalar_ns) / med(&kernel_ns));
    eprintln!("[gate] TIMING: kernel+epilogue+Krecon={:.1} ns/eval (median, min {:.1})",
        med(&epi_ns), epi_ns[0]);
    let bar = 25.5;
    let micro_pass = med(&kernel_ns) <= bar;
    let fid_pass = fid_max_delta == 0 && fid_dots >= 20_000_000;
    eprintln!("[gate] VERDICT B2: kernel {:.1}ns <= {}ns bar: {} | fidelity EXACT on {}M dots: {} | checksum={}",
        med(&kernel_ns), bar,
        if micro_pass { "PASS" } else { "FAIL" },
        fid_dots as f64 / 1e6,
        if fid_pass { "PASS" } else { "FAIL" }, warm);
    if !(micro_pass && fid_pass) { std::process::exit(1); }
}
