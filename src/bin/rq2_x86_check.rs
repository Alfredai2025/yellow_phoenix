// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer

// rq2_x86_check.rs — cross-arch validation bin for the x86_64 kernel ports
// (2026-10-15, cross-arch law: a hardware path is DONE only when it has
// COMPILED on its target arch AND RUN there). FULLY SYNTHETIC — generates its
// own codes/query/tables from an xorshift RNG; transfers nothing private to
// the droplet (house rule) and reads no local data files.
//
// What it validates on the droplet (x86_64, AVX2, NO AVX-512):
//   (1) rq2_batch32 dispatcher picks AVX2 (is_x86_feature_detected) and the
//       AVX2 kernel matches the scalar reference at r >= 0.999;
//   (1c) the AVX-512BW kernel arm (block 8) — GATED: prints SKIP on the
//       droplet (no avx512bw); runs the full synthetic fidelity check vs the
//       scalar pair-table reference on real 6230 silicon (CI/VIBE). This
//       droplet run IS the proof that the dispatch ladder falls back cleanly;
//   (2) dot384_avx2 (the exact loop structure now in rabitq_gate.rs) matches
//       the scalar 384-dot at tight float tolerance, plus a permutation
//       canary against the aarch64 NEON order;
//   (2b) dot384_avx512 (gate's avx512 arm twin + prep matvec twin) — GATED
//       the same way as (1c);
//   (3) microbench ns/row for the batch kernel (droplet = throttled VM,
//       timings are NON-BANKABLE scouts).
//
// On aarch64 (dev machine) it exercises the NEON path of the same dispatcher
// — same fidelity gate, so the wiring is checked on both archs.

use std::hint::black_box;
use std::time::Instant;

use pams::rabitq::{build_rq_prep, rq2_batch32, rq2_batch32_scalar, rq2_batch32_supported};
#[cfg(target_arch = "x86_64")]
use pams::rabitq::rq2_batch32_avx512;

const GROUPS: usize = 96;
const DIMS: usize = 384;
const ROWS: usize = 32;
const N_ROWS: usize = 4096;
const LEVELS4: [f32; 4] = [
    -1.5104176 * 0.051,
    -0.4527802 * 0.051,
    0.4527802 * 0.051,
    1.5104176 * 0.051,
];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 { self.next() % n }
    fn f32(&mut self) -> f32 { (self.next() % 1_000_000) as f32 / 500_000.0 - 1.0 }
}

/// Scalar 2-bit decode from raw codes + levels (same expression as the
/// engine's levels-4 path and rq2_micro's baseline) — the fidelity ground
/// truth for what the quantized pair tables approximate.
fn scalar_dot(qp: &[f32], row: &[u8]) -> f32 {
    let mut dot = 0f32;
    for bi in 0..GROUPS {
        let b = row[bi];
        dot += LEVELS4[((b >> 6) & 3) as usize] * qp[bi * 4];
        dot += LEVELS4[((b >> 4) & 3) as usize] * qp[bi * 4 + 1];
        dot += LEVELS4[((b >> 2) & 3) as usize] * qp[bi * 4 + 2];
        dot += LEVELS4[(b & 3) as usize] * qp[bi * 4 + 3];
    }
    dot
}

/// Scalar 384-dot (rabitq_gate.rs dot384_scalar twin).
fn dot384_scalar(x: &[f32], q: &[f32]) -> f32 {
    let mut s = 0f32;
    for j in 0..384 { s += x[j] * q[j]; }
    s
}

/// AVX2 4-accumulator 384-dot — the exact loop structure of the fixed
/// rabitq_gate.rs x86 path (kept in sync by hand; validated here on the
/// droplet because gate itself needs the 2GB payload).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot384_avx2(x: &[f32], q: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 32 <= 384 {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x.as_ptr().add(j)), _mm256_loadu_ps(q.as_ptr().add(j)), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x.as_ptr().add(j + 8)), _mm256_loadu_ps(q.as_ptr().add(j + 8)), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x.as_ptr().add(j + 16)), _mm256_loadu_ps(q.as_ptr().add(j + 16)), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x.as_ptr().add(j + 24)), _mm256_loadu_ps(q.as_ptr().add(j + 24)), a3);
        j += 32;
    }
    let s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    let lo = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    let sh = _mm_movehl_ps(lo, lo);
    let s2 = _mm_add_ps(lo, sh);
    _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehdup_ps(s2)))
}

/// AVX-512BW batch-32 twin (block 8) — direct arm, bypasses the dispatcher,
/// gated in main() on is_x86_feature_detected!("avx512bw" && "avx512f").
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
unsafe fn batch32_avx512(tables: &[u8; 96 * 64], scales: &[f32; 96], sum_mn: f32,
                         block: &[u8; 96 * 32], out: &mut [f32; 32]) {
    rq2_batch32_avx512(tables, scales, sum_mn, block, out)
}

/// AVX-512F 384-dot twin of the gate's avx512 arm (4 acc x 16, stride 64,
/// 384 = 6x64) — also the exact loop structure of the block-8 prep-matvec
/// avx512 path in rabitq.rs (same reassociation class as the neon twin).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot384_avx512(x: &[f32], q: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut j = 0usize;
    while j + 64 <= 384 {
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(x.as_ptr().add(j)), _mm512_loadu_ps(q.as_ptr().add(j)), a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(x.as_ptr().add(j + 16)), _mm512_loadu_ps(q.as_ptr().add(j + 16)), a1);
        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(x.as_ptr().add(j + 32)), _mm512_loadu_ps(q.as_ptr().add(j + 32)), a2);
        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(x.as_ptr().add(j + 48)), _mm512_loadu_ps(q.as_ptr().add(j + 48)), a3);
        j += 64;
    }
    let s = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
    _mm512_reduce_add_ps(s)
}

/// aarch64 NEON twin of the corrected dot384 (4-wide loads at j, j+4, j+8,
/// j+12, stride 16) — the permutation canary reference on dev runs.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot384_neon(x: &[f32], q: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut j = 0usize;
    while j + 16 <= 384 {
        a0 = vfmaq_f32(a0, vld1q_f32(x.as_ptr().add(j)), vld1q_f32(q.as_ptr().add(j)));
        a1 = vfmaq_f32(a1, vld1q_f32(x.as_ptr().add(j + 4)), vld1q_f32(q.as_ptr().add(j + 4)));
        a2 = vfmaq_f32(a2, vld1q_f32(x.as_ptr().add(j + 8)), vld1q_f32(q.as_ptr().add(j + 8)));
        a3 = vfmaq_f32(a3, vld1q_f32(x.as_ptr().add(j + 12)), vld1q_f32(q.as_ptr().add(j + 12)));
        j += 16;
    }
    vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)))
}

fn pearson(pairs: &[(f64, f64)]) -> (f64, f64) {
    let n = pairs.len() as f64;
    let (mut sx, mut sy, mut sxx, mut syy, mut sxy, mut mx) =
        (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    for &(a, b) in pairs { mx = mx.max((a - b).abs()); }
    for &(a, b) in pairs { sx += a; sy += b; sxx += a * a; syy += b * b; sxy += a * b; }
    let cov = sxy - sx * sy / n;
    let r = cov / ((sxx - sx * sx / n) * (syy - sy * sy / n)).sqrt();
    (r, mx)
}

fn main() {
    println!("=== rq2_x86_check: cross-arch kernel validation (SYNTHETIC data only) ===");
    println!("[check] arch={} kernel={}", std::env::consts::ARCH, rq2_batch32_supported());

    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    // synthetic corpus: N_ROWS rows of 96 random code bytes
    let corpus: Vec<[u8; GROUPS]> = (0..N_ROWS)
        .map(|_| { let mut r = [0u8; GROUPS]; for b in r.iter_mut() { *b = rng.below(256) as u8; } r })
        .collect();
    // synthetic rotated query (real shape: unit-ish, mixed sign)
    let mut qp = [0f32; DIMS];
    for v in qp.iter_mut() { *v = rng.f32() * 0.05; }
    let prep = build_rq_prep(&qp, &LEVELS4, GROUPS);

    // transposed YPT2 blocks
    let n_blocks = N_ROWS / ROWS;
    let mut blocks: Vec<[u8; GROUPS * ROWS]> = Vec::with_capacity(n_blocks);
    for blk in 0..n_blocks {
        let mut t = [0u8; GROUPS * ROWS];
        for r in 0..ROWS {
            for g in 0..GROUPS {
                t[g * ROWS + r] = corpus[blk * ROWS + r][g];
            }
        }
        blocks.push(t);
    }

    // (1) batch-32 fidelity: dispatched kernel vs levels-scalar decode
    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(N_ROWS);
    let mut out = [0f32; ROWS];
    for blk in 0..n_blocks {
        unsafe { rq2_batch32(&prep.tables, &prep.scales, prep.sum_mn, &blocks[blk], &mut out) };
        for r in 0..ROWS {
            let s = scalar_dot(&qp, &corpus[blk * ROWS + r]) as f64;
            pairs.push((s, out[r] as f64));
        }
    }
    let (r, max_err) = pearson(&pairs);
    let std_dot = {
        let n = pairs.len() as f64;
        let m = pairs.iter().map(|p| p.0).sum::<f64>() / n;
        (pairs.iter().map(|p| (p.0 - m).powi(2)).sum::<f64>() / n).sqrt()
    };
    println!("[check] (1) batch32 kernel={} vs scalar levels-decode: pearson r = {r:.7}, max_abs_err = {max_err:.6}, dot_std = {std_dot:.6} (gate r >= 0.999)",
        rq2_batch32_supported());

    // (1b) dispatched-vs-reference agreement (avx2 vs scalar pair-table path):
    // catches lane-order/index bugs that scalar-dot fuzz might miss.
    let mut out_ref = [0f32; ROWS];
    let mut max_ref_diff = 0f64;
    for blk in 0..n_blocks {
        rq2_batch32_scalar(&prep.tables, &prep.scales, prep.sum_mn, &blocks[blk], &mut out_ref);
        unsafe { rq2_batch32(&prep.tables, &prep.scales, prep.sum_mn, &blocks[blk], &mut out) };
        for r_ in 0..ROWS {
            max_ref_diff = max_ref_diff.max((out_ref[r_] as f64 - out[r_] as f64).abs());
        }
    }
    println!("[check] (1b) dispatched vs scalar pair-table reference: max_abs_diff = {max_ref_diff:.8}");

    // (1c) AVX-512BW kernel arm (block 8): gated — SKIP on the droplet (this
    // run still validates the fallback dispatch ladder above). On 6230
    // silicon this is the fidelity proof for the avx512 kernel.
    #[allow(unused_mut, unused_variables)] // non-x86_64: arms are SKIP prints
    let mut avx512_max_diff = 0f64;
    #[allow(unused_mut, unused_assignments)] // non-x86_64: stays false
    let mut avx512_ran = false;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512f") {
        avx512_ran = true;
        let mut out512 = [0f32; ROWS];
        for blk in 0..n_blocks {
            rq2_batch32_scalar(&prep.tables, &prep.scales, prep.sum_mn, &blocks[blk], &mut out_ref);
            unsafe { batch32_avx512(&prep.tables, &prep.scales, prep.sum_mn, &blocks[blk], &mut out512) };
            for r_ in 0..ROWS {
                avx512_max_diff = avx512_max_diff.max((out_ref[r_] as f64 - out512[r_] as f64).abs());
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    if avx512_ran {
        println!("[check] (1c) avx512bw kernel vs scalar pair-table reference: max_abs_diff = {avx512_max_diff:.8} (gate < 1e-4)");
    } else {
        println!("[check] (1c) avx512bw kernel: SKIP (no avx512bw+avx512f on this host — fallback dispatch is what this run validates)");
    }
    #[cfg(not(target_arch = "x86_64"))]
    println!("[check] (1c) avx512bw kernel: SKIP (non-x86_64 host)");

    // (2) dot384 fidelity
    let n_checks = 2048usize;
    let mut max_rel = 0f64;
    let mut dot_pairs: Vec<(f64, f64)> = Vec::with_capacity(n_checks);
    for t in 0..n_checks {
        let mut x = [0f32; DIMS];
        let mut q = [0f32; DIMS];
        for j in 0..DIMS { x[j] = rng.f32(); q[j] = rng.f32(); }
        let s = dot384_scalar(&x, &q) as f64;
        #[cfg(target_arch = "x86_64")]
        let k = unsafe { dot384_avx2(&x, &q) } as f64;
        #[cfg(target_arch = "aarch64")]
        let k = unsafe { dot384_neon(&x, &q) } as f64;
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let k = s;
        max_rel = max_rel.max((s - k).abs() / (s.abs() + 1e-6));
        if t < 512 { dot_pairs.push((s, k)); }
    }
    let (rd, _) = pearson(&dot_pairs);
    println!("[check] (2) dot384 simd vs scalar: pearson r = {rd:.7}, max_rel_err = {max_rel:.3e} (float-reassociation tolerance)");

    // (2b) AVX-512F dot arm (block 8): gated like (1c).
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            let mut max_rel512 = 0f64;
            let mut dot_pairs512: Vec<(f64, f64)> = Vec::with_capacity(512);
            for t in 0..n_checks {
                let mut x = [0f32; DIMS];
                let mut q = [0f32; DIMS];
                for j in 0..DIMS { x[j] = rng.f32(); q[j] = rng.f32(); }
                let s = dot384_scalar(&x, &q) as f64;
                let k = unsafe { dot384_avx512(&x, &q) } as f64;
                max_rel512 = max_rel512.max((s - k).abs() / (s.abs() + 1e-6));
                if t < 512 { dot_pairs512.push((s, k)); }
            }
            let (rd512, _) = pearson(&dot_pairs512);
            println!("[check] (2b) dot384 avx512f vs scalar: pearson r = {rd512:.7}, max_rel_err = {max_rel512:.3e} (float-reassociation tolerance)");
        } else {
            println!("[check] (2b) dot384 avx512f: SKIP (no avx512f on this host)");
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    println!("[check] (2b) dot384 avx512f: SKIP (non-x86_64 host)");

    // (3) microbench: batch kernel ns/row (throttled-VM scout, NON-BANKABLE)
    let rounds: u64 = 30_000;
    let mut sink = 0f64;
    let t0 = Instant::now();
    for _ in 0..rounds {
        let base = rng.below(n_blocks as u64 - 1) as usize;
        unsafe { rq2_batch32(black_box(&prep.tables), black_box(&prep.scales), black_box(prep.sum_mn), black_box(&blocks[base]), &mut out) };
        sink += out.iter().map(|&v| v as f64).sum::<f64>();
    }
    let ns = t0.elapsed().as_nanos() as f64 / (rounds * ROWS as u64) as f64;
    black_box(sink);
    println!("[check] (3) batch32 kernel={} : {ns:.2} ns/row (single run; NON-BANKABLE if droplet)", rq2_batch32_supported());

    // loud verdict
    let pass = r >= 0.999 && max_ref_diff < 1e-4 && rd >= 0.999999
        && (!avx512_ran || avx512_max_diff < 1e-4);
    if pass {
        println!("=== STAGE 1 PASS: x86 kernel fidelity r={r:.6}, dot384 r={rd:.6} ===");
    } else {
        println!("=== STAGE 1 FAIL: fidelity gate missed (batch r={r}, ref_diff={max_ref_diff:e}, dot r={rd}) ===");
        std::process::exit(1);
    }
}
