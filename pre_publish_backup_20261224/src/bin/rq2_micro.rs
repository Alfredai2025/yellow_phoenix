// SPDX-License-Identifier: AGPL-3.0-or-later
// rq2_micro.rs — NEON batch-32 scoring kernel for 2-bit RaBitQ codes (YPT2),
// layer-1 microbench (2026-10-15). Mirrors pq_micro.rs. Uses the ENGINE's
// kernel + prep (pams::rabitq) — single source of truth.
//
// Kernel (layer-1 spec §1.2-1.4 evolved 2026-10-16): per group, TWO pair
// tables (dims01 high-nibble index, dims23 low-nibble index — TBL1Q does NOT
// mask indices, so the low nibble needs an explicit vand). Pair sums are
// quantized to 12 bits (hi=PS>>4, lo=PS&15, recombined in u16) — u8 pair
// tables alone cost recall 0.935->0.82 in the walk (the ~7k-eval walk
// amplifies estimator noise); 12-bit restores fidelity to r=0.99998 on real
// data at max_abs_err/dot_std ~ 0.02% (was 2%).
// dot_est = sum_g s_g * (u01 + u23) + sum_mn, s_g = range/4095.
//
// Usage: rq2_micro
// Kill criterion (spec §7.1): NEON kernel > 20 ns/row synthetic -> STOP.

use std::hint::black_box;
use std::time::Instant;

use pams::rabitq::{build_rq_prep, rq2_batch32, rq2_batch32_supported};

const GROUPS: usize = 96;
const DIMS: usize = 384;
const ROWS: usize = 32;
const ROUNDS: u64 = 200_000;
// GLM4 * sigma_rot, sigma estimated per pack (~0.051 typical) — spec §0.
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

/// Scalar 2-bit decode baseline (copy of the engine's levels-4 inner loop).
#[inline(always)]
fn score_scalar(qp: &[f32; DIMS], row: &[u8; GROUPS], levels: &[f32; 4]) -> f32 {
    let mut dot = 0f32;
    for bi in 0..GROUPS {
        let b = row[bi];
        dot += levels[((b >> 6) & 3) as usize] * qp[bi * 4];
        dot += levels[((b >> 4) & 3) as usize] * qp[bi * 4 + 1];
        dot += levels[((b >> 2) & 3) as usize] * qp[bi * 4 + 2];
        dot += levels[(b & 3) as usize] * qp[bi * 4 + 3];
    }
    dot
}

fn main() {
    let arch = if cfg!(target_arch = "aarch64") { "aarch64+neon" } else { "x86_64 (avx2 when detected)" };
    println!("[RQ2MICRO] arch={arch} (runtime-dispatched batch kernel)");
    println!("[RQ2MICRO] M3 numbers; Xeon-equiv = M3/2.4 (silicon calibration rule)");

    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let n_rows = 4096usize;
    let corpus: Vec<[u8; GROUPS]> = (0..n_rows)
        .map(|_| { let mut r = [0u8; GROUPS]; for b in r.iter_mut() { *b = rng.below(256) as u8; } r })
        .collect();
    let mut qp = [0f32; DIMS];
    for v in qp.iter_mut() { *v = rng.f32(); }
    let prep = build_rq_prep(&qp, &LEVELS4, GROUPS);

    // transposed YPT2 blocks: 128 blocks of 32 rows
    let n_blocks = n_rows / ROWS;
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

    // (c) fidelity FIRST (spec §5.4 gate): scalar vs kernel over all 4096 rows
    {
        let kernel = rq2_batch32_supported();
        let mut out = [0f32; ROWS];
        let mut max_rel = 0f64;
        let (mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for blk in 0..n_blocks {
            unsafe { rq2_batch32(&prep.tables, &prep.scales, prep.sum_mn, &blocks[blk], &mut out) };
            for r in 0..ROWS {
                let s = score_scalar(&qp, &corpus[blk * ROWS + r], &LEVELS4) as f64;
                let k = out[r] as f64;
                let rel = (s - k).abs() / (s.abs() + 1e-6);
                if rel > max_rel { max_rel = rel; }
                sx += s; sy += k; sxx += s * s; syy += k * k; sxy += s * k;
            }
        }
        let n = n_rows as f64;
        let cov = sxy - sx * sy / n;
        let vx = sxx - sx * sx / n;
        let vy = syy - sy * sy / n;
        let r = cov / (vx * vy).sqrt();
        println!("[RQ2MICRO] (c) fidelity: kernel={kernel} pearson r = {r:.6}, max_rel_err = {max_rel:.6} (gate: r >= 0.999)");
        if r < 0.999 {
            println!("=== STAGE 1 FAIL: fidelity r={r} < 0.999 — investigate before timing ===");
            std::process::exit(1);
        }
    }

    // (a) scalar baseline
    let t = Instant::now();
    let mut sink = 0f64;
    for _ in 0..ROUNDS {
        let base = rng.below(n_blocks as u64 - 1) as usize;
        for r in 0..ROWS {
            sink += score_scalar(black_box(&qp), black_box(&corpus[base * ROWS + r]), black_box(&LEVELS4)) as f64;
        }
    }
    let scalar_ns = t.elapsed().as_nanos() as f64 / (ROUNDS * ROWS as u64) as f64;
    println!("[RQ2MICRO] (a) scalar 2-bit decode  : {scalar_ns:6.2} ns/row");

    // (b) vector batch-32 (NEON aarch64 / AVX2 x86_64, dispatched). The 20
    // ns/row kill criterion is M3-aarch64-only (silicon rule); x86 runs print
    // the number without the kill gate (droplet timings non-bankable anyway).
    #[cfg(target_arch = "aarch64")]
    {
        let mut out = [0f32; ROWS];
        let t = Instant::now();
        let mut sink2 = 0f64;
        for _ in 0..ROUNDS {
            let base = rng.below(n_blocks as u64 - 1) as usize;
            unsafe { rq2_batch32(black_box(&prep.tables), black_box(&prep.scales), black_box(prep.sum_mn), black_box(&blocks[base]), &mut out) };
            sink2 += out.iter().map(|&v| v as f64).sum::<f64>();
        }
        let vec_ns = t.elapsed().as_nanos() as f64 / (ROUNDS * ROWS as u64) as f64;
        println!("[RQ2MICRO] (b) {} batch-32         : {vec_ns:6.2} ns/row  ({:.2}x vs scalar)", rq2_batch32_supported(), scalar_ns / vec_ns);
        println!("[RQ2MICRO] (b) BOLD SCOUT (single run, machine noise +/-30%): {vec_ns:.2} ns/row");
        if vec_ns > 20.0 {
            println!("=== STAGE 1 FAIL: kernel {vec_ns:.2} ns/row > 20 kill criterion ===");
            std::process::exit(1);
        }
        black_box(sink2);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut out = [0f32; ROWS];
        let t = Instant::now();
        let mut sink2 = 0f64;
        for _ in 0..ROUNDS {
            let base = rng.below(n_blocks as u64 - 1) as usize;
            unsafe { rq2_batch32(black_box(&prep.tables), black_box(&prep.scales), black_box(prep.sum_mn), black_box(&blocks[base]), &mut out) };
            sink2 += out.iter().map(|&v| v as f64).sum::<f64>();
        }
        let vec_ns = t.elapsed().as_nanos() as f64 / (ROUNDS * ROWS as u64) as f64;
        println!("[RQ2MICRO] (b) {} batch-32         : {vec_ns:6.2} ns/row  ({:.2}x vs scalar) [no kill gate off-M3]", rq2_batch32_supported(), scalar_ns / vec_ns);
        black_box(sink2);
    }

    black_box(sink);
    println!("=== STAGE 1 DONE: rq2_micro fidelity + ns/row ===");
    println!("[RQ2MICRO] DONE");
}
