// SPDX-License-Identifier: AGPL-3.0-or-later
// pq_micro.rs — NEON batch-32 kernel prototype for PQ96 (2026-10-15).
// Validates the transposed-layout + vqtbl select kernel BEFORE engine
// wiring. Patterns: (a) scalar row-major baseline (current engine), (b)
// NEON vqtbl batch-32 on transposed blocks (group-major, 32B per group).
// Usage: pq_micro

use std::hint::black_box;
use std::time::Instant;

const GROUPS: usize = 96;
const LEVELS: usize = 16;
const DIMS: usize = 384;
const ROWS: usize = 32;
const ROUNDS: u64 = 200_000;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 { self.next() % n }
}

/// Scalar score of one row-major 96B code row (current engine path).
#[inline(always)]
fn score_scalar(lut: &[f32; GROUPS * LEVELS], row: &[u8; GROUPS]) -> f32 {
    let mut s0 = 0f32;
    let mut s1 = 0f32;
    let mut s2 = 0f32;
    let mut s3 = 0f32;
    for g in 0..GROUPS {
        unsafe {
            s0 += *lut.get_unchecked(g * 16 + row[g] as usize);
            let _ = (&mut s1, &mut s2, &mut s3);
        }
    }
    s0
}

/// NEON batch-32: for each group, 16B u8 LUT (quantized) + vqtbl select,
/// f32 FMA with per-group scale into 32 lane accumulators.
/// Transposed block: group-major, GROUPS x ROWS bytes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn batch32_neon(
    u8luts: &[u8; GROUPS * LEVELS],   // 96 x 16B quantized LUTs
    scales: &[f32; GROUPS],           // per-group dequant scales
    block: &[u8; GROUPS * ROWS],      // transposed: group g at g*32
    out: &mut [f32; ROWS],
) {
    use std::arch::aarch64::*;
    // 8 x f32x4 accumulators = 32 lanes
    let mut acc = [vdupq_n_f32(0.0); 8];
    for g in 0..GROUPS {
        let lut = vld1q_u8(u8luts.as_ptr().add(g * 16));
        let codes0 = vld1q_u8(block.as_ptr().add(g * ROWS));
        let codes1 = vld1q_u8(block.as_ptr().add(g * ROWS + 16));
        let v0 = vqtbl1q_u8(lut, codes0); // 16 selected u8
        let v1 = vqtbl1q_u8(lut, codes1);
        let scale = vdupq_n_f32(*scales.get_unchecked(g));
        // widen u8 -> u32 -> f32, 8 lanes per f32x4
        let w0 = vmovl_u8(vget_low_u8(v0));   // u16x8
        let w1 = vmovl_u8(vget_high_u8(v0));
        let w2 = vmovl_u8(vget_low_u8(v1));
        let w3 = vmovl_u8(vget_high_u8(v1));
        acc[0] = vfmaq_f32(acc[0], vcvtq_f32_u32(vmovl_u16(vget_low_u16(w0))), scale);
        acc[1] = vfmaq_f32(acc[1], vcvtq_f32_u32(vmovl_u16(vget_high_u16(w0))), scale);
        acc[2] = vfmaq_f32(acc[2], vcvtq_f32_u32(vmovl_u16(vget_low_u16(w1))), scale);
        acc[3] = vfmaq_f32(acc[3], vcvtq_f32_u32(vmovl_u16(vget_high_u16(w1))), scale);
        acc[4] = vfmaq_f32(acc[4], vcvtq_f32_u32(vmovl_u16(vget_low_u16(w2))), scale);
        acc[5] = vfmaq_f32(acc[5], vcvtq_f32_u32(vmovl_u16(vget_high_u16(w2))), scale);
        acc[6] = vfmaq_f32(acc[6], vcvtq_f32_u32(vmovl_u16(vget_low_u16(w3))), scale);
        acc[7] = vfmaq_f32(acc[7], vcvtq_f32_u32(vmovl_u16(vget_high_u16(w3))), scale);
    }
    for i in 0..8 {
        vst1q_f32(out.as_mut_ptr().add(i * 4), acc[i]);
    }
}

fn main() {
    let arch = if cfg!(target_arch = "aarch64") { "aarch64+neon" } else { "other" };
    println!("[PQMICRO] arch={arch} (kernel is aarch64-only; x86 port per cross-arch law)");

    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    // corpus: 4096 row-major rows + matching transposed blocks of 32
    let n_rows = 4096usize;
    let corpus: Vec<[u8; GROUPS]> = (0..n_rows)
        .map(|_| { let mut r = [0u8; GROUPS]; for b in r.iter_mut() { *b = rng.below(16) as u8; } r })
        .collect();
    // f32 LUTs and their u8 quantization
    let mut lut = [0f32; GROUPS * LEVELS];
    for v in lut.iter_mut() { *v = (rng.next() % 1000) as f32 / 1000.0; }
    let mut u8luts = [0u8; GROUPS * LEVELS];
    let mut scales = [0f32; GROUPS];
    for g in 0..GROUPS {
        let mut mx = 0f32;
        for l in 0..LEVELS { mx = mx.max(lut[g * 16 + l]); }
        let s = if mx > 0.0 { mx / 255.0 } else { 1.0 };
        scales[g] = s;
        for l in 0..LEVELS {
            u8luts[g * 16 + l] = (lut[g * 16 + l] / s).round().min(255.0) as u8;
        }
    }
    // transposed blocks: 128 blocks of 32 rows each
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

    // (a) scalar row-major: 32 sequential rows
    let t = Instant::now();
    let mut sink = 0f64;
    for _ in 0..ROUNDS {
        let base = rng.below(n_blocks as u64 - 1) as usize;
        for r in 0..ROWS {
            sink += score_scalar(black_box(&lut), black_box(&corpus[base * ROWS + r])) as f64;
        }
    }
    let scalar_ns = t.elapsed().as_nanos() as f64 / (ROUNDS * ROWS as u64) as f64;
    println!("[PQMICRO] (a) scalar 32-seq rows: {scalar_ns:6.2} ns/row");

    // (b) NEON batch-32 transposed
    #[cfg(target_arch = "aarch64")]
    {
        let mut out = [0f32; ROWS];
        let t = Instant::now();
        let mut sink2 = 0f64;
        for _ in 0..ROUNDS {
            let base = rng.below(n_blocks as u64 - 1) as usize;
            unsafe { batch32_neon(black_box(&u8luts), black_box(&scales), black_box(&blocks[base]), &mut out) };
            sink2 += out.iter().map(|&v| v as f64).sum::<f64>();
        }
        let neon_ns = t.elapsed().as_nanos() as f64 / (ROUNDS * ROWS as u64) as f64;
        println!("[PQMICRO] (b) NEON batch-32       : {neon_ns:6.2} ns/row  ({:.2}x vs scalar)", scalar_ns / neon_ns);
        black_box(sink2);
    }
    #[cfg(not(target_arch = "aarch64"))]
    println!("[PQMICRO] (b) NEON batch-32       : SKIPPED (non-aarch64)");

    black_box(sink);
    println!("[PQMICRO] DONE");
}
