// SPDX-License-Identifier: AGPL-3.0-or-later
// adc_micro.rs — ADC kernel microbench (2026-10-15): sizes the SIMD/ILP
// kernel work for the 2-bit SQ walk. Mirrors bit1_micro.rs patterns:
//   (a) single random candidate   (b) batch-8 random   (c) batch-32 sequential
// Codes: yahoo-minilm_sq2_96.u8 (96B rows). Distance: exact asymmetric LUT-ADC
// (same math as adc_hnsw::AdcLut — the numbers the walk actually pays).
// Usage: adc_micro <codes.u8> <meta.json>

use std::hint::black_box;
use std::time::Instant;

const ROW: usize = 96; // bytes
const WORDS: usize = 12;
const DIMS: usize = 384;
const LEVELS: usize = 4;
const EVALS: u64 = 50_000_000;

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

#[inline(always)]
fn score(lut: &[f32; DIMS * LEVELS], row: &[u64; WORDS]) -> f32 {
    let mut s = 0f32;
    for w in 0..WORDS {
        let x = row[w];
        let dbase = w * 32;
        for b in 0..8usize {
            let byte = (x >> (8 * b)) as usize & 0xFF;
            unsafe {
                s += *lut.get_unchecked((dbase + 4 * b) * LEVELS + (byte & 3));
                s += *lut.get_unchecked((dbase + 4 * b + 1) * LEVELS + ((byte >> 2) & 3));
                s += *lut.get_unchecked((dbase + 4 * b + 2) * LEVELS + ((byte >> 4) & 3));
                s += *lut.get_unchecked((dbase + 4 * b + 3) * LEVELS + (byte >> 6));
            }
        }
    }
    s
}

#[inline(always)]
fn row_of(arena: &[u64], id: u64) -> &[u64; WORDS] {
    unsafe { &*(arena.as_ptr().add(id as usize * WORDS) as *const [u64; WORDS]) }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = a.get(1).cloned().unwrap_or_else(|| "/Users/mac/yp_ann/data/vibe/yahoo-minilm_sq2_96.u8".into());
    let bytes = std::fs::read(&path).expect("codes");
    assert!(bytes.len() % ROW == 0);
    let n = (bytes.len() / ROW) as u64;
    let mut arena = vec![0u64; bytes.len() / 8];
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), arena.as_mut_ptr() as *mut u8, bytes.len()) };
    println!("[ADCMICRO] n={n} rows [{ROW}B] single-thread");

    // query LUT (arbitrary but fixed query)
    let mut lut = [0f32; DIMS * LEVELS];
    for d in 0..DIMS {
        for l in 0..LEVELS {
            let v = (d as f32) * 0.01 + l as f32 - 1.5;
            lut[d * LEVELS + l] = v * v;
        }
    }
    let lut = black_box(lut);
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut sink = 0f64;

    // (a) single random
    let t = Instant::now();
    for _ in 0..EVALS {
        let id = rng.below(n - 1);
        sink += score(&lut, black_box(row_of(&arena, id))) as f64;
    }
    println!("[ADCMICRO] (a) single random : {:6.2} ns/eval", t.elapsed().as_nanos() as f64 / EVALS as f64);

    // (b) batch-8 random
    let batches = EVALS / 8;
    let t = Instant::now();
    for _ in 0..batches {
        let mut acc = [0f32; 8];
        for acc_i in acc.iter_mut() {
            let id = rng.below(n - 1);
            *acc_i = score(&lut, black_box(row_of(&arena, id)));
        }
        sink += acc.iter().map(|&v| v as f64).sum::<f64>();
    }
    println!("[ADCMICRO] (b) batch-8 random: {:6.2} ns/eval", t.elapsed().as_nanos() as f64 / (batches * 8) as f64);

    // (c) batch-32 sequential (colocation pattern)
    let rounds = EVALS / 32;
    let t = Instant::now();
    for _ in 0..rounds {
        let base = rng.below(n - 33);
        let mut acc = [0f32; 32];
        for (j, acc_i) in acc.iter_mut().enumerate() {
            *acc_i = score(&lut, black_box(row_of(&arena, base + j as u64)));
        }
        sink += acc.iter().map(|&v| v as f64).sum::<f64>();
    }
    println!("[ADCMICRO] (c) batch-32 seq   : {:6.2} ns/eval", t.elapsed().as_nanos() as f64 / (rounds * 32) as f64);

    // (c2) batch-32 sequential, ILP-unrolled: 4 independent accumulators,
    // interleaved row streams (hides the gather latency chain)
    let t = Instant::now();
    for _ in 0..rounds {
        let base = rng.below(n - 33);
        let mut acc = [0f32; 4];
        for g in 0..8usize {
            for (s, a_i) in acc.iter_mut().enumerate() {
                let id = base + (g * 4 + s) as u64;
                *a_i += score(&lut, black_box(row_of(&arena, id)));
            }
        }
        sink += acc.iter().map(|&v| v as f64).sum::<f64>();
    }
    println!("[ADCMICRO] (c2) batch-32 ILP4 : {:6.2} ns/eval", t.elapsed().as_nanos() as f64 / (rounds * 32) as f64);

    // (d) single random, 4 INTERNAL accumulators (breaks the 96-add chain)
    let t = Instant::now();
    for _ in 0..EVALS {
        let id = rng.below(n - 1);
        let row = black_box(row_of(&arena, id));
        let mut s0 = 0f32;
        let mut s1 = 0f32;
        let mut s2 = 0f32;
        let mut s3 = 0f32;
        for w in 0..WORDS {
            let x = row[w];
            let dbase = w * 32;
            for b in 0..8usize {
                let byte = (x >> (8 * b)) as usize & 0xFF;
                unsafe {
                    s0 += *lut.get_unchecked((dbase + 4 * b) * LEVELS + (byte & 3));
                    s1 += *lut.get_unchecked((dbase + 4 * b + 1) * LEVELS + ((byte >> 2) & 3));
                    s2 += *lut.get_unchecked((dbase + 4 * b + 2) * LEVELS + ((byte >> 4) & 3));
                    s3 += *lut.get_unchecked((dbase + 4 * b + 3) * LEVELS + (byte >> 6));
                }
            }
        }
        sink += (s0 + s1 + s2 + s3) as f64;
    }
    println!("[ADCMICRO] (d) single rand 4acc: {:6.2} ns/eval", t.elapsed().as_nanos() as f64 / EVALS as f64);

    black_box(sink);
    println!("[ADCMICRO] DONE");
}
