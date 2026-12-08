// BUILD STEP 1 microbench: batch ADC over PACKED b=4 Lloyd-Max codes
// (2026-10-09). Synthetic N=1M corpus, d=384 (192B/vec packed nibbles),
// LUT built like the real pipeline: lut[dim*16 + k] = q_d * (book_k + mu_d).
//
// Three access patterns, YP_CROWN_THREADS=1, >=200M candidate evals per tier:
//   (a) single random candidate                (adc_packed4 — the old way)
//   (b) batch-8 random candidates              (adc8 path: NEON here,
//                                               adc8_avx2_packed4 on x86_64)
//   (c) batch-32 SEQUENTIAL candidates         (4x adc8 over contiguous docs,
//                                               per-vertex colocation sim)
// Reports ns/candidate per tier; self-checks bit-exactness of the batch
// kernel vs the scalar path (must be 0 mismatches). Timings only.

use std::hint::black_box;
use std::time::Instant;

const D: usize = 384;
const KL: usize = 16;
const ROW: usize = D / 2; // 192 B per packed vector
const N: usize = 1_000_000;
const EVALS: u64 = 200_000_000;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn f32(&mut self) -> f32 {
        // uniform in [0, 4)
        ((self.next() >> 40) as f32) / (1u64 << 24) as f32 * 4.0
    }
}

fn main() {
    let threads = std::env::var("YP_CROWN_THREADS").unwrap_or_else(|_| "<unset>".into());
    let arch = if cfg!(target_arch = "aarch64") {
        "aarch64/NEON"
    } else if cfg!(target_arch = "x86_64") {
        "x86_64/AVX2-gather"
    } else {
        "other/scalar-only"
    };
    println!("[PQ4BATCH] BUILD STEP 1 microbench: packed b=4 ADC, D={D} ROW={ROW}B N={N} evals/tier>={EVALS}");
    println!("[PQ4BATCH] arch={arch}  YP_CROWN_THREADS={threads} (bench is single-threaded)");

    // corpus: random bytes are valid packed b=4 codes (every nibble in 0..16)
    println!("[PQ4BATCH] generating {N}x{ROW}B packed arena ({:.0} MB)...", N as f64 * ROW as f64 / 1e6);
    let t0 = Instant::now();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let codes: Vec<u8> = (0..N * ROW).map(|_| rng.next() as u8).collect();

    // books + mu like the pipeline (16 sorted levels per dim), one query LUT
    let mut books = vec![0f32; D * KL];
    for dim in 0..D {
        let scale = 0.05 + 0.001 * (dim as f32);
        let base = rng.f32() * 0.5;
        for k in 0..KL {
            books[dim * KL + k] = base + scale * (k as f32 - 7.5);
        }
    }
    let mu: Vec<f32> = (0..D).map(|_| rng.f32() * 0.01).collect();
    let q: Vec<f32> = (0..D).map(|_| rng.f32()).collect();
    let mut lut = vec![0f32; D * KL];
    for dim in 0..D {
        for k in 0..KL {
            lut[dim * KL + k] = q[dim] * (books[dim * KL + k] + mu[dim]);
        }
    }
    println!("[PQ4BATCH] arena+lut ready [{:.1}s]", t0.elapsed().as_secs_f64());

    // ---- correctness: batch kernel must be bit-identical to scalar --------
    let mut mism = 0u32;
    for _ in 0..1000 {
        let docs: [u32; 8] = core::array::from_fn(|_| rng.below(N as u64) as u32);
        let got = unsafe { batch8(&codes, &lut, &docs) };
        for j in 0..8 {
            let want = unsafe { pams::crown::CrownPack::adc_packed4(&codes, D, &lut, docs[j]) };
            if got[j].to_bits() != want.to_bits() {
                mism += 1;
            }
        }
    }
    println!("[PQ4BATCH] bit-exactness batch8 vs scalar: {mism} mismatches / 8000 (must be 0)");
    assert_eq!(mism, 0, "batch kernel diverged from scalar adc_packed4");

    let mut sink = 0f32;

    // ---- (a) single random candidate --------------------------------------
    let iters = EVALS;
    let t = Instant::now();
    for _ in 0..iters {
        let id = rng.below(N as u64) as u32;
        sink += unsafe { pams::crown::CrownPack::adc_packed4(black_box(&codes), D, &lut, id) };
    }
    let ns = t.elapsed().as_nanos() as f64 / iters as f64;
    println!("[PQ4BATCH] (a) single random candidate : {ns:7.2} ns/candidate");

    // ---- (b) batch-8 random candidates ------------------------------------
    let batches = EVALS / 8;
    let t = Instant::now();
    for _ in 0..batches {
        let docs: [u32; 8] = core::array::from_fn(|_| rng.below(N as u64) as u32);
        let got = unsafe { batch8(black_box(&codes), &lut, &docs) };
        sink += got.iter().sum::<f32>();
    }
    let ns = t.elapsed().as_nanos() as f64 / (batches * 8) as f64;
    println!("[PQ4BATCH] (b) batch-8 random candidates: {ns:7.2} ns/candidate");

    // ---- (c) batch-32 sequential candidates (per-vertex colocation) -------
    let rounds = EVALS / 32;
    let t = Instant::now();
    for _ in 0..rounds {
        let base = rng.below((N - 32) as u64) as u32;
        for g in 0..4 {
            let docs: [u32; 8] = core::array::from_fn(|j| base + 8 * g as u32 + j as u32);
            let got = unsafe { batch8(black_box(&codes), &lut, &docs) };
            sink += got.iter().sum::<f32>();
        }
    }
    let ns = t.elapsed().as_nanos() as f64 / (rounds * 32) as f64;
    println!("[PQ4BATCH] (c) batch-32 sequential cand : {ns:7.2} ns/candidate");

    black_box(sink);
    println!("[PQ4BATCH] DONE");
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn batch8(codes: &[u8], lut: &[f32], docs: &[u32; 8]) -> [f32; 8] {
    pams::crown::CrownPack::adc8_neon(codes, D, lut, docs)
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn batch8(codes: &[u8], lut: &[f32], docs: &[u32; 8]) -> [f32; 8] {
    assert!(std::arch::is_x86_feature_detected!("avx2"), "droplet needs AVX2");
    pams::crown::CrownPack::adc8_avx2_packed4(codes, D, lut, docs)
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline]
unsafe fn batch8(codes: &[u8], lut: &[f32], docs: &[u32; 8]) -> [f32; 8] {
    core::array::from_fn(|j| pams::crown::CrownPack::adc_packed4(codes, D, lut, docs[j]))
}
