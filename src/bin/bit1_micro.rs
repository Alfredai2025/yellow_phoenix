// BUILD PIVOT microbench: 1-bit popcount path (Step 4 brought forward,
// 2026-10-09). Loads packed 512-bit sign codes (64B/row) and times
// hamming_u64x8 — the hamming_u64x6 kernel class from binary_hnsw_384.rs
// (git 1ed4e030:44) widened to 8x u64 — in three access patterns:
//   (a) single random candidate
//   (b) batch-8 random candidates
//   (c) batch-32 sequential candidates (per-vertex colocation sim)
// YP_CROWN_THREADS=1, >=200M candidate evals per tier, ns/candidate.
// Measurement only; no engine/walk wiring. Timings only, no recall meaning.

use std::hint::black_box;
use std::time::Instant;

const ROW: usize = 64; // 512 bits = 8 x u64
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
}

/// 8x u64 Hamming — hamming_u64x6 (binary_hnsw_384.rs:44) widened to 512 bits.
#[inline(always)]
fn hamming_u64x8(a: &[u64; 8], b: &[u64; 8]) -> u32 {
    let mut d = 0u32;
    for i in 0..8 {
        d += (a[i] ^ b[i]).count_ones();
    }
    d
}

#[inline(always)]
fn row(arena: &[u64], id: u64) -> &[u64; 8] {
    // arena is n*8 u64s, 8 per row; caller keeps id < n
    unsafe { &*(arena.as_ptr().add(id as usize * 8) as *const [u64; 8]) }
}

fn main() {
    let threads = std::env::var("YP_CROWN_THREADS").unwrap_or_else(|_| "<unset>".into());
    let arch = if cfg!(target_arch = "aarch64") {
        "aarch64"
    } else if cfg!(target_arch = "x86_64") {
        "x86_64 (POPCNT; no VPOPCNTDQ on droplet)"
    } else {
        "other"
    };
    println!("[BIT1] pivot microbench: 512-bit popcount ADC, ROW={ROW}B evals/tier>={EVALS}");
    println!("[BIT1] arch={arch}  YP_CROWN_THREADS={threads} (bench is single-threaded)");

    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/Users/mac/yp_ann/data/vibe/yahoo-minilm_bits1_512.u8".into());
    let t0 = Instant::now();
    let bytes = std::fs::read(&path).expect("read codes file");
    assert!(bytes.len() % ROW == 0, "codes file not a multiple of {ROW}B");
    let n = (bytes.len() / ROW) as u64;
    let mut arena = vec![0u64; bytes.len() / 8];
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), arena.as_mut_ptr() as *mut u8, bytes.len());
    }
    drop(bytes);
    println!("[BIT1] loaded {path}: n={n} rows [{:.1}s]", t0.elapsed().as_secs_f64());

    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    // fixed query row, outside the candidate id range used below
    let qid = n - 1;
    let q = row(&arena, qid).clone();
    let q = black_box(q);

    let mut sink = 0u64;

    // (a) single random candidate
    let t = Instant::now();
    for _ in 0..EVALS {
        let id = rng.below(n - 1);
        sink += hamming_u64x8(&q, row(black_box(&arena), id)) as u64;
    }
    let ns = t.elapsed().as_nanos() as f64 / EVALS as f64;
    println!("[BIT1] (a) single random candidate : {ns:6.2} ns/candidate");

    // (b) batch-8 random candidates
    let batches = EVALS / 8;
    let t = Instant::now();
    for _ in 0..batches {
        for _ in 0..8 {
            let id = rng.below(n - 1);
            sink += hamming_u64x8(&q, row(black_box(&arena), id)) as u64;
        }
    }
    let ns = t.elapsed().as_nanos() as f64 / (batches * 8) as f64;
    println!("[BIT1] (b) batch-8 random candidates: {ns:6.2} ns/candidate");

    // (c) batch-32 sequential candidates
    let rounds = EVALS / 32;
    let t = Instant::now();
    for _ in 0..rounds {
        let base = rng.below(n - 33);
        for j in 0..32 {
            sink += hamming_u64x8(&q, row(black_box(&arena), base + j)) as u64;
        }
    }
    let ns = t.elapsed().as_nanos() as f64 / (rounds * 32) as f64;
    println!("[BIT1] (c) batch-32 sequential cand : {ns:6.2} ns/candidate");

    black_box(sink);
    println!("[BIT1] DONE");
}
