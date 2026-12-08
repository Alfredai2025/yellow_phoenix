// P39 gate condition 2: PQ4 fastscan ns/candidate at d=384 and d=768,
// DRAM-resident corpus (N=1M, codes arena N*d bytes >> L2).
//
// Measures the BANKED kernel path: CrownPack::guard_flat -> full-corpus
// per-query scan `s = 2*adc(lut,id) - rx[id] - qx` (src/crown.rs), where
// adc() is the per-dim b=2 (PQ4, 4-level) Lloyd-Max dot kernel:
//   acc += lut[dim*4 + codes[id*d+dim]]   (d gather-sums per candidate).
// Synthetic random pack written under /tmp; timings only, no recall meaning.
// Single core: run with YP_CROWN_THREADS=1.

use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f32(&mut self) -> f32 {
        // uniform in [0, 4)
        ((self.next() >> 40) as f32) / (1u64 << 24) as f32 * 4.0
    }
}

fn write_f32(dir: &str, name: &str, v: &[f32]) {
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    std::fs::write(format!("{dir}/{name}"), b).unwrap();
}

fn write_pack(dir: &str, n: usize, d: usize, nq: usize) {
    std::fs::create_dir_all(dir).unwrap();
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    // centroids: SPEC_C=256 cells x d
    write_f32(dir, "centroids.f32", &(0..256 * d).map(|_| r.f32()).collect::<Vec<_>>());
    // cells
    std::fs::write(format!("{dir}/cells.u8"), (0..n).map(|_| r.next() as u8).collect::<Vec<_>>()).unwrap();
    // dcen
    write_f32(dir, "dcen.f32", &(0..n).map(|_| r.f32()).collect::<Vec<_>>());
    // books2b: d x 4 sorted per-dim levels (values irrelevant for timing)
    let mut books = Vec::with_capacity(d * 4);
    for _dim in 0..d {
        books.extend_from_slice(&[0.0f32, 1.0, 2.0, 3.0]);
    }
    write_f32(dir, "books2b.f32", &books);
    // mu
    write_f32(dir, "mu.f32", &(0..d).map(|_| r.f32() * 0.01).collect::<Vec<_>>());
    // codes2b.u8: 2-bit packed, LSB-first (dim d in byte d/4, bits (d%4)*2)
    // -> row = d/4 bytes; random bytes are valid (each 2-bit field in 0..3).
    assert!(d % 4 == 0);
    std::fs::write(
        format!("{dir}/codes2b.u8"),
        (0..n * (d / 4)).map(|_| r.next() as u8).collect::<Vec<_>>(),
    )
    .unwrap();
    // queries + gt (guard_flat doesn't rank against gt; placeholders)
    write_f32(dir, "queries.f32", &(0..nq * d).map(|_| r.f32()).collect::<Vec<_>>());
    let mut gt = Vec::with_capacity(nq * 10 * 4);
    for i in 0..nq * 10 {
        gt.extend_from_slice(&(i as i32).to_le_bytes());
    }
    std::fs::write(format!("{dir}/gt.i32"), gt).unwrap();
}

fn run(d: usize, n: usize, nq: usize) {
    let dir = format!("/tmp/pq4_pack_d{d}");
    println!("[PQ4] building synthetic pack d={d} N={n} nq={nq} -> {dir}");
    let t0 = Instant::now();
    write_pack(&dir, n, d, nq);
    let pack = pams::crown::CrownPack::load(&dir).expect("pack load");
    println!(
        "[PQ4] d={d}: loaded n={} d={} k_levels(packed on disk: d/4 B/vec), load+gen [{:.1}s]",
        pack.n, pack.d, t0.elapsed().as_secs_f64()
    );
    // warmup (also touches the whole codes arena once)
    let _ = pack.guard_flat(10.min(nq));
    // timed: full-corpus ADC scan per query
    let t1 = Instant::now();
    let _rec = pack.guard_flat(nq);
    let wall = t1.elapsed().as_secs_f64();
    let cands = nq as f64 * n as f64;
    println!(
        "[PQ4] d={d} N={n} nq={nq}: wall={wall:.3}s candidates={cands:.0}  ->  {:.2} ns/candidate  ({:.0} M dist/s)",
        wall / cands * 1e9,
        cands / wall / 1e6
    );
}

fn main() {
    println!("[PQ4] kernel path: CrownPack::guard_flat -> 2*adc(lut,id)-rx[id]-qx over full corpus (b=2 PQ4 per-dim dot, NEON aarch64)");
    run(384, 1_000_000, 200);
    run(768, 1_000_000, 200);
    println!("[PQ4] DONE");
}
