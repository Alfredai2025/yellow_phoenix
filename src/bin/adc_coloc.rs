// SPDX-License-Identifier: AGPL-3.0-or-later
// adc_coloc.rs — build layer-0 colocated code blocks (QG-style, 2026-10-15).
// For every graph node, concatenates its layer-0 neighbors' 96B code rows
// in edge order, so the walk reads one sequential block per expansion.
// Format: magic "YPC1" | u64 n | u64 block_words | off (n+1) u64 | blocks.
// Usage: adc_coloc <codes.u8> <meta.json> <graph.bin> <out.bin>

use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: adc_coloc <codes.u8> <meta.json> <graph.bin> <out.bin>");
        std::process::exit(2);
    }
    let codes = pams::adc_hnsw::AdcCodes::load(&a[1], &a[2]).expect("codes+meta");
    let mut engine = pams::adc_hnsw::AdcHNSW::new(codes);
    engine.load_ypfl(&a[3]).expect("graph topology");
    let (edges, off) = engine.layer0_csr();
    let n = engine.len();
    let total_words: u64 = (edges.len() * pams::adc_hnsw::ADC_WORDS) as u64;
    println!("[COLOC] n={} layer0 edges={} blocks {:.2} GB",
             n, edges.len(), total_words as f64 * 8.0 / 1e9);

    // materialize the codes arena again for block assembly (engine owns its
    // copy; we rebuild from the file to keep the builder simple)
    let raw = std::fs::read(&a[1]).expect("codes file");
    let words: Vec<u64> = raw.chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();

    let t0 = std::time::Instant::now();
    let mut out = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&a[4]).expect("create out"));
    out.write_all(b"YPC1").unwrap();
    out.write_all(&(n as u64).to_le_bytes()).unwrap();
    out.write_all(&total_words.to_le_bytes()).unwrap();
    // off table (element offsets)
    let mut acc = 0u64;
    let mut off_buf = Vec::with_capacity((n + 1) * 8);
    off_buf.extend_from_slice(&acc.to_le_bytes());
    for i in 0..n {
        acc += (off[i + 1] as usize - off[i] as usize) as u64
            * pams::adc_hnsw::ADC_WORDS as u64;
        off_buf.extend_from_slice(&acc.to_le_bytes());
    }
    out.write_all(&off_buf).unwrap();
    // blocks, node by node (sequential writes; the OS coalesces)
    let mut block = Vec::with_capacity(64 * pams::adc_hnsw::ADC_WORDS * 8);
    for i in 0..n {
        let s = off[i] as usize;
        let e = off[i + 1] as usize;
        block.clear();
        for &to in &edges[s..e] {
            let base = to as usize * pams::adc_hnsw::ADC_WORDS;
            block.extend_from_slice(&words[base..base + pams::adc_hnsw::ADC_WORDS]);
        }
        out.write_all(bytemuck(&mut block)).unwrap();
        if i % 200_000 == 0 {
            println!("[COLOC] {}/{} [{:.0}s]", i, n, t0.elapsed().as_secs_f64());
        }
    }
    println!("[COLOC] DONE [{}] -> {}", t0.elapsed().as_secs_f64(), a[4]);
}

fn bytemuck(v: &mut [u64]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 8) }
}
