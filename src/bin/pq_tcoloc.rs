// SPDX-License-Identifier: AGPL-3.0-or-later
// pq_tcoloc.rs — build TRANSPOSED layer-0 coloc blocks for the NEON batch
// kernel (2026-10-15). Per node: 96 groups x 32 lanes (padded), group-major.
// Lane i < deg holds neighbor i's code; pad lanes duplicate edge[0] (their
// scores are computed but discarded by the walk). Fixed 3072B blocks; offsets
// implicit (node i at i * 96*32). Format: magic "YPT1" | u64 n | blocks.
// Usage: pq_tcoloc <codes.u8> <graph.bin> <out.bin>

use std::io::Write;

const GROUPS: usize = 96;
const LANES: usize = 32;
const WORDS: usize = 12; // 96B rows

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: pq_tcoloc <codes.u8> <graph.bin> <out.bin>");
        std::process::exit(2);
    }
    let raw = std::fs::read(&a[1]).expect("codes");
    let n = raw.len() / 96; // 96 B rows
    assert!(n * 96 == raw.len());
    let _ = WORDS;

    // topology via the PQ engine (meta not needed for CSR extraction)
    // meta unused (CSR only); give the loader the real meta path if present
    let meta = std::env::var("YP_PQ_META")
        .unwrap_or_else(|_| "/Users/mac/yp_ann/data/vibe/yahoo-minilm_pq96_96.json".into());
    let codes = pams::pq_hnsw::PqCodes::load(&a[1], &meta).expect("codes load");
    let mut engine = pams::pq_hnsw::PqHNSW::new(codes);
    engine.load_ypfl(&a[2]).expect("graph");
    assert_eq!(engine.len(), n, "graph/codes n mismatch");
    let (edges, off) = engine.layer0_csr();

    let t0 = std::time::Instant::now();
    let mut out = std::io::BufWriter::with_capacity(16 << 20, std::fs::File::create(&a[3]).expect("create"));
    out.write_all(b"YPT1").unwrap();
    out.write_all(&(n as u64).to_le_bytes()).unwrap();
    let mut block = [0u8; GROUPS * LANES];
    for i in 0..n {
        let s = off[i] as usize;
        let e = off[i + 1] as usize;
        let deg = e - s;
        assert!(deg <= LANES, "degree {deg} > {LANES} at node {i}");
        block.fill(0);
        for lane in 0..LANES {
            let to = edges[if lane < deg { s + lane } else { s }] as usize;
            let row = &raw[to * 96..to * 96 + 96];
            for g in 0..GROUPS {
                block[g * LANES + lane] = row[g];
            }
        }
        out.write_all(&block).unwrap();
        if i % 200_000 == 0 {
            println!("[TCOLOC] {}/{} [{:.0}s]", i, n, t0.elapsed().as_secs_f64());
        }
    }
    println!("[TCOLOC] DONE n={} [{:.0}s] -> {}", n, t0.elapsed().as_secs_f64(), a[3]);
}
