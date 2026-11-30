// SPDX-License-Identifier: AGPL-3.0-or-later
// rq2_tcoloc.rs — build YPT2 transposed layer-0 coloc blocks for the 2-bit
// RaBitQ NEON batch kernel (layer 1, spec §3, 2026-10-15). Fork of
// pq_tcoloc.rs with the variable-block format:
//   magic "YPT2" | u64 n | u64 reserved(=0) | u64 off[n+1] | off[n] x 3072B
// Per node i: nblk = ceil(deg/32) blocks; block b lane l holds
// edges[s+32b+l]'s code byte g at block[g*32+l]. Pad lanes duplicate edge[0]
// (walk discards them). deg==0 -> zero blocks. Assert deg <= 64 (vamana R).
// Usage: rq2_tcoloc <codes.u8> <graph.ypfl> <out.bin>

use std::io::Write;

const GROUPS: usize = 96;
const LANES: usize = 32;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: rq2_tcoloc <codes.u8> <graph.ypfl> <out.bin>");
        std::process::exit(2);
    }
    let raw = std::fs::read(&a[1]).expect("codes");
    let n = raw.len() / 96; // 96 B rows (2-bit mode)
    assert!(n * 96 == raw.len(), "codes must be flat 96B rows");

    // topology via the RQ engine (dummy factors — CSR only)
    let z384 = vec![0f32; 384 * 384];
    let ones = vec![1f32; n];
    let zeros = vec![0f32; n];
    let mut engine = pams::rabitq::Rabitq::from_files_2bit(
        &raw, &ones, &ones, &z384, vec![0.0; 4], &zeros);
    engine.load_ypfl(&a[2]).expect("graph");
    assert_eq!(engine.len(), n, "graph/codes n mismatch");
    let (edges, off) = engine.layer0_csr();

    let t0 = std::time::Instant::now();
    // pass 1: block counts -> off table
    let mut offs = Vec::with_capacity(n + 1);
    offs.push(0u64);
    for i in 0..n {
        let deg = off[i + 1] as usize - off[i] as usize;
        assert!(deg <= 64, "degree {deg} > 64 (vamana R) at node {i}");
        offs.push(offs[i] + deg.div_ceil(LANES) as u64);
    }
    let total_blocks = offs[n];
    let mut out = std::io::BufWriter::with_capacity(16 << 20, std::fs::File::create(&a[3]).expect("create"));
    out.write_all(b"YPT2").unwrap();
    out.write_all(&(n as u64).to_le_bytes()).unwrap();
    out.write_all(&0u64.to_le_bytes()).unwrap(); // reserved
    for &o in &offs {
        out.write_all(&o.to_le_bytes()).unwrap();
    }
    // pass 2: blocks
    let mut block = [0u8; GROUPS * LANES];
    for i in 0..n {
        let s = off[i] as usize;
        let deg = off[i + 1] as usize - s;
        for b in 0..(offs[i + 1] - offs[i]) as usize {
            for lane in 0..LANES {
                let li = 32 * b + lane;
                let to = edges[if li < deg { s + li } else { s }] as usize;
                let row = &raw[to * 96..to * 96 + 96];
                for g in 0..GROUPS {
                    block[g * LANES + lane] = row[g];
                }
            }
            out.write_all(&block).unwrap();
        }
        if i % 200_000 == 0 {
            println!("[RQ2TCOLOC] {}/{} [{:.0}s]", i, n, t0.elapsed().as_secs_f64());
        }
    }
    out.flush().unwrap();
    println!("[RQ2TCOLOC] DONE n={} blocks={} bytes={} [{:.0}s] -> {}",
        n, total_blocks, 12 + 8 * (n + 2) + total_blocks as usize * 3072,
        t0.elapsed().as_secs_f64(), a[3]);
    println!("=== STAGE 3 DONE: rq2_tcoloc build ===");
}
