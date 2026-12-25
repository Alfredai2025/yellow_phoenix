// SPDX-License-Identifier: AGPL-3.0-or-later
// rq1_tcoloc.rs — BUILDER BLOCK 23 (D2, 2026-10-18): build YPT1 transposed
// layer-0 coloc blocks for the 48B 1-bit RaBitQ batch kernel (rq1_batch32).
// Fork of rq2_tcoloc.rs with the 48B-row format:
//   magic "YPT1" | u64 n | u64 reserved(=0) | u64 off[n+1] | off[n] x 1536B
// Per node i: nblk = ceil(deg/32) blocks; block b lane l holds
// edges[s+32b+l]'s code byte g (g in 0..48) at block[g*32+l]. Pad lanes
// duplicate edge[0] (walk discards them). deg==0 -> zero blocks.
// Assert deg <= 64 (vamana R). Consumed by RqTcoloc::load (blk=1536) and the
// 1-bit arm of the search_layer batch path (bit1 gate in rabitq.rs).
// Usage: rq1_tcoloc <codes48.u8> <graph.ypfl> <out.bin>

use std::io::Write;

const GROUPS: usize = 48; // 48 code bytes per row = 48 byte-groups of 8 dims
const LANES: usize = 32;
const ROW: usize = 48;
const BLK: usize = GROUPS * LANES; // 1536

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: rq1_tcoloc <codes48.u8> <graph.ypfl> <out.bin>");
        std::process::exit(2);
    }
    let raw = std::fs::read(&a[1]).expect("codes");
    let n = raw.len() / ROW;
    assert!(n * ROW == raw.len(), "codes must be flat 48B rows (1-bit)");

    // topology via the RQ engine (dummy factors — CSR only); 1-bit mode:
    // from_files with a zero P (m=1), ones sv/nr — k_inv path unused here.
    let z384 = vec![0f32; 384 * 384];
    let ones = vec![1f32; n];
    let zeros = vec![0f32; n];
    let mut engine = pams::rabitq::Rabitq::from_files(&raw, &ones, &ones, &z384);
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
    out.write_all(b"YPT1").unwrap();
    out.write_all(&(n as u64).to_le_bytes()).unwrap();
    out.write_all(&0u64.to_le_bytes()).unwrap(); // reserved
    for &o in &offs {
        out.write_all(&o.to_le_bytes()).unwrap();
    }
    // pass 2: blocks
    let mut block = [0u8; BLK];
    for i in 0..n {
        let s = off[i] as usize;
        let deg = off[i + 1] as usize - s;
        for b in 0..(offs[i + 1] - offs[i]) as usize {
            for lane in 0..LANES {
                let li = 32 * b + lane;
                let to = edges[if li < deg { s + li } else { s }] as usize;
                let row = &raw[to * ROW..to * ROW + ROW];
                for g in 0..GROUPS {
                    block[g * LANES + lane] = row[g];
                }
            }
            out.write_all(&block).unwrap();
        }
        if i % 200_000 == 0 {
            println!("[RQ1TCOLOC] {}/{} [{:.0}s]", i, n, t0.elapsed().as_secs_f64());
        }
    }
    out.flush().unwrap();
    println!("[RQ1TCOLOC] DONE n={} blocks={} bytes={} [{:.0}s] -> {}",
        n, total_blocks, 12 + 8 * (n + 2) + total_blocks as usize * BLK,
        t0.elapsed().as_secs_f64(), a[3]);
    println!("=== STAGE 3 DONE: rq1_tcoloc build ===");
}
