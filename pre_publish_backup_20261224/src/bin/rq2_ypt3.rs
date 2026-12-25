// SPDX-License-Identifier: AGPL-3.0-or-later
// rq2_ypt3.rs — BUILDER BLOCK 9: YPT3 fused per-node records (2026-10-17).
//
// Mechanism-targeted fix from the definitive quiet profile (~/yp_ann/logs,
// YP_PROF=1): the layer-0 walk makes TWO serially-dependent random DRAM
// fetches per pop — (1) the CSR edge slice from the ~2.35GB YPFL graph
// ('preamble'), (2) the tcoloc block(s) from the ~4.6GB YPT2 file
// ('eval incl block loop'). Fusing both into ONE per-node record halves the
// random-access count per step.
//
// YPT3 format:
//   "YPT3" | u64 n | u64 total_bytes | u64 off[n+1]            (absolute byte
//   offsets, prefix; records start at align128(20 + 8*(n+1)))
// Per-node record (128B-aligned):
//   [u32 deg][u32 pad][deg x u32 edges][zero-pad to 128][ceil(deg/32) x 3072B
//   transposed blocks, byte-identical to the YPT2 blocks for the same node:
//   block b lane l = codes[edges[32b+l]] row (96B, [96][32] transposed);
//   pad lanes duplicate edges[0]'s row]
//
// Integrity (loud, mandatory — mirrors the gorder tool's invariant):
//   - edge-multiset FNV-1a (canonical undirected keys, sorted) BEFORE (from
//     the source CSR) == AFTER (re-read from the written YPT3 file, full E).
//   - deg preserved for ALL nodes (full coverage, not a sample).
//   - tripwire: 256 sampled nodes — record edges AND every block lane
//     (including pads) match the source CSR + code rows on on-disk re-read.
//
// Usage: rq2_ypt3 <codes.u8> <graph.ypfl> <out.bin>

use std::io::{Read, Seek, SeekFrom, Write};

const GROUPS: usize = 96;
const LANES: usize = 32;
const BLK: usize = GROUPS * LANES; // 3072

#[inline(always)]
fn align128(x: usize) -> usize {
    x.div_ceil(128) * 128
}

fn fnv_keys(keys: &[u64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &k in keys {
        for b in k.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: rq2_ypt3 <codes.u8> <graph.ypfl> <out.bin>");
        std::process::exit(2);
    }
    let t0 = std::time::Instant::now();
    let raw = std::fs::read(&a[1]).expect("codes");
    let n = raw.len() / 96; // 96 B rows (2-bit mode)
    assert!(n * 96 == raw.len(), "codes must be flat 96B rows");

    // topology via the RQ engine (dummy factors — CSR only), same as rq2_tcoloc
    let z384 = vec![0f32; 384 * 384];
    let ones = vec![1f32; n];
    let zeros = vec![0f32; n];
    let mut engine = pams::rabitq::Rabitq::from_files_2bit(
        &raw, &ones, &ones, &z384, vec![0.0; 4], &zeros);
    engine.load_ypfl(&a[2]).expect("graph");
    assert_eq!(engine.len(), n, "graph/codes n mismatch");
    let (edges, off) = engine.layer0_csr();
    let e_total = edges.len();
    assert_eq!(off[n] as usize, e_total, "off[n] != E");
    eprintln!("[RQ2YPT3] loaded n={} E={} [{:.0}s]", n, e_total, t0.elapsed().as_secs_f64());

    // ---------- stage A: edge-multiset hash BEFORE (source CSR) ----------
    let mut keys: Vec<u64> = Vec::with_capacity(e_total);
    for u in 0..n {
        for ei in off[u] as usize..off[u + 1] as usize {
            let v = edges[ei] as u64;
            let (lo, hi) = if (u as u64) < v { (u as u64, v) } else { (v, u as u64) };
            keys.push((hi << 32) | lo);
        }
    }
    keys.sort_unstable();
    let hash_before = fnv_keys(&keys);
    drop(keys);
    eprintln!("[RQ2YPT3] edge multiset hash (src) = {hash_before:016x} [{:.0}s]",
        t0.elapsed().as_secs_f64());

    // ---------- pass 1: record sizes -> off table ----------
    let mut offs = Vec::with_capacity(n + 1);
    let hdr = align128(20 + 8 * (n as u64 + 1) as usize) as u64;
    offs.push(hdr);
    for i in 0..n {
        let deg = off[i + 1] as usize - off[i] as usize;
        assert!(deg <= 64, "degree {deg} > 64 (vamana R) at node {i}");
        let payload = align128(8 + deg * 4) + deg.div_ceil(LANES) * BLK;
        offs.push(offs[i] + align128(payload) as u64);
    }
    let total_bytes = offs[n];
    eprintln!("[RQ2YPT3] records_start={hdr} total_bytes={total_bytes} ({:.2} GB) [{:.0}s]",
        total_bytes as f64 / 1e9, t0.elapsed().as_secs_f64());

    // ---------- pass 2: write header + off table + records ----------
    {
        let mut out = std::io::BufWriter::with_capacity(16 << 20,
            std::fs::File::create(&a[3]).expect("create"));
        out.write_all(b"YPT3").unwrap();
        out.write_all(&(n as u64).to_le_bytes()).unwrap();
        out.write_all(&total_bytes.to_le_bytes()).unwrap();
        for &o in &offs {
            out.write_all(&o.to_le_bytes()).unwrap();
        }
        // pad header region to records_start
        let pos = 20 + 8 * (n as u64 + 1);
        assert!(pos <= hdr);
        out.write_all(&vec![0u8; (hdr - pos) as usize]).unwrap();

        // every block lane is fully rewritten below (GROUPS x LANES writes
        // per block), so no cross-block state needs clearing.
        let mut block = [0u8; BLK];
        for i in 0..n {
            let s = off[i] as usize;
            let deg = off[i + 1] as usize - s;
            out.write_all(&(deg as u32).to_le_bytes()).unwrap();
            out.write_all(&0u32.to_le_bytes()).unwrap(); // pad field
            for &e in &edges[s..s + deg] {
                out.write_all(&e.to_le_bytes()).unwrap();
            }
            let edge_bytes = align128(8 + deg * 4);
            out.write_all(&vec![0u8; edge_bytes - 8 - deg * 4]).unwrap();
            for b in 0..deg.div_ceil(LANES) {
                for lane in 0..LANES {
                    let li = LANES * b + lane;
                    let to = edges[if li < deg { s + li } else { s }] as usize;
                    let row = &raw[to * 96..to * 96 + 96];
                    for g in 0..GROUPS {
                        block[g * LANES + lane] = row[g];
                    }
                }
                out.write_all(&block).unwrap();
            }
            if i % 200_000 == 0 {
                eprintln!("[RQ2YPT3] wrote {}/{} [{:.0}s]", i, n, t0.elapsed().as_secs_f64());
            }
        }
        out.flush().unwrap();
    }
    let disk = std::fs::metadata(&a[3]).map(|m| m.len()).unwrap_or(0);
    assert_eq!(disk, total_bytes, "on-disk size {disk} != header total_bytes {total_bytes}");
    eprintln!("[RQ2YPT3] wrote {} bytes [{:.0}s]", disk, t0.elapsed().as_secs_f64());

    // ---------- stage B: full on-disk re-read verification ----------
    let mut f = std::fs::File::open(&a[3]).expect("reopen out");
    let mut b4 = [0u8; 4];
    let mut b8 = [0u8; 8];
    f.read_exact(&mut b4).unwrap();
    assert_eq!(&b4, b"YPT3", "magic");
    f.read_exact(&mut b8).unwrap();
    assert_eq!(u64::from_le_bytes(b8) as usize, n, "n");
    f.read_exact(&mut b8).unwrap();
    assert_eq!(u64::from_le_bytes(b8), total_bytes, "total_bytes");
    let mut roff = Vec::with_capacity(n + 1);
    for _ in 0..=n {
        f.read_exact(&mut b8).unwrap();
        roff.push(u64::from_le_bytes(b8));
    }
    assert_eq!(roff, offs, "off table round-trip");
    assert_eq!(roff[0], hdr, "records start");
    assert_eq!(roff[n], total_bytes, "off[n] == total_bytes");

    // deg preserved, full coverage
    let mut deg_buf = [0u8; 8];
    let mut e_after: u64 = 0;
    let mut fkeys: Vec<u64> = Vec::with_capacity(e_total);
    for i in 0..n {
        f.seek(SeekFrom::Start(roff[i])).unwrap();
        f.read_exact(&mut deg_buf).unwrap();
        let deg = u32::from_le_bytes(deg_buf[..4].try_into().unwrap()) as usize;
        assert_eq!(deg, off[i + 1] as usize - off[i] as usize, "deg mismatch at node {i}");
        e_after += deg as u64;
        for _ in 0..deg {
            f.read_exact(&mut b4).unwrap();
            let v = u32::from_le_bytes(b4) as u64;
            let uu = i as u64;
            let (lo, hi) = if uu < v { (uu, v) } else { (v, uu) };
            fkeys.push((hi << 32) | lo);
        }
    }
    assert_eq!(e_after as usize, e_total, "E changed across write");
    fkeys.sort_unstable();
    let hash_after = fnv_keys(&fkeys);
    assert_eq!(hash_before, hash_after,
        "EDGE MULTISET INVARIANT VIOLATED: before={hash_before:016x} after={hash_after:016x}");
    println!("EDGE MULTISET INVARIANT PASS (N={n} E={e_total} fnv={hash_after:016x}) [{:.0}s]",
        t0.elapsed().as_secs_f64());
    drop(fkeys);

    // tripwire: 256 sampled nodes — edges + every block lane (incl. pads) vs source
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let sample = n.min(256);
    let mut checked = 0usize;
    let mut f2 = std::fs::File::open(&a[3]).expect("reopen out tripwire");
    for _ in 0..sample {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let cidx = (state % n as u64) as usize;
        let s = off[cidx] as usize;
        let deg = off[cidx + 1] as usize - s;
        let blk0 = roff[cidx] as usize + align128(8 + deg * 4);
        for b in 0..deg.div_ceil(LANES) {
            f2.seek(SeekFrom::Start((blk0 + b * BLK) as u64)).unwrap();
            let mut blk = [0u8; BLK];
            f2.read_exact(&mut blk).unwrap();
            for lane in 0..LANES {
                let li = LANES * b + lane;
                let to = edges[if li < deg { s + li } else { s }] as usize;
                let want = &raw[to * 96..to * 96 + 96];
                let got: Vec<u8> = (0..GROUPS).map(|g| blk[g * LANES + lane]).collect();
                assert_eq!(&got[..], want,
                    "YPT3 PAIRING BROKEN node {cidx} block {b} lane {lane}");
                checked += 1;
            }
        }
    }
    println!("YPT3 TRIPWIRE PASS ({sample} nodes, {checked} lane-rows on-disk) [{:.0}s]",
        t0.elapsed().as_secs_f64());
    eprintln!("[RQ2YPT3] DONE n={} total_bytes={} [{:.0}s] -> {}",
        n, total_bytes, t0.elapsed().as_secs_f64(), a[3]);
    println!("=== STAGE B9 DONE: rq2_ypt3 build (integrity PASS) ===");
}
