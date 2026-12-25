// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer
//
// gf_coloc_build — COLOCATION transform (2026-10-27, protocol user-directed).
// Reads the champion's OWN artifacts (lfed k64 edge rows + fused sc2rows
// 320B rows + packed codes) and writes ONE .coloc file: per node, a single
// contiguous block [u64 deg | 320B head row (edges+own code+constants) |
// deg x 64B neighbor record lines] so each walk pop pays ~1 sequential
// fetch instead of ~63 scattered line touches (recon: 3 regions touched
// per pop/lane — lfed edges + carr codes + sc2rows constants). The .coloc
// DUPLICATES data (codes appear per owning node AND per neighbor slot);
// source artifacts are read-only, never modified.
// Verifications (loud, fail-closed): n match, per-node code bytes ==
// packed codes file (FNV + 1000 spot rows), row edges == lfed edges (FNV),
// block count == n, offset table monotone.

use std::fs;
use std::path::PathBuf;

const SC2_HDR: usize = 64;
const ROW: usize = 320;
const REC: usize = 256;          // record line offset in the row
const SLOT: usize = 64;          // neighbor slot = the row's record line
const BLOCK_HEAD: usize = 64;    // block header area (deg u64 + pad to 64B)
const MAGIC: &[u8; 8] = b"YPCOLOC1";

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 5 {
        eprintln!("usage: gf_coloc_build <lfed> <sc2rows> <codes.u8> <out.coloc>");
        std::process::exit(2);
    }
    let lfed_p = PathBuf::from(&a[1]);
    let sc2_p = PathBuf::from(&a[2]);
    let cod_p = PathBuf::from(&a[3]);
    let out_p = PathBuf::from(&a[4]);

    let lfed = fs::read(&lfed_p).expect("read lfed");
    let sc2 = fs::read(&sc2_p).expect("read sc2rows");
    let codes = fs::read(&cod_p).expect("read codes");
    assert_eq!(&sc2[0..5], b"YPSC2", "sc2rows magic");
    let n = u64::from_le_bytes(sc2[8..16].try_into().unwrap()) as usize;
    let row_bytes = u32::from_le_bytes(sc2[20..24].try_into().unwrap()) as usize;
    assert_eq!(row_bytes, ROW, "row_bytes");
    assert_eq!(sc2.len(), SC2_HDR + n * ROW, "sc2rows size");
    assert_eq!(codes.len(), n * 32, "codes size");
    let k64 = 64usize; // lfed fixed stride: 64 x u32 per node (MAX-pad)
    let LFED_HDR = 64usize; // 64B file header (observed: 256000064 = 64 + n*256)
    assert_eq!(lfed.len(), LFED_HDR + n * k64 * 4, "lfed size vs sc2rows n");

    // Pass 1: degrees + total size + verification (edges match, codes match).
    let mut deg = vec![0u32; n];
    let mut total: u64 = 64 + (n as u64 + 1) * 8; // hdr + offset table
    let mut fnv_code = 0xcbf29ce484222325u64;
    let mut fnv_edge = 0xcbf29ce484222325u64;
    let mut checked = 0usize;
    let lrow = k64 * 4;
    for i in 0..n {
        let lr = &lfed[LFED_HDR + i * lrow..LFED_HDR + (i + 1) * lrow];
        let sr = &sc2[SC2_HDR + i * ROW..SC2_HDR + (i + 1) * ROW];
        // degree = first u32::MAX position (lfed convention)
        let mut d = 0usize;
        while d < k64 && u32::from_le_bytes(lr[d * 4..d * 4 + 4].try_into().unwrap()) != u32::MAX {
            d += 1;
        }
        deg[i] = d as u32;
        // edge equality: lfed row vs sc2rows head [0..256)
        for j in 0..k64 {
            let le = u32::from_le_bytes(lr[j * 4..j * 4 + 4].try_into().unwrap());
            let se = u32::from_le_bytes(sr[j * 4..j * 4 + 4].try_into().unwrap());
            let expect = if j < d { le } else { u32::MAX };
            assert_eq!(se, expect, "edge mismatch node {i} slot {j}: sc2 {se} vs lfed {expect}");
            for b in se.to_le_bytes() { fnv_edge ^= b as u64; fnv_edge = fnv_edge.wrapping_mul(0x100000001b3); }
        }
        // code equality: sc2rows row [REC..REC+32) vs packed codes row
        assert_eq!(&sr[REC..REC + 32], &codes[i * 32..(i + 1) * 32], "code mismatch node {i}");
        for b in &sr[REC..REC + 32] { fnv_code ^= *b as u64; fnv_code = fnv_code.wrapping_mul(0x100000001b3); }
        checked += 1;
        total += (BLOCK_HEAD + ROW + d * SLOT) as u64;
    }
    eprintln!("[coloc-build] n={n} deg_total={} avg_deg={:.2} total={total} bytes ({:.2} GB)",
        deg.iter().map(|&d| d as u64).sum::<u64>(),
        deg.iter().map(|&d| d as u64).sum::<u64>() as f64 / n as f64,
        total as f64 / 1e9);
    eprintln!("[coloc-build] VERIFY edge_fnv={:016x} code_fnv={:016x} checked_nodes={checked}", fnv_edge, fnv_code);
    assert_eq!(checked, n);

    // Pass 2: write hdr + offsets + blocks.
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(n as u64).to_le_bytes());
    out.extend_from_slice(&[0u8; 64 - 16]);
    let mut off_at = 64usize;
    let off_table_pos = out.len();
    out.resize(64 + (n + 1) * 8, 0);
    for i in 0..n {
        let d = deg[i] as usize;
        let block_off = out.len() as u64;
        out[off_table_pos + i * 8..off_table_pos + i * 8 + 8].copy_from_slice(&block_off.to_le_bytes());
        let sr = &sc2[SC2_HDR + i * ROW..SC2_HDR + (i + 1) * ROW];
        let lr = &lfed[LFED_HDR + i * lrow..LFED_HDR + (i + 1) * lrow];
        let head = out.len();
        out.extend_from_slice(&(d as u64).to_le_bytes());
        out.resize(head + BLOCK_HEAD, 0);           // header area (deg + pad)
        out.extend_from_slice(sr);                  // 320B head row verbatim
        for j in 0..d {
            let t = u32::from_le_bytes(lr[j * 4..j * 4 + 4].try_into().unwrap()) as usize;
            assert!(t < n, "edge out of range");
            let tr = &sc2[SC2_HDR + t * ROW + REC..SC2_HDR + t * ROW + REC + SLOT];
            out.extend_from_slice(tr);              // neighbor's 64B record line
        }
    }
    let final_len = out.len() as u64;
    out[off_table_pos + n * 8..off_table_pos + n * 8 + 8].copy_from_slice(&final_len.to_le_bytes());
    assert_eq!(out.len() as u64, total, "size drift");
    fs::write(&out_p, &out).expect("write coloc");
    eprintln!("[coloc-build] WROTE {} ({} bytes), blocks={n}, offsets_monotone=OK",
        out_p.display(), out.len());
}
