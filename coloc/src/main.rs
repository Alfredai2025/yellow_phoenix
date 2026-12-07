// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Marc John Sawyer

// coloc_build.rs — NIGHT COUNCIL lever (e) (2026-12-02, pre-registered in
// /root/glove_probe/COUNCIL_NIGHT_20261202.md): per-EDGE target-code
// colocation builder (the VIBE-leader layout: gathers become sequential).
//
// Row per node u (fixed stride, 64B-aligned): K u32 edge-target ids (pad
// u32::MAX) followed by K 54B slots (50B 2-bit code row of the TARGET +
// 4B its dec_norm2 f32 LE; pad slots zeroed). K = max degree over the graph.
// The walk's whole expansion becomes one sequential ~1.9KB row read instead
// of 1 CSR span + deg random 50B fetches + deg random dn2 fetches.
//
// Format (all LE):
//   magic "CLOC" | version u32 = 1 | n u64 | k u32 | slot u32 = 54 |
//   row_bytes u32 (= 4*K + 54*K) | deg_total u64 | fnv u64 (FNV-1a over the
//   concatenated per-node real-id streams, u32 LE bytes — LFED tripwire class)
//   then n rows.
//
// Usage: coloc_build <graph.ypfl> <codes2bit.u8> <dn2.f32> <out.coloc>
// Self-checks: max degree, deg_total vs off[n], code/dn2 sizes; the engine
// loader re-verifies (full id-stream FNV + sampled code/dn2 rows) at attach.

use std::fs;
use std::io::Write;

// PHASE 2 item 3 (2026-12-02): runtime-d — the 2-bit row payload is d/4
// bytes (derived from codes.len()/n at load), slot = payload + 4B dn2.
// (Was: const BYTES2 = 50 / SLOT = 54, glove-200-only.)

fn read_u64le(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn read_u32le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

struct Graph {
    n: usize,
    to: Vec<u32>,
    off: Vec<u32>,
}

fn load_graph(path: &str) -> Graph {
    let raw = fs::read(path).expect("read graph");
    assert_eq!(&raw[0..4], b"YPFL", "bad magic");
    assert_eq!(raw[4], 3, "bad version");
    let n = read_u64le(&raw, 5 + 6 * 8) as usize;
    let mut o = 5 + 7 * 8;
    let arena = read_u64le(&raw, o) as usize;
    o += 8 + arena * 4 + 16 * n;
    let elen = read_u64le(&raw, o) as usize;
    o += 8;
    let mut to = Vec::with_capacity(elen);
    for i in 0..elen {
        to.push(read_u32le(&raw, o + i * 8));
    }
    o += elen * 8;
    let mut off = Vec::with_capacity(n + 1);
    for i in 0..=n {
        off.push(read_u32le(&raw, o + i * 4));
    }
    Graph { n, to, off }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: {} <graph.ypfl> <codes2bit.u8> <dn2.f32> <out.coloc>", a[0]);
        std::process::exit(2);
    }
    let t0 = std::time::Instant::now();
    let g = load_graph(&a[1]);
    let codes = fs::read(&a[2]).expect("codes");
    let dn2raw = fs::read(&a[3]).expect("dn2");
    assert_eq!(codes.len() % g.n, 0, "codes size not a multiple of n");
    let bytes2 = codes.len() / g.n; // runtime 2-bit row payload = d/4
    let slot = bytes2 + 4; // + fused dn2 f32
    assert!(bytes2 >= 8 && bytes2 <= 256, "implausible row payload {bytes2}");
    assert_eq!(dn2raw.len(), g.n * 4, "dn2 size");
    assert_eq!(g.off[g.n] as usize, g.to.len(), "off[n] != E");

    let mut k = 0usize;
    for i in 0..g.n {
        let d = (g.off[i + 1] - g.off[i]) as usize;
        if d > k {
            k = d;
        }
    }
    let row = 4 * k + slot * k;
    eprintln!(
        "[coloc_build] n={} E={} maxdeg={} row={}B (payload={}B slot={}B) total={}MB",
        g.n,
        g.to.len(),
        k,
        row,
        bytes2,
        slot,
        (g.n as u64 * row as u64) >> 20
    );

    let mut hdr = Vec::with_capacity(64);
    hdr.extend_from_slice(b"CLOC");
    hdr.extend_from_slice(&1u32.to_le_bytes());
    hdr.extend_from_slice(&(g.n as u64).to_le_bytes());
    hdr.extend_from_slice(&(k as u32).to_le_bytes());
    hdr.extend_from_slice(&(slot as u32).to_le_bytes());
    hdr.extend_from_slice(&(row as u32).to_le_bytes());
    // deg_total + fnv placeholders patched at the end (seek back); header
    // padded to 64B so rows are 64B-aligned (row stride 58*K, K=32 -> 1856
    // = 29*64).
    hdr.extend_from_slice(&0u64.to_le_bytes());
    hdr.extend_from_slice(&0u64.to_le_bytes());
    while hdr.len() < 64 {
        hdr.push(0);
    }
    let hdr_len = hdr.len();

    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |b: u8| {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };

    let f = fs::File::create(&a[4]).expect("create out");
    let mut w = std::io::BufWriter::with_capacity(1 << 22, f);
    w.write_all(&hdr).expect("write hdr");

    let mut rowbuf = vec![0u8; row];
    let mut deg_total = 0u64;
    for u in 0..g.n {
        let (s, e) = (g.off[u] as usize, g.off[u + 1] as usize);
        let deg = e - s;
        rowbuf.fill(0);
        for t in 0..deg {
            let nb = g.to[s + t];
            rowbuf[t * 4..t * 4 + 4].copy_from_slice(&nb.to_le_bytes());
            for b in nb.to_le_bytes() {
                mix(b);
            }
            let src = &codes[nb as usize * bytes2..(nb as usize + 1) * bytes2];
            let so = 4 * k + t * slot;
            rowbuf[so..so + bytes2].copy_from_slice(src);
            rowbuf[so + bytes2..so + slot]
                .copy_from_slice(&dn2raw[nb as usize * 4..nb as usize * 4 + 4]);
        }
        for t in deg..k {
            rowbuf[t * 4..t * 4 + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        }
        deg_total += deg as u64;
        w.write_all(&rowbuf).expect("write row");
        if u % 200_000 == 0 {
            eprintln!("[coloc_build] {}/{} ({:.0}s)", u, g.n, t0.elapsed().as_secs_f64());
        }
    }
    w.flush().expect("flush");
    drop(w);

    // patch deg_total + fnv into the header
    use std::io::{Read, Seek, SeekFrom};
    let mut f = fs::OpenOptions::new().read(true).write(true).open(&a[4]).expect("reopen");
    let mut tail = Vec::with_capacity(16);
    tail.extend_from_slice(&deg_total.to_le_bytes());
    tail.extend_from_slice(&h.to_le_bytes());
    f.seek(SeekFrom::Start(28)).expect("seek");
    f.write_all(&tail).expect("patch");
    // readback verify
    f.seek(SeekFrom::Start(0)).expect("seek0");
    let mut chk = vec![0u8; hdr_len];
    f.read_exact(&mut chk).expect("readback");
    assert_eq!(read_u64le(&chk, 28), deg_total, "deg_total readback");
    assert_eq!(read_u64le(&chk, 36), h, "fnv readback");
    let meta = fs::metadata(&a[4]).expect("meta");
    assert_eq!(
        meta.len() as usize,
        hdr_len + g.n * row,
        "file size mismatch"
    );
    eprintln!(
        "[coloc_build] DONE: {} ({}B, deg_total={}, fnv={:016x}) in {:.0}s",
        a[4],
        meta.len(),
        deg_total,
        h,
        t0.elapsed().as_secs_f64()
    );
}
