// SPDX-License-Identifier: AGPL-3.0-or-later
// rq2_ypt6.rs — SIZE-DIAL PHASE 1 (b27, 2026-10-20): YPT3 fused per-node
// records VERSION 3 — the code-width dial record builder.
//
// Extends the MOAT M2 v2 record (rq2_ypt5.rs) with a per-file lane width:
// the whole index is built at ONE code width — 24/32/40B (sub-1-bit
// dim-subsampled 1-bit rows, phase 1b), 48B (1-bit rows), 64B (2-bit x 256
// dims) or 96B (2-bit x 384 dims) — with the block unit, metadata unit and
// tripwires parameterized by that width. Everything else is verbatim v2:
// each lane_bytes*32 transposed code block is followed by a 256B
// lane-metadata unit — 32 x (f32 nr2, f32 k_inv), one entry per lane
// (pad lanes duplicate lane 0's neighbor, the v1 pad-code convention).
//
// YPT3 v3 format:
//   "YPT3" | u32 version=3 | u32 lane_bytes | u64 n | u64 total_bytes |
//   u64 off[n+1]            (absolute byte offsets, prefix; records start at
//   align128(28 + 8*(n+1)))
// v2 backward-compat: RqYpt3::load reads version 2 exactly as before
// (lane_bytes implied 96). v1 legacy parse unchanged.
//
// The lane width is INFERRED from the codes file against the graph n (48/64/
// 96 candidates tried loudly, graph n asserts the match) — no new argv.
// SIZE-DIAL 1b: sub-1-bit lanes 24/32/40B join the candidate set; the graph's
// node_count is pre-read from the YPFL header (61 bytes) so rejected widths
// fail BEFORE the full 2.4GB parse (P27 pre-flight spirit).
//
// SUB-1-BIT LANES (24/32/40B): the codes hold the sign bits of the top-
// variance k = lane_bytes*8 rotated dims only (ranking:
// rq1_subrank_dense_m_{k}d.u32, emitted by pack_rabitq1_sub.py). The record
// layout is UNCHANGED — blocks are [lane_bytes groups][32 lanes] at
// lane_bytes*32 bytes, unit stride lane_bytes*32 + 256 (24B: 1024 = 8x128,
// 32B: 1280 = 10x128, 40B: 1536 = 12x128 — all 128B multiples). The
// estimator subset math lives at the engine (set_sub_rank) and the packer.
// Block-aligned degree (D2 autopsy fix b): deg <= 32 fills ONE block at any
// width (48B: 1536B, 64B: 2048B, 96B: 3072B); the champion graph (avg deg
// 22.61) is mostly one-block — deg>32 nodes take ceil(deg/32) units, same
// as v2. Unit strides are multiples of 128 (48B: 1792 = 14x128, 64B: 2304
// = 18x128, 96B: 3328 = 26x128), keeping every code block 128B-aligned.
//
// BIT-IDENTICAL REQUIREMENT (spec §3/§5.4, unchanged from v2): the stored
// (nr2, k_inv) copies MUST be produced by the exact engine expressions —
// see the shared comment at the computation site below.
//
// Integrity (loud, mandatory — mirrors rq2_ypt5):
//   - edge-multiset FNV-1a (canonical undirected keys, sorted) BEFORE (source
//     CSR) == AFTER (re-read from the written v3 file, full E).
//   - deg preserved for ALL nodes (full coverage).
//   - tripwire: 256 sampled nodes — record edges AND every block lane
//     (including pads) match the source CSR + code rows AND every lane's
//     (nr2, k_inv) equals the engine-formula value, all on on-disk re-read.
//   - idempotent: written to <out>.tmp, atomic rename on full pass; the
//     on-disk size is asserted == header total_bytes BEFORE the rename.
//
// Usage: rq2_ypt6 <codes.u8> <sv.f32> <nr.f32> <graph.ypfl> <out.bin>

use std::io::{Read, Seek, SeekFrom, Write};

const LANES: usize = 32;
const META: usize = LANES * 8; // 256B: 32 x (f32 nr2, f32 k_inv)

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

fn read_f32(path: &str) -> Vec<f32> {
    let raw = std::fs::read(path).expect("read f32 file");
    assert!(raw.len() % 4 == 0, "{path}: not a f32 file");
    raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 {
        eprintln!("usage: rq2_ypt6 <codes.u8> <sv.f32> <nr.f32> <graph.ypfl> <out.bin>");
        std::process::exit(2);
    }
    eprintln!("[RQ2YPT6] SIZE-DIAL builder protocol=dial-v3 argv={:?}", &a[1..]);
    let t0 = std::time::Instant::now();
    let raw = std::fs::read(&a[1]).expect("codes");

    // ---- lane width inference: pre-read the graph node_count (YPFL header:
    // magic 4 | version 1 | dim,m,efc,efs,num_layers,ep,node_count 7 x u64)
    // so candidate widths that cannot match fail BEFORE the full parse.
    // Dummy factors (ones sv/nr/rv, zero P/levels) — the engine is used as
    // the vetted YPFL parser only; real metadata comes from the sv/nr argv.
    // 48B -> 1-bit ctor; 64B/96B -> 2-bit ctor (levels len 4); 24/32/40B ->
    // 1-bit ctor (sub-1-bit dim-subsampled lanes).
    let graph_n = {
        use std::io::Read;
        let mut f = std::fs::File::open(&a[4]).expect("open graph");
        let mut hdr = [0u8; 61];
        f.read_exact(&mut hdr).expect("ypfl header");
        assert_eq!(&hdr[0..4], b"YPFL", "bad graph magic");
        let v = hdr[4];
        assert!(v == 2 || v == 3 || v == 4 || v == 5, "unsupported ypfl v{v}");
        u64::from_le_bytes(hdr[53..61].try_into().unwrap()) as usize // node_count
    };
    let z384 = vec![0f32; 384 * 384];
    let mut engine = None;
    let mut row = 0usize;
    for cand in [96usize, 64, 48, 40, 32, 24] {
        if raw.len() % cand != 0 { continue; }
        let n_cand = raw.len() / cand;
        if n_cand != graph_n {
            eprintln!("[RQ2YPT6] lane_bytes={cand} rejected (codes n={n_cand} != graph n={graph_n})");
            continue;
        }
        let ones = vec![1f32; n_cand];
        let e = if cand <= 48 {
            pams::rabitq::Rabitq::from_files(&raw, &ones, &ones, &z384)
        } else {
            pams::rabitq::Rabitq::from_files_2bit(&raw, &ones, &ones, &z384,
                vec![0.0; 4], &ones)
        };
        let mut e = e;
        if e.load_ypfl(&a[4]).is_ok() && e.len() == n_cand {
            eprintln!("[RQ2YPT6] lane_bytes={cand} accepted (graph n == codes n={n_cand})");
            engine = Some(e);
            row = cand;
            break;
        }
        eprintln!("[RQ2YPT6] lane_bytes={cand} rejected (graph parse failed), trying next");
    }
    let mut engine = engine.unwrap_or_else(|| {
        eprintln!("=== RQ2YPT6 HARD FAIL: no lane width in {{24,32,40,48,64,96}} matches graph/codes ===");
        std::process::exit(1);
    });
    let n = engine.len();
    let blk = row * LANES;
    let unit = blk + META;
    eprintln!("[RQ2YPT6] lane_bytes={row} block={blk}B unit={unit}B n={n} [{:.0}s]",
        t0.elapsed().as_secs_f64());

    let sv = read_f32(&a[2]);
    let nr = read_f32(&a[3]);
    assert_eq!(sv.len(), n, "sv must be [N]");
    assert_eq!(nr.len(), n, "nr must be [N]");
    assert!(sv.iter().all(|&v| v > 0.0), "sv must be > 0 (rabitq load oath)");

    // EXACT ENGINE EXPRESSIONS (rabitq.rs from_files / from_files_2bit, the
    // nr2/k_inv construction) — bit-identical rk requires these two f32
    // computations to match the walk engine op-for-op, same as v2. The gate
    // arm must load the SAME sv/nr files this builder was given.
    let nr2: Vec<f32> = nr.iter().map(|&v| v * v).collect();
    let k_inv: Vec<f32> = nr.iter().zip(sv.iter()).map(|(&a, &b)| 2.0 * a / b).collect();

    let (edges, off) = engine.layer0_csr();
    let e_total = edges.len();
    assert_eq!(off[n] as usize, e_total, "off[n] != E");
    eprintln!("[RQ2YPT6] loaded n={} E={} [{:.0}s]", n, e_total, t0.elapsed().as_secs_f64());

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
    eprintln!("[RQ2YPT6] edge multiset hash (src) = {hash_before:016x} [{:.0}s]",
        t0.elapsed().as_secs_f64());

    // ---------- pass 1: record sizes -> off table ----------
    let mut offs = Vec::with_capacity(n + 1);
    let hdr = align128(28 + 8 * (n as u64 + 1) as usize) as u64;
    offs.push(hdr);
    for i in 0..n {
        let deg = off[i + 1] as usize - off[i] as usize;
        assert!(deg <= 64, "degree {deg} > 64 (vamana R) at node {i}");
        let payload = align128(8 + deg * 4) + deg.div_ceil(LANES) * unit;
        offs.push(offs[i] + align128(payload) as u64);
    }
    let total_bytes = offs[n];
    eprintln!("[RQ2YPT6] records_start={hdr} total_bytes={total_bytes} ({:.2} GB) [{:.0}s]",
        total_bytes as f64 / 1e9, t0.elapsed().as_secs_f64());

    // ---------- pass 2: write header + off table + records (.tmp) ----------
    let out_tmp = format!("{}.tmp", a[5]);
    {
        let mut out = std::io::BufWriter::with_capacity(16 << 20,
            std::fs::File::create(&out_tmp).expect("create tmp"));
        out.write_all(b"YPT3").unwrap();
        out.write_all(&3u32.to_le_bytes()).unwrap(); // version = 3
        out.write_all(&(row as u32).to_le_bytes()).unwrap(); // lane_bytes
        out.write_all(&(n as u64).to_le_bytes()).unwrap();
        out.write_all(&total_bytes.to_le_bytes()).unwrap();
        for &o in &offs {
            out.write_all(&o.to_le_bytes()).unwrap();
        }
        let pos = 28 + 8 * (n as u64 + 1);
        assert!(pos <= hdr);
        out.write_all(&vec![0u8; (hdr - pos) as usize]).unwrap();

        // every block lane + metadata slot is fully rewritten below
        // (lane_bytes x LANES writes per block, 32 x 2 f32 per unit).
        let mut block = vec![0u8; blk];
        let mut meta = [0f32; LANES * 2];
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
                    // pad lanes duplicate lane 0's neighbor (v1 convention)
                    let to = edges[if li < deg { s + li } else { s }] as usize;
                    let rrow = &raw[to * row..to * row + row];
                    for g in 0..row {
                        block[g * LANES + lane] = rrow[g];
                    }
                    meta[lane * 2] = nr2[to];
                    meta[lane * 2 + 1] = k_inv[to];
                }
                out.write_all(&block).unwrap();
                for &m in &meta {
                    out.write_all(&m.to_le_bytes()).unwrap();
                }
            }
            if i % 200_000 == 0 {
                eprintln!("[RQ2YPT6] wrote {}/{} [{:.0}s]", i, n, t0.elapsed().as_secs_f64());
            }
        }
        out.flush().unwrap();
    }
    // idempotency gate: the tmp file must be EXACTLY the header-declared
    // size before the atomic rename publishes it.
    let disk = std::fs::metadata(&out_tmp).map(|m| m.len()).unwrap_or(0);
    assert_eq!(disk, total_bytes,
        "on-disk size {disk} != header total_bytes {total_bytes} — NOT renaming");
    std::fs::rename(&out_tmp, &a[5]).expect("atomic rename tmp -> out");
    eprintln!("[RQ2YPT6] wrote+renamed {} bytes [{:.0}s]", disk, t0.elapsed().as_secs_f64());

    // ---------- stage B: full on-disk re-read verification ----------
    let mut f = std::fs::File::open(&a[5]).expect("reopen out");
    let mut b4 = [0u8; 4];
    let mut b8 = [0u8; 8];
    f.read_exact(&mut b4).unwrap();
    assert_eq!(&b4, b"YPT3", "magic");
    f.read_exact(&mut b4).unwrap();
    assert_eq!(u32::from_le_bytes(b4), 3, "version must be 3");
    f.read_exact(&mut b4).unwrap();
    assert_eq!(u32::from_le_bytes(b4) as usize, row, "lane_bytes round-trip");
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

    // tripwire: 256 sampled nodes — edges + every block lane (incl. pads) +
    // every lane's (nr2, k_inv) metadata vs source, all on on-disk re-read
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let sample = n.min(256);
    let mut checked = 0usize;
    let mut f2 = std::fs::File::open(&a[5]).expect("reopen out tripwire");
    for _ in 0..sample {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let cidx = (state % n as u64) as usize;
        let s = off[cidx] as usize;
        let deg = off[cidx + 1] as usize - s;
        let blk0 = roff[cidx] as usize + align128(8 + deg * 4);
        for b in 0..deg.div_ceil(LANES) {
            f2.seek(SeekFrom::Start((blk0 + b * unit) as u64)).unwrap();
            let mut blk = vec![0u8; blk];
            f2.read_exact(&mut blk).unwrap();
            let mut mbuf = [0u8; META];
            f2.read_exact(&mut mbuf).unwrap();
            for lane in 0..LANES {
                let li = LANES * b + lane;
                let to = edges[if li < deg { s + li } else { s }] as usize;
                let want = &raw[to * row..to * row + row];
                let got: Vec<u8> = (0..row).map(|g| blk[g * LANES + lane]).collect();
                assert_eq!(&got[..], want,
                    "YPT3 v3 PAIRING BROKEN node {cidx} block {b} lane {lane}");
                let m2 = f32::from_le_bytes(mbuf[lane * 8..lane * 8 + 4].try_into().unwrap());
                let ki2 = f32::from_le_bytes(mbuf[lane * 8 + 4..lane * 8 + 8].try_into().unwrap());
                assert_eq!((m2, ki2), (nr2[to], k_inv[to]),
                    "YPT3 v3 METADATA MISMATCH node {cidx} block {b} lane {lane}");
                checked += 1;
            }
        }
    }
    println!("YPT3 v3 TRIPWIRE PASS ({sample} nodes, {checked} lane-rows + metadata on-disk, lane_bytes={row}) [{:.0}s]",
        t0.elapsed().as_secs_f64());
    eprintln!("[RQ2YPT6] DONE n={} lane_bytes={} total_bytes={} [{:.0}s] -> {}",
        n, row, total_bytes, t0.elapsed().as_secs_f64(), a[5]);
    println!("=== STAGE DIAL BUILDER DONE: rq2_ypt6 v3 build lane_bytes={row} (integrity PASS) ===");
}
