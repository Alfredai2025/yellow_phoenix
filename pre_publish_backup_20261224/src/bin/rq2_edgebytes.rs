// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer

// rq2_edgebytes.rs — BLOCK 7 (P40 edge-bound pruning): build a YPFL v5 graph
// from the v3 f32build vamana graph + the raw payload, adding float_hnsw's v5
// edge-distance trailer (per-edge u8 quantized exact L2^2 d(u,v), one global
// scale f32 — save_v5 layout, byte-for-byte compatible with float_hnsw's
// loader and prune proof).
//
// QUANTIZER GUARANTEE (P40 soundness): byte = round(d/scale) clamped to
//   [0,255] with scale = max_d/255  =>  byte*scale + scale >= d for every
//   edge (round loses < 0.5*scale; the +scale margin covers it; the 255
//   clamp covers the max: 256*scale = 256/255*max_d > max_d). Verified
//   EXPLICITLY over all E edges after writing — loud failure, never silent.
//
// SCOPE NOTE (block-7 brief asked for PER-NODE scale): the v5 format carries
//   ONE trailing f32 scale (float_hnsw loader compat is explicitly required),
//   so this tool writes the float_hnsw-faithful GLOBAL scale. It MEASURES and
//   reports how much tighter per-node scales would be (mean/median node-local
//   scale vs global); if the prune measurement shows quantization looseness
//   as the binding limit, per-node refinement is a documented follow-up that
//   needs a sidecar or a format extension — NOT silently diverging from v5.
//
// Usage: rq2_edgebytes <in_v3.ypfl> <payload.f32> <out_v5.ypfl>
// Integrity: N/E/ep/header/ids/edges/cached-dists/off preserved (byte-level
//   re-read); edge-multiset FNV-1a (sorted canonical (min,max) pairs) identical
//   in-memory vs on-disk; decode of the WRITTEN bytes re-verified against
//   payload-recomputed exact dists (1/16 deterministic sample, full-coverage
//   guarantee check vs the stored exact dists).
// NOTE (2026-10-17, verification-rule find): the v3/v5 CACHED f32 edge dists
//   are D2 code-space distances (pq_vamana.rs format comment: "cached f32 =
//   D2 code-space dist") — NOT payload L2^2, even for f32build graphs (f32
//   modes change the PRUNING terms, the cache stays code-space). Correlation
//   with payload L2^2 ~0.82. They are reported here as DIAGNOSTIC ONLY and
//   are NOT a validity gate; the prune needs payload-space d(u,v), which is
//   what this tool computes (the walk keys live in the raw-L2 basis).

use std::io::{Read, Seek, SeekFrom, Write};

struct Ypfl {
    dim: u64, m: u64, efc: u64, efs: u64, ep: u64, n: u64,
    arena_len: u64, ids: Vec<u64>, edges: Vec<u32>, dists: Vec<f32>, off: Vec<u32>,
}

fn load_ypfl_v3(path: &str) -> std::io::Result<Ypfl> {
    let mut f = std::fs::File::open(path)?;
    let mut b8 = [0u8; 8];
    let mut b4 = [0u8; 4];
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)?;
    assert_eq!(&magic, b"YPFL", "bad magic");
    let mut vb = [0u8; 1];
    f.read_exact(&mut vb)?;
    assert_eq!(vb[0], 3, "expected YPFL v3 input, got version {}", vb[0]);
    let rd8 = |f: &mut std::fs::File, b: &mut [u8; 8]| -> std::io::Result<u64> {
        f.read_exact(b).map(|_| u64::from_le_bytes(*b))
    };
    let dim = rd8(&mut f, &mut b8)?;
    let m = rd8(&mut f, &mut b8)?;
    let efc = rd8(&mut f, &mut b8)?;
    let efs = rd8(&mut f, &mut b8)?;
    let num_layers = rd8(&mut f, &mut b8)?;
    assert_eq!(num_layers, 1, "expected single-layer vamana");
    let ep = rd8(&mut f, &mut b8)?;
    let n = rd8(&mut f, &mut b8)?;
    let arena_len = rd8(&mut f, &mut b8)?;
    f.seek(SeekFrom::Current((arena_len * 4) as i64))?;
    let mut ids = Vec::with_capacity(n as usize);
    for _ in 0..n {
        ids.push(rd8(&mut f, &mut b8)?);
        let _ = rd8(&mut f, &mut b8)?; // off = id*dim convention, not needed
    }
    let edges_len = rd8(&mut f, &mut b8)? as usize;
    let mut edges = Vec::with_capacity(edges_len);
    let mut dists = Vec::with_capacity(edges_len);
    for _ in 0..edges_len {
        f.read_exact(&mut b4)?;
        edges.push(u32::from_le_bytes(b4));
        f.read_exact(&mut b4)?;
        dists.push(f32::from_le_bytes(b4));
    }
    let mut off = Vec::with_capacity(n as usize + 1);
    for _ in 0..n + 1 {
        f.read_exact(&mut b4)?;
        off.push(u32::from_le_bytes(b4));
    }
    Ok(Ypfl { dim, m, efc, efs, ep, n, arena_len, ids, edges, dists, off })
}

/// exact squared L2 between payload rows a and b, 4 independent accumulators
/// (LLVM vectorizes the reduction). The summation ORDER is fixed by this loop
/// shape, so recomputations are bit-identical — the cross-checks are exact.
#[inline]
fn l2sq(p: &[f32], a: usize, b: usize, d: usize) -> f32 {
    let (ra, rb) = (&p[a * d..a * d + d], &p[b * d..b * d + d]);
    let (mut s0, mut s1, mut s2, mut s3) = (0f32, 0f32, 0f32, 0f32);
    let mut j = 0;
    while j + 4 <= d {
        let d0 = ra[j] - rb[j];
        let d1 = ra[j + 1] - rb[j + 1];
        let d2 = ra[j + 2] - rb[j + 2];
        let d3 = ra[j + 3] - rb[j + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
        j += 4;
    }
    while j < d {
        let dd = ra[j] - rb[j];
        s0 += dd * dd;
        j += 1;
    }
    (s0 + s1) + (s2 + s3)
}

/// FNV-1a over the SORTED canonical (min,max) undirected edge keys — the
/// edge-multiset invariant hash (block-3 precedent, step4_gorder_verify.py).
fn fnv_sorted_pairs(keys: &[u64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for k in keys {
        for b in k.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn canonical_keys(n: usize, off: &[u32], edges: &[u32]) -> Vec<u64> {
    let mut keys: Vec<u64> = Vec::with_capacity(edges.len());
    for u in 0..n {
        for ei in off[u] as usize..off[u + 1] as usize {
            let x = u.min(edges[ei] as usize) as u64;
            let y = u.max(edges[ei] as usize) as u64;
            keys.push((x << 32) | y);
        }
    }
    keys.sort_unstable();
    keys
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 4 {
        eprintln!("usage: {} <in_v3.ypfl> <payload.f32> <out_v5.ypfl>", a[0]);
        std::process::exit(2);
    }
    let t0 = std::time::Instant::now();
    eprintln!("=== RQ2_EDGEBYTES START in={} ===", a[1]);

    // ---- stage 1: load graph + payload ----
    let g = load_ypfl_v3(&a[1]).expect("load v3");
    let (n, e_total) = (g.n as usize, g.edges.len());
    assert_eq!(g.off.len(), n + 1, "off arity");
    assert_eq!(g.off[n] as usize, e_total, "off[n] != E");
    eprintln!("[edgebytes] v3 loaded n={} E={} ep={} dim={} m={} efc={} efs={} arena_words={} [{:.1}s]",
        n, e_total, g.ep, g.dim, g.m, g.efc, g.efs, g.arena_len, t0.elapsed().as_secs_f64());
    assert!(n > 0 && e_total > 0);

    let payload_b = std::fs::read(&a[2]).expect("payload");
    let d = g.dim as usize;
    assert!(payload_b.len() % (d * 4) == 0,
        "payload size {} not a multiple of dim {} x 4", payload_b.len(), d);
    let payload_rows = payload_b.len() / (d * 4);
    let payload: Vec<f32> = payload_b.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    drop(payload_b);
    let max_id = g.ids.iter().max().copied().unwrap_or(0) as usize;
    assert!(max_id < payload_rows, "max node id {} >= payload rows {}", max_id, payload_rows);
    let identity = g.ids.iter().enumerate().all(|(i, &id)| id as usize == i);
    eprintln!("[edgebytes] payload rows={} dim={} identity_ids={} [{:.1}s]",
        payload_rows, d, identity, t0.elapsed().as_secs_f64());

    // ---- stage 2: exact d(u,v) for every edge (single pass, stored) ----
    // node u's row stays cache-hot across its ~16 edges; neighbor rows stream.
    let mut exact: Vec<f32> = Vec::with_capacity(e_total);
    let mut max_d = 0f32;
    let mut cached_worst = 0f32; // |cached build dist - recomputed| max
    let mut node_scale_hist: Vec<f32> = Vec::with_capacity(n);
    for u in 0..n {
        let row_u = g.ids[u] as usize;
        let mut node_max = 0f32;
        for ei in g.off[u] as usize..g.off[u + 1] as usize {
            let dv = l2sq(&payload, row_u, g.ids[g.edges[ei] as usize] as usize, d);
            let dc = (g.dists[ei] - dv).abs();
            if dc > cached_worst { cached_worst = dc; }
            if dv > max_d { max_d = dv; }
            if dv > node_max { node_max = dv; }
            exact.push(dv);
        }
        node_scale_hist.push(node_max / 255.0);
        if u % 250_000 == 0 {
            eprintln!("[edgebytes] dist pass {:.0}% [{:.1}s]",
                100.0 * u as f64 / n as f64, t0.elapsed().as_secs_f64());
        }
    }
    assert_eq!(exact.len(), e_total);
    let scale = if max_d > 0.0 { max_d / 255.0 } else { 1.0 };
    eprintln!("[edgebytes] EXACT dists done: max_d={:.6} scale={:.8} [{:.1}s]",
        max_d, scale, t0.elapsed().as_secs_f64());
    // DIAGNOSTIC ONLY (not a gate): v3 cached dists are D2 code-space values
    // (see file header note) — expect loose agreement, never equality.
    eprintln!("[edgebytes] cached build dists (D2 code-space) vs payload L2^2: max|diff|={:.3e} — diagnostic, NOT a gate",
        cached_worst);
    // per-node scale tightness report (scope note: v5 carries ONE scale)
    node_scale_hist.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let med_scale = node_scale_hist[n / 2];
    let mean_scale = node_scale_hist.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    eprintln!("[edgebytes] per-node scale would be: mean={:.8} median={:.8} vs global={:.8} (global is x{:.2}/x{:.2} LOOSER)",
        mean_scale, med_scale, scale,
        scale / mean_scale as f32, scale / med_scale);

    // ---- stage 3: quantize (guarantee byte*scale+scale >= d, checked NOW) ----
    let mut qbytes: Vec<u8> = Vec::with_capacity(e_total);
    let mut viol = 0usize;
    let mut max_err = 0f32; // d - byte*scale (<= scale/2 expected)
    for &dv in &exact {
        let b = (dv / scale).round().clamp(0.0, 255.0) as u8;
        if b as f32 * scale + scale < dv { viol += 1; }
        let err = dv - b as f32 * scale;
        if err > max_err { max_err = err; }
        qbytes.push(b);
    }
    eprintln!("[edgebytes] quantized: guarantee violations={}/{} (MUST be 0) max_err={:.3e} (<= scale/2 = {:.3e})",
        viol, e_total, max_err, scale / 2.0);
    if viol > 0 {
        eprintln!("=== RQ2_EDGEBYTES HARD FAIL: quantizer guarantee violated in memory ===");
        std::process::exit(1);
    }

    // ---- stage 4: write v5 = v3 body byte-copied + version bump + trailer ----
    {
        let in_size = std::fs::metadata(&a[1]).map(|m| m.len()).unwrap_or(0);
        let expect = 4 + 1 + 8 * 8 + g.arena_len * 4 + n as u64 * 16 + 8
            + e_total as u64 * 8 + (n as u64 + 1) * 4;
        assert_eq!(in_size, expect,
            "v3 size arithmetic mismatch ({} vs {}) — layout assumption broken", in_size, expect);
        let mut src = std::fs::File::open(&a[1]).expect("reopen src");
        let mut w = std::io::BufWriter::with_capacity(16 << 20,
            std::fs::File::create(&a[3]).expect("create v5"));
        let mut buf = vec![0u8; 8 << 20];
        let mut remaining = in_size;
        while remaining > 0 {
            let take = remaining.min(buf.len() as u64) as usize;
            src.read_exact(&mut buf[..take]).expect("copy body");
            w.write_all(&buf[..take]).expect("write body");
            remaining -= take as u64;
        }
        w.flush().expect("flush body");
    }
    {
        // patch version byte (offset 4) to 5, then append the v5 trailer:
        // per-layer q_len u64 + q bytes, then the trailing scale f32
        // (float_hnsw save_v5 layout exactly).
        let mut f = std::fs::OpenOptions::new().write(true).open(&a[3]).expect("open v5 for patch");
        f.seek(SeekFrom::Start(4)).expect("seek version");
        f.write_all(&[5u8]).expect("patch version 5");
        f.seek(SeekFrom::End(0)).expect("seek end");
        let mut w = std::io::BufWriter::with_capacity(16 << 20, &f);
        w.write_all(&(e_total as u64).to_le_bytes()).expect("q_len");
        w.write_all(&qbytes).expect("q bytes");
        w.write_all(&scale.to_le_bytes()).expect("scale");
        w.flush().expect("flush trailer");
    }
    let size = std::fs::metadata(&a[3]).map(|m| m.len()).unwrap_or(0);
    eprintln!("[edgebytes] wrote {} ({} B = v3 {} B + trailer {} B) [{:.1}s]",
        a[3], size, std::fs::metadata(&a[1]).map(|m| m.len()).unwrap_or(0),
        8 + e_total + 4, t0.elapsed().as_secs_f64());

    // ---- stage 5: INDEPENDENT re-read verification (loud, all must pass) ----
    let keys_in = canonical_keys(n, &g.off, &g.edges);
    let fnv_in = fnv_sorted_pairs(&keys_in);
    eprintln!("[edgebytes] edge-multiset fnv (in-memory v3): {:016x} E={}", fnv_in, keys_in.len());
    let (edges2, off2, q2, scale2) = {
        let mut f = std::fs::File::open(&a[3]).expect("reopen v5");
        let mut b8 = [0u8; 8];
        let mut b4 = [0u8; 4];
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, b"YPFL");
        let mut vb = [0u8; 1];
        f.read_exact(&mut vb).unwrap();
        assert_eq!(vb[0], 5, "output version != 5");
        let mut rd8 = |f: &mut std::fs::File| -> u64 {
            f.read_exact(&mut b8).unwrap(); u64::from_le_bytes(b8)
        };
        let dim = rd8(&mut f); let m = rd8(&mut f); let efc = rd8(&mut f); let efs = rd8(&mut f);
        let nl = rd8(&mut f); let ep = rd8(&mut f); let nn = rd8(&mut f);
        let arena_len = rd8(&mut f);
        assert_eq!((dim, m, efc, efs, nl, ep, nn, arena_len),
                   (g.dim, g.m, g.efc, g.efs, 1u64, g.ep, g.n, g.arena_len),
                   "v5 header fields differ from v3 input");
        f.seek(SeekFrom::Current((arena_len * 4) as i64)).unwrap();
        let mut ids2 = Vec::with_capacity(nn as usize);
        for _ in 0..nn {
            ids2.push(rd8(&mut f));
            let _ = rd8(&mut f);
        }
        assert_eq!(ids2, g.ids, "v5 node ids differ from v3 input");
        let e2 = rd8(&mut f) as usize;
        assert_eq!(e2, e_total, "v5 E differs");
        let mut edges2 = Vec::with_capacity(e2);
        let mut dists2 = Vec::with_capacity(e2);
        for _ in 0..e2 {
            f.read_exact(&mut b4).unwrap(); edges2.push(u32::from_le_bytes(b4));
            f.read_exact(&mut b4).unwrap(); dists2.push(f32::from_le_bytes(b4));
        }
        let mut off2 = Vec::with_capacity(nn as usize + 1);
        for _ in 0..nn + 1 {
            f.read_exact(&mut b4).unwrap(); off2.push(u32::from_le_bytes(b4));
        }
        assert_eq!(edges2, g.edges, "v5 edge list differs (order matters)");
        assert_eq!(dists2, g.dists, "v5 cached dists differ");
        assert_eq!(off2, g.off, "v5 off table differs");
        let q_len = rd8(&mut f) as usize;
        assert_eq!(q_len, e_total, "v5 trailer q_len != E");
        let mut q2 = vec![0u8; q_len];
        f.read_exact(&mut q2).unwrap();
        f.read_exact(&mut b4).unwrap();
        let scale2 = f32::from_le_bytes(b4);
        assert_eq!(scale2.to_bits(), scale.to_bits(), "v5 trailer scale differs");
        let mut extra = [0u8; 1];
        assert_eq!(f.read(&mut extra).unwrap(), 0, "v5 has trailing garbage");
        (edges2, off2, q2, scale2)
    };
    eprintln!("[edgebytes] re-read PASS: header/ids/edges/cached-dists/off/trailer byte-identical to v3 input [{:.1}s]",
        t0.elapsed().as_secs_f64());

    // (b) edge-multiset FNV on the ON-DISK v5 vs in-memory v3
    let keys_out = canonical_keys(n, &off2, &edges2);
    let fnv_out = fnv_sorted_pairs(&keys_out);
    eprintln!("[edgebytes] edge-multiset fnv (on-disk v5): {:016x} E={}", fnv_out, keys_out.len());
    if fnv_out != fnv_in {
        eprintln!("=== RQ2_EDGEBYTES HARD FAIL: edge multiset changed on disk ===");
        std::process::exit(1);
    }

    // (c) decode guarantee on the WRITTEN bytes: all E vs stored exact dists
    //     (full coverage), plus a 1/16 payload-RECOMPUTED sample (catches any
    //     storage-stage corruption of the exact dists themselves).
    let mut viol2 = 0usize;
    let mut max_err2 = 0f32;
    let mut sample_bad = 0usize;
    for u in 0..n {
        let row_u = g.ids[u] as usize;
        for ei in off2[u] as usize..off2[u + 1] as usize {
            if off2[u] as usize % 16 == 0 && (ei - off2[u] as usize) % 16 == 0 {
                let dv2 = l2sq(&payload, row_u, g.ids[edges2[ei] as usize] as usize, d);
                if dv2.to_bits() != exact[ei].to_bits() { sample_bad += 1; }
            }
            let ub = q2[ei] as f32 * scale2 + scale2;
            if ub < exact[ei] { viol2 += 1; }
            let err = exact[ei] - q2[ei] as f32 * scale2;
            if err > max_err2 { max_err2 = err; }
        }
    }
    eprintln!("[edgebytes] on-disk decode: guarantee violations={}/{} (MUST be 0) max_err={:.3e} recompute-sample mismatches={} (MUST be 0)",
        viol2, e_total, max_err2, sample_bad);
    if viol2 > 0 || sample_bad > 0 {
        eprintln!("=== RQ2_EDGEBYTES HARD FAIL: on-disk bytes fail verification ===");
        std::process::exit(1);
    }

    println!("=== RQ2_EDGEBYTES DONE: n={} E={} scale={:.8} max_d={:.6} fnv={:016x} integrity PASS [{:.1}s] ===",
        n, e_total, scale, max_d, fnv_in, t0.elapsed().as_secs_f64());
}
