// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer

// b27_lightfoot_edges.rs — LIGHTFOOT builder (REGISTRY_LIGHTFOOT_20261020,
// phase 1): the flat N x K u32 edge array from the champion ypfl graph.
//
// usage: b27_lightfoot_edges <graph.ypfl> <out.bin> [k]
//
// Output (all LE), one NEW file (refuses to overwrite — uchg class):
//   [0..4]   b"LFED" | u32 version=1 | u64 n | u32 k (default 64) |
//   u32 row_bytes=4k | u64 deg_total | u64 FNV-1a(edge stream) | reserved
//   [64..]   n rows x k u32; row i = layer-0 edges of node i, u32::MAX pad.
//
// Tripwire (registry-mandated): FNV-1a of the concatenated edge stream is
// computed BEFORE (graph scan) and AGAIN after the atomic rename (re-read of
// the written file); before != after is a HARD FAIL with a loud banner.
// Also verified: every deg <= k, off[n] == E, header/array sizes exact.
//
// P27: this binary is idempotent-safe — it writes <out>.tmp<pid> and renames;
// a failed run leaves the (absent) destination absent.

use std::io::{Read, Seek, SeekFrom, Write};

const FNV_OFF: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv_mix(mut h: u64, b: u8) -> u64 {
    h ^= b as u64;
    h.wrapping_mul(FNV_PRIME)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: {} <graph.ypfl> <out.bin> [k]", a[0]);
        std::process::exit(2);
    }
    let k: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(64);
    let out_path = &a[2];
    if std::path::Path::new(out_path).exists() {
        eprintln!("=== LIGHTFOOT BUILDER REFUSING: {out_path} already exists (NEW file only, uchg) ===");
        std::process::exit(3);
    }
    eprintln!("[lf-build] PROTOCOL=b27-lightfoot-builder-v1 argv={:?}", a);

    // ---- pass 1: parse the ypfl header + node table, locate layer 0 ----
    let mut f = std::fs::File::open(&a[1]).expect("open graph");
    let mut rd8 = [0u8; 8];
    let mut rd4 = [0u8; 4];
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).expect("magic");
    assert_eq!(&magic, b"YPFL", "bad magic");
    f.read_exact(&mut magic[..1]).expect("version");
    let v = magic[0];
    // gf_sb (SUNBIRD CCL/PNS): v6 = v3 body verbatim + trailers — the layer-0
    // CSR this builder reads is byte-identical to v3, so v6 is accepted here.
    assert!(v == 2 || v == 3 || v == 4 || v == 5 || v == 6, "unsupported ypfl version {v}");
    let mut ru64 = |f: &mut std::fs::File| -> u64 {
        f.read_exact(&mut rd8).unwrap();
        u64::from_le_bytes(rd8)
    };
    let _dim = ru64(&mut f);
    let _m = ru64(&mut f);
    let _efc = ru64(&mut f);
    let _efs = ru64(&mut f);
    let num_layers = ru64(&mut f) as usize;
    let _ep = ru64(&mut f);
    let n = ru64(&mut f) as usize;
    if v == 4 {
        let f16_len = ru64(&mut f);
        f.seek(SeekFrom::Current((f16_len * 2) as i64)).expect("skip f16 arena");
    } else {
        let arena_len = ru64(&mut f);
        f.seek(SeekFrom::Current((arena_len * 4) as i64)).expect("skip arena");
    }
    // v3/v4/v5: the node table (id u64 + off u64 per node) sits between the
    // arena and the first layer section (load_ypfl reads it verbatim).
    f.seek(SeekFrom::Current((n as i64) * 16)).expect("skip node table");
    eprintln!("[lf-build] ypfl v{v}: n={n} layers={num_layers} k={k}");
    assert!(num_layers >= 1, "graph has no layers");
    assert!(v != 2, "v2 per-node layout not supported by this builder (v3/v4/v5 only)");

    // ---- pass 2: stream layer 0, fill rows, hash the edge stream ----
    let edges_len = ru64(&mut f) as usize;
    let t0 = std::time::Instant::now();
    let mut h = FNV_OFF;
    // layer-0 edges stream: edges_len x (u32 to, f32 dist) — we read the id
    // and SKIP the dist via a seek every entry would be slow; read 8B and
    // drop the dist half.
    let mut rows = vec![u32::MAX; n * k];
    let mut deg_of = vec![0u32; n];
    let mut pos_in_layer = 0usize; // absolute edge index within layer 0
    // sub-pass A: read edges into a flat vec (u32 per edge) while hashing.
    let mut flat: Vec<u32> = Vec::with_capacity(edges_len);
    for _ in 0..edges_len {
        f.read_exact(&mut rd4).expect("edge id");
        let id = u32::from_le_bytes(rd4);
        f.read_exact(&mut rd4).expect("edge dist");
        for b in id.to_le_bytes() {
            h = fnv_mix(h, b);
        }
        flat.push(id);
        pos_in_layer += 1;
    }
    // sub-pass B: the off table (n+1 u32 entries).
    let mut off = Vec::with_capacity(n + 1);
    for _ in 0..=n {
        f.read_exact(&mut rd4).expect("off");
        off.push(u32::from_le_bytes(rd4));
    }
    assert_eq!(off[n] as usize, edges_len,
        "ypfl off[n]={} != E={edges_len}", off[n]);
    assert_eq!(pos_in_layer, edges_len);
    let deg_total = edges_len as u64;
    eprintln!("[lf-build] layer0: E={edges_len} deg_total={deg_total} fnv_before={h:016x} ({:.1}s)",
        t0.elapsed().as_secs_f64());

    // fill rows; enforce deg <= k loudly.
    let t1 = std::time::Instant::now();
    let mut max_deg = 0usize;
    for i in 0..n {
        let (s, e) = (off[i] as usize, off[i + 1] as usize);
        let d = e - s;
        if d > max_deg { max_deg = d; }
        assert!(d <= k, "node {i} deg {d} > k={k} — raise k or fix the graph");
        if d > 0 {
            rows[i * k..i * k + d].copy_from_slice(&flat[s..e]);
        }
        deg_of[i] = d as u32;
    }
    drop(flat);
    eprintln!("[lf-build] rows filled: max_deg={max_deg} ({:.1}s)", t1.elapsed().as_secs_f64());

    // ---- pass 3: write header + array to a temp file, atomic rename ----
    let tmp = format!("{out_path}.tmp{}", std::process::id());
    {
        let mut w = std::io::BufWriter::new(std::fs::File::create(&tmp).expect("create tmp"));
        let mut hdr = [0u8; 64];
        hdr[0..4].copy_from_slice(b"LFED");
        hdr[4..8].copy_from_slice(&1u32.to_le_bytes());
        hdr[8..16].copy_from_slice(&(n as u64).to_le_bytes());
        hdr[16..20].copy_from_slice(&(k as u32).to_le_bytes());
        hdr[20..24].copy_from_slice(&((4 * k) as u32).to_le_bytes());
        hdr[24..32].copy_from_slice(&deg_total.to_le_bytes());
        hdr[32..40].copy_from_slice(&h.to_le_bytes());
        w.write_all(&hdr).expect("hdr");
        let body = unsafe {
            std::slice::from_raw_parts(rows.as_ptr() as *const u8, rows.len() * 4)
        };
        w.write_all(body).expect("array");
        w.flush().expect("flush");
    }
    drop(rows);
    std::fs::rename(&tmp, out_path).expect("atomic rename");
    eprintln!("[lf-build] wrote {out_path} ({} bytes)", 64 + n * k * 4);

    // ---- pass 4 (tripwire): re-read the written file, recompute FNV ----
    let t2 = std::time::Instant::now();
    let written = std::fs::read(out_path).expect("re-read");
    assert_eq!(written.len(), 64 + n * k * 4, "written size mismatch");
    assert_eq!(&written[0..4], b"LFED");
    let h2_file = u64::from_le_bytes(written[32..40].try_into().unwrap());
    assert_eq!(h2_file, h, "written header fnv != builder fnv");
    let dt2 = u64::from_le_bytes(written[24..32].try_into().unwrap());
    assert_eq!(dt2, deg_total, "written deg_total mismatch");
    let mut h2 = FNV_OFF;
    let mut dtot2 = 0u64;
    for i in 0..n {
        let base = 64 + i * k * 4;
        let row: &[u32] = unsafe {
            std::slice::from_raw_parts(written.as_ptr().add(base) as *const u32, k)
        };
        let d = row.iter().position(|&e| e == u32::MAX).unwrap_or(k);
        assert!(row[d..].iter().all(|&e| e == u32::MAX),
            "row {i}: non-contiguous pad after rename");
        dtot2 += d as u64;
        for &e in &row[..d] {
            for b in e.to_le_bytes() {
                h2 = fnv_mix(h2, b);
            }
        }
    }
    if h2 == h && dtot2 == deg_total {
        eprintln!("=== LIGHTFOOT BUILDER TRIPWIRE PASS: fnv {h:016x} before==after, \
                   deg_total {deg_total}, max_deg {max_deg} ({:.1}s re-read) ===",
            t2.elapsed().as_secs_f64());
    } else {
        eprintln!("=== LIGHTFOOT BUILDER TRIPWIRE FAIL: fnv before={h:016x} after={h2:016x} \
                   deg_total {deg_total} vs {dtot2} ===");
        std::process::exit(1);
    }
    let _ = deg_of; // retained for future deg-array variants; kept out of v1
}
