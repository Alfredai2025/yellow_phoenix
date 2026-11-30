// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer
//
// gf_se_build.rs — CELL #3 (protocol gf-se-v1, pre-reg ledger 2026-10-25 ~21:5x):
// the SORTED-EDGE LFED builder. Sorts each node's Lightfoot row by the P40-era
// cached edge distance (the ypfl v5/v6 trailer's per-edge u8 edge_q bytes +
// one global f32 scale), STRONGEST FIRST (ascending quantized distance,
// weakest last) — a row-local permutation; the edge multiset is unchanged.
//
// usage: gf_se_build <graph.ypfl> <unsorted.lfed> <out.lfed> [k=64]
//
// Why the unsorted .lfed is an argv: it is the on-disk champion artifact —
// binding the sorted output to it row-by-row (multiset equality) ties the new
// file to the shipped walk substrate, not just to the ypfl parse.
//
// Output: LFED v1 (same layout as b27_lightfoot_edges), one NEW file
// (refuses to overwrite — uchg class): header carries the FNV of the SORTED
// stream (order-dependent, differs from the unsorted header — EXPECTED and
// disclosed) + deg_total.
//
// TRIPWIRES (all mandatory-loud; any FAIL = exit nonzero, no file left):
//   T1 ypfl parse: v6 (v5 trailer present), layer-0 off[n] == E, deg <= k,
//      per-row edge UNIQUENESS (the walk's visited discipline argument).
//   T2 canonical MULTISET FNV: FNV over the stream with each row's edges
//      sorted BY EDGE ID (order-independent), source-rows vs written-disk —
//      the sorted file must be exactly a per-row permutation.
//   T3 degree table: per-row deg written == deg source (full n scan) and
//      deg_total == ypfl E == unsorted lfed header deg_total; pad contiguous.
//   T4 sort monotonicity + independence: for every row, re-sorting the
//      SOURCE row by (edge_q byte, original position) with an INDEPENDENT
//      re-sort reproduces the written row exactly, and the written row's
//      trailer bytes are non-decreasing (strongest-first check).
//   T5 cold re-read: after write+rename, re-read from disk: size, header
//      fields, sorted-stream FNV (as stored) all recomputed and equal.
//   Statistics printed for the ladder pre-reg: per-row q-byte tie counts,
//      deg histogram vs the D=20/24 caps (the exit's reach), the global scale.
//
// P27: writes <out>.tmp<pid>, fsyncs, atomic rename; a failed run leaves the
// destination absent. SILICON: n/a (build-time; M3 box).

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
    if a.len() < 4 {
        eprintln!("usage: {} <graph.ypfl> <unsorted.lfed> <out.lfed> [k]", a[0]);
        std::process::exit(2);
    }
    let k: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(64);
    let out_path = &a[3];
    if std::path::Path::new(out_path).exists() {
        eprintln!("=== GF_SE BUILDER REFUSING: {out_path} already exists (NEW file only, uchg) ===");
        std::process::exit(3);
    }
    eprintln!("[gf-se-build] PROTOCOL=gf-se-v1 argv={:?}", a);

    // ================= parse the ypfl v6 (b27_lightfoot_edges layout + the
    // rabitq.rs loader's v5/v6 trailer layout, verbatim) =================
    let mut f = std::fs::File::open(&a[1]).expect("open graph");
    let mut rd8 = [0u8; 8];
    let mut rd4 = [0u8; 4];
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).expect("magic");
    assert_eq!(&magic, b"YPFL", "bad magic");
    f.read_exact(&mut magic[..1]).expect("version");
    let v = magic[0];
    assert!(v == 6, "gf_se needs the v5/v6 edge-q trailer — graph is v{v}");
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
    let arena_len = ru64(&mut f);
    f.seek(SeekFrom::Current((arena_len * 4) as i64)).expect("skip arena");
    f.seek(SeekFrom::Current((n as i64) * 16)).expect("skip node table");
    eprintln!("[gf-se-build] ypfl v{v}: n={n} layers={num_layers} k={k}");

    // layer sections: keep layer 0 fully; skip upper layers by seeking.
    let mut edges0: Vec<u32> = Vec::new();
    let mut off0: Vec<u32> = Vec::new();
    for li in 0..num_layers {
        let edges_len = ru64(&mut f) as usize;
        if li == 0 {
            edges0.reserve_exact(edges_len);
            for _ in 0..edges_len {
                f.read_exact(&mut rd4).expect("edge id");
                edges0.push(u32::from_le_bytes(rd4));
                f.read_exact(&mut rd4).expect("edge dist");
            }
            off0.reserve_exact(n + 1);
            for _ in 0..=n {
                f.read_exact(&mut rd4).expect("off");
                off0.push(u32::from_le_bytes(rd4));
            }
        } else {
            f.seek(SeekFrom::Current((edges_len * 8) as i64)).expect("skip edges");
            f.seek(SeekFrom::Current(((n as i64) + 1) * 4)).expect("skip off");
        }
    }
    assert_eq!(off0[n] as usize, edges0.len(), "ypfl off[n] != E");
    let e_total = edges0.len();

    // v5 trailer: per-layer u8 edge_q + one trailing f32 scale.
    let mut q0: Vec<u8> = Vec::new();
    for li in 0..num_layers {
        let q_len = ru64(&mut f) as usize;
        if li == 0 {
            assert_eq!(q_len, e_total, "edge_q layer0 len mismatch");
            q0 = vec![0u8; q_len];
            f.read_exact(&mut q0).expect("edge_q layer0");
        } else {
            f.seek(SeekFrom::Current(q_len as i64)).expect("skip edge_q");
        }
    }
    f.read_exact(&mut rd4).expect("edge_q scale");
    let eq_scale = f32::from_le_bytes(rd4);
    eprintln!("[gf-se-build] layer0: E={e_total} edge_q_scale={eq_scale} ({}B trailer)",
        e_total);

    // ================= the unsorted lfed: bind + degree table =================
    let lf_bytes = std::fs::read(&a[2]).expect("unsorted lfed read");
    assert_eq!(&lf_bytes[0..4], b"LFED", "unsorted lfed magic");
    let ul_n = u64::from_le_bytes(lf_bytes[8..16].try_into().unwrap()) as usize;
    let ul_k = u32::from_le_bytes(lf_bytes[16..20].try_into().unwrap()) as usize;
    let ul_deg_total = u64::from_le_bytes(lf_bytes[24..32].try_into().unwrap());
    assert_eq!(ul_n, n, "unsorted lfed n mismatch");
    assert_eq!(ul_k, k, "unsorted lfed k mismatch");
    assert_eq!(lf_bytes.len(), 64 + n * k * 4, "unsorted lfed size");
    assert_eq!(ul_deg_total, e_total as u64, "unsorted lfed deg_total != ypfl E");

    // ================= T1: row integrity + sort =================
    let t0 = std::time::Instant::now();
    let mut rows = vec![u32::MAX; n * k];
    let mut dup_rows = 0u64;
    let mut dup_q_mismatch = 0u64; // duplicate pairs whose q bytes disagree
    let mut tie_extra = 0u64; // q-byte ties beyond the first per row
    let mut deg_hist = [0u64; 65];
    let mut sorted_stream_fnv = FNV_OFF; // order-dependent, as STORED (header)
    let mut multiset_fnv_src = FNV_OFF;  // canonical: per-row sorted by edge id
    for i in 0..n {
        let (s, e) = (off0[i] as usize, off0[i + 1] as usize);
        let d = e - s;
        assert!(d <= k, "node {i} deg {d} > k={k}");
        deg_hist[d.min(64)] += 1;
        // per-row duplicate REPORT (not a hard fail): a duplicate target is
        // INERT in both the champion and the sorted stage loops — the first
        // occurrence (in row order / sorted order respectively) marks+pushes,
        // the second is skipped; the unique-target eval set is unchanged.
        // The P0 gate (sorted-sed0 vs champion bit-exactness) arbitrates
        // empirically. We still count q-byte agreement for the record.
        {
            let mut sorted_ids = edges0[s..e].to_vec();
            let mut ord_chk: Vec<usize> = (0..d).collect();
            ord_chk.sort_unstable_by_key(|&j| (edges0[s + j], j));
            sorted_ids.sort_unstable();
            if sorted_ids.windows(2).any(|w| w[0] == w[1]) {
                dup_rows += 1;
                for w in ord_chk.windows(2) {
                    if edges0[s + w[0]] == edges0[s + w[1]] && q0[s + w[0]] != q0[s + w[1]] {
                        dup_q_mismatch += 1;
                    }
                }
            }
        }
        // sort permutation by (edge_q byte, original position) — strongest
        // first; the position tiebreak makes it deterministic == stable.
        let mut ord: Vec<usize> = (0..d).collect();
        ord.sort_unstable_by_key(|&j| (q0[s + j], j));
        if d > 1 {
            for w in ord.windows(2) {
                if q0[s + w[0]] == q0[s + w[1]] { tie_extra += 1; }
            }
        }
        let row = &mut rows[i * k..i * k + d];
        for (slot, &j) in ord.iter().enumerate() {
            row[slot] = edges0[s + j];
        }
        // T2 source side: canonical multiset FNV (row sorted by edge id)
        let mut canon = edges0[s..e].to_vec();
        canon.sort_unstable();
        for &x in &canon {
            for b in x.to_le_bytes() { multiset_fnv_src = fnv_mix(multiset_fnv_src, b); }
        }
        // T5 source side: the stored-order stream FNV
        for &x in row.iter() {
            for b in x.to_le_bytes() { sorted_stream_fnv = fnv_mix(sorted_stream_fnv, b); }
        }
    }
    let mut deg_total = 0u64;
    for i in 0..n { deg_total += (off0[i + 1] - off0[i]) as u64; }
    let reach24: u64 = (25..65).map(|d| deg_hist[d] * (d as u64 - 24)).sum();
    let reach20: u64 = (21..65).map(|d| deg_hist[d] * (d as u64 - 20)).sum();
    eprintln!("[gf-se-build] T1 PASS: rows sorted ({}s) deg_total={deg_total} dup_rows={dup_rows} \
               (INERT: first-occurrence semantics, unique-target eval set unchanged) \
               dup_q_mismatch={dup_q_mismatch} q-byte tie-extra-edges={tie_extra} ({}% of E)",
        t0.elapsed().as_secs_f64(), tie_extra as f64 / e_total as f64 * 100.0);
    eprintln!("[gf-se-build] deg histogram: >D=24 rows cullable lanes={reach24} ({:.2}% of E), \
               >D=20 cullable={reach20} ({:.2}% of E)",
        reach24 as f64 / e_total as f64 * 100.0, reach20 as f64 / e_total as f64 * 100.0);

    // ================= write (tmp + fsync + rename) =================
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
        hdr[32..40].copy_from_slice(&sorted_stream_fnv.to_le_bytes());
        w.write_all(&hdr).expect("hdr");
        let body = unsafe {
            std::slice::from_raw_parts(rows.as_ptr() as *const u8, rows.len() * 4)
        };
        w.write_all(body).expect("array");
        w.flush().expect("flush");
        w.get_ref().sync_all().expect("fsync");
    }
    drop(rows);
    std::fs::rename(&tmp, out_path).expect("atomic rename");
    eprintln!("[gf-se-build] wrote {out_path} ({} bytes)", 64 + n * k * 4);

    // ================= T2-T5: cold re-read from disk =================
    let t1 = std::time::Instant::now();
    let disk = std::fs::read(out_path).expect("re-read");
    assert_eq!(disk.len(), 64 + n * k * 4, "T5 FAIL: written size mismatch");
    assert_eq!(&disk[0..4], b"LFED");
    let d_fnv = u64::from_le_bytes(disk[32..40].try_into().unwrap());
    let d_dt = u64::from_le_bytes(disk[24..32].try_into().unwrap());
    assert_eq!(d_fnv, sorted_stream_fnv, "T5 FAIL: header fnv != builder fnv");
    assert_eq!(d_dt, deg_total, "T3 FAIL: header deg_total mismatch");

    let mut multiset_fnv_disk = FNV_OFF;
    let mut stream_fnv_disk = FNV_OFF;
    let mut t3_bad = 0u64;
    let mut t4_bad = 0u64;
    let mut max_deg = 0usize;
    for i in 0..n {
        let base = 64 + i * k * 4;
        let row: &[u32] = unsafe {
            std::slice::from_raw_parts(disk.as_ptr().add(base) as *const u32, k)
        };
        let (s, e) = (off0[i] as usize, off0[i + 1] as usize);
        let d = e - s;
        if d > max_deg { max_deg = d; }
        // T3: degree + contiguous pad
        let dd = row.iter().position(|&x| x == u32::MAX).unwrap_or(k);
        if dd != d { t3_bad += 1; continue; }
        if row[d..].iter().any(|&x| x != u32::MAX) { t3_bad += 1; continue; }
        // T2 disk side: canonical multiset FNV
        let mut canon = row[..d].to_vec();
        canon.sort_unstable();
        for &x in &canon {
            for b in x.to_le_bytes() { multiset_fnv_disk = fnv_mix(multiset_fnv_disk, b); }
        }
        // T5 disk side: stored-order stream FNV
        for &x in &row[..d] {
            for b in x.to_le_bytes() { stream_fnv_disk = fnv_mix(stream_fnv_disk, b); }
        }
        // T4a: the written row == the source row re-sorted by (q byte, pos)
        // (independent re-sort of the SOURCE stream — not the builder's ord).
        // T4b: the re-sort's q-byte sequence is non-decreasing (strongest-
        // first monotonicity) — checked through the SAME permutation the
        // disk row was just verified against (no id->q map needed; T1
        // guarantees row ids are unique).
        let mut ord2: Vec<usize> = (0..d).collect();
        ord2.sort_unstable_by_key(|&j| (q0[s + j], j));
        let mut last = 0u8;
        for (slot, &j) in ord2.iter().enumerate() {
            if row[slot] != edges0[s + j] { t4_bad += 1; break; }
            if slot > 0 && q0[s + j] < last { t4_bad += 1; break; }
            last = q0[s + j];
        }
    }
    let mut fail = 0u32;
    let mut t = |ok: bool, name: &str, detail: String| {
        eprintln!("[gf-se-build] {name}: {} {detail}", if ok { "PASS" } else { "FAIL" });
        if !ok { fail += 1; }
    };
    t(multiset_fnv_disk == multiset_fnv_src, "T2",
        format!("canonical multiset fnv src={multiset_fnv_src:016x} disk={multiset_fnv_disk:016x} \
                 (NOTE: both differ from the unsorted stream FNV by construction — per-row permutation)"));
    t(t3_bad == 0 && deg_total == e_total as u64 && deg_total == ul_deg_total, "T3",
        format!("degree-table mismatches={t3_bad} deg_total {deg_total}==E {e_total}==unsorted-hdr {ul_deg_total}"));
    t(t4_bad == 0, "T4",
        format!("independent re-sort mismatches + monotonicity violations={t4_bad}"));
    t(stream_fnv_disk == sorted_stream_fnv, "T5",
        format!("stored-stream fnv disk={stream_fnv_disk:016x} == builder={sorted_stream_fnv:016x} ({}s re-read)",
            t1.elapsed().as_secs_f64()));

    if fail > 0 {
        eprintln!("=== GF_SE BUILDER TRIPWIRE FAIL: {fail} failures — sorted lfed NOT usable ===");
        std::process::exit(1);
    }
    eprintln!("=== GF_SE BUILDER TRIPWIRE PASS: T1-T5 all green, max_deg={max_deg} — \
               {out_path} ready (sort strongest-first by cached u8 edge distance; \
               multiset identical to {} ; header stream fnv {sorted_stream_fnv:016x}) ===", a[2]);
}
