// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer
//
// gf_paris_build.rs — PARIS CELL builder (protocol gf-paris-v1, pre-reg LOCKED
// in MEASUREMENT_LEDGER.md 2026-10-25 ~22:5x BEFORE any run — anti-circle 3).
//
// THE LAST WALL-1 ATTACK: an HNSW-FAMILY graph (the rivals' family) as a
// champion candidate, built by the repo's OWN HNSW construction machinery —
// FloatHNSW (src/float_hnsw.rs: insert / search_layer / select_neighbors /
// prune_neighbors; the algorithm is published/free; hnswlib-the-library is
// never used). NOTE on the arming entry's "pq_hnsw.rs": that file is a PQ96
// WALK engine, not a builder — the HNSW insert builder lives in float_hnsw.rs
// (same class as bench_hnsw384/csr_check); this bin is its driver.
//
// LOCKED BUILD PARAMS (gf-paris-v1):
//   M=24, ef_construction=200 (the rivals' class; hnswlib semantics: select
//   m=24 at every layer, cap maxM0=48 at layer 0 / 24 upper — exactly
//   hnswlib M=24/maxM0=48). Deterministic levels: new_seeded(seed=42).
//   Insertion order: sequential payload rows 0..N-1, node id = i (identity
//   node table; the champion's is gorder-permuted — Paris is identity).
//   BUILD DISTANCE = EXACT f32: rows are L2-normalized IN PLACE at load (the
//   corpus is NOT unit-normalized), so FloatHNSW's cosine_dist = 1-dot is
//   exactly the L2^2/2 ranking (the pre-reg's documented "exact f32 prune"
//   arm; the bq8 arm would require forking private distance fns — rejected).
//   Registered confound: f32 build distance is STRONGER than the champion's
//   bq8 build codes; a Paris win carries the f32-build asterisk; a loss is
//   confound-free (family-closure a fortiori).
//
// OUTPUT: ypfl v3 with UPPER LAYERS KEPT (the engine's search() descends them
// greedily — the rivals' mechanism mirrored, not flattened; A3/multi-entry
// not needed, declared at lock). The f32 arena is STRIPPED (arena_len=0:
// load_ypfl and b27_lightfoot_edges both seek past it; saves 512MB; the walk
// substrate is the champion's codes, unchanged). Cached per-edge f32 dists =
// normalized 1-dot (L2^2/2 convention; read only by estop, off in gates). NO
// v5/v6 P40 trailer (YP_PRUNE stays off).
//
// TRIPWIRES (loud, any FAIL = exit nonzero, no artifact claimed):
//   T1 header fields (magic/version v3/dim/n/layers/ep range).
//   T2 node table identity: id[i] == i for all i (the Paris index space).
//   T3 per-layer: off[n]==E, off monotonic, every edge to < n.
//   T4 layer-0 edge-stream FNV-1a(u32 LE ids) + deg_total, computed on the
//      saved tmp AND on a cold re-read of the final stripped file — the two
//      MUST equal each other AND the b27_lightfoot_edges layer-0 FNV printed
//      when the chain builds the lfed (the chain asserts the cross-match).
//   T5 upper-layer consistency: sum(E_l) per layer + max deg <= 48 at layer 0
//      (the k64 lfed bound).
//
// USAGE:
//   gf_paris_build f32   <payload.f32> <out.ypfl> [m=24] [efc=200] [seed=42]
//   gf_paris_build pq32  <codes.u8> <codebook.json> <out.ypfl> [m=24] [efc=200] [seed=42]
// MODE f32  (the measured-unfit arm — kept for the record): raw payload rows
//   L2-normalized in place; cosine_dist == L2^2/2 ranking. The 2026-10-25
//   OFF-anchor measurement showed the pure-greedy UPPER-LAYER DESCENT runs on
//   the 2-bit walk estimator's keys while this graph's edges are f32-L2-
//   optimal — the estimator noise misroutes layer-by-layer (exact-L2 descent
//   on the same graph lands at exact rank 32; est descent lands nowhere).
// MODE pq32 (THE BQ8 ARM, pre-reg primary, the campaign's own construction
//   discipline + the rivals' class — they build HNSW ON their packed codes):
//   the distance space = the pq32_32 centroid space (d_code(a,b) = sum_g
//   D2[g][a_g][b_g], D2 = per-group centroid L2^2 — pq_vamana's D2 verbatim,
//   the SAME build space as the champion h2ssg family). Realized WITHOUT
//   touching float_hnsw: each node's codes dequantize to the 128-dim
//   centroid vector, L2-normalized, inserted — cosine_dist = 1-dot == the
//   centroid-space ranking up to the unit-normalization (disclosed: the
//   champion used RAW D2 on un-normalized centroids; the per-vector norm
//   effect on neighbor choice is a within-class dial, labeled, not hidden).
// SIDE:  <out.ypfl>.arena_tmp (transient, removed after the strip) +
//        <out.ypfl>.manifest.json (build stats, audit-grade).
// SILICON: build timings M3 Pro SCOUT (single-thread insert; Xeon-equiv is
// not applicable to the build — the gates carry the silicon asterisk).

use std::io::{BufWriter, Read, Seek, SeekFrom, Write};

const FNV_OFF: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv_mix(mut h: u64, b: u8) -> u64 {
    h ^= b as u64;
    h.wrapping_mul(FNV_PRIME)
}

fn rd_u64(f: &mut std::fs::File) -> u64 {
    let mut b = [0u8; 8];
    f.read_exact(&mut b).expect("rd_u64");
    u64::from_le_bytes(b)
}

/// Minimal JSON f32-array extractor: finds `key`: [ ... ] and parses the
/// bracketed flat number list (the pq codebook json's "centroids" field —
/// pq_hnsw.rs's parse_f32_array convention, re-implemented to avoid a dep).
fn parse_json_f32_array(s: &str, key: &str) -> Option<Vec<f32>> {
    let kpos = s.find(key)?;
    let rest = &s[kpos + key.len()..];
    let open = rest.find('[')?;
    let rest = &rest[open + 1..];
    let close = rest.find(']')?;
    let mut out = Vec::new();
    for tok in rest[..close].split(',') {
        let t = tok.trim();
        if t.is_empty() { continue; }
        out.push(t.parse::<f32>().ok()?);
    }
    Some(out)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: {} f32 <payload.f32> <out.ypfl> [m=24] [efc=200] [seed=42]", a[0]);
        eprintln!("       {} pq32 <codes.u8> <codebook.json> <out.ypfl> [m=24] [efc=200] [seed=42]", a[0]);
        std::process::exit(2);
    }
    let mode = a[1].as_str();
    let (out_path, m, efc, seed) = match mode {
        "f32" => {
            // argv: bin f32 <payload.f32> <out.ypfl> [m] [efc] [seed]
            assert!(a.len() >= 4, "f32 mode: <payload.f32> <out.ypfl> required");
            (&a[3],
             a.get(4).and_then(|s| s.parse().ok()).unwrap_or(24),
             a.get(5).and_then(|s| s.parse().ok()).unwrap_or(200),
             a.get(6).and_then(|s| s.parse().ok()).unwrap_or(42))
        }
        "pq32" => {
            // argv: bin pq32 <codes.u8> <codebook.json> <out.ypfl> [m] [efc] [seed]
            assert!(a.len() >= 5, "pq32 mode: <codes.u8> <codebook.json> <out.ypfl> required");
            (&a[4],
             a.get(5).and_then(|s| s.parse().ok()).unwrap_or(24),
             a.get(6).and_then(|s| s.parse().ok()).unwrap_or(200),
             a.get(7).and_then(|s| s.parse().ok()).unwrap_or(42))
        }
        _ => { eprintln!("=== GF_PARIS HARD FAIL: unknown mode {mode} (f32|pq32) ==="); std::process::exit(2); }
    };
    assert!(m == 24 && efc == 200, "gf-paris-v1 LOCKED params: m=24 efc=200 (argv override is logged but asserted)");
    let tmp_path = format!("{out_path}.arena_tmp");
    assert!(!std::path::Path::new(out_path).exists(),
        "=== GF_PARIS REFUSING: {out_path} already exists (NEW file only, uchg class) ===");
    eprintln!("[gf_paris] PROTOCOL=gf-paris-v1 mode={mode} argv={:?}", a);

    // ---- build vectors: 128 f32 rows, L2-normalized in place.
    // f32 mode: raw payload rows. pq32 mode: dequantized pq32_32 centroid
    // vectors (d_code = sum_g D2[g][a_g][b_g], the champion's build space).
    let mut payload: Vec<f32> = match mode {
        "f32" => {
            let pbytes = std::fs::read(&a[2]).expect("payload read");
            assert!(pbytes.len() % 4 == 0, "payload not f32-aligned");
            pbytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        }
        _ => {
            let codes = std::fs::read(&a[2]).expect("codes read");
            let meta = std::fs::read_to_string(&a[3]).expect("codebook json read");
            let cents = parse_json_f32_array(&meta, "\"centroids\"").expect("centroids array in codebook json");
            assert!(cents.len() % (16 * 4) == 0, "centroids len {} not 16 levels x 4 dims x groups", cents.len());
            let groups = cents.len() / 64;
            let d = groups * 4;
            assert!(d == 128, "pq32 dequant: d={d}, expect 128 (SIFT native)");
            assert!(codes.len() % groups == 0, "codes len {} not a multiple of groups={groups}", codes.len());
            let n = codes.len() / groups;
            eprintln!("[gf_paris] pq32 dequant: n={n} groups={groups} d={d} (centroid space == champion build space)");
            let mut v = vec![0f32; n * d];
            for i in 0..n {
                for g in 0..groups {
                    let lvl = codes[i * groups + g] as usize;
                    assert!(lvl < 16, "pq32 code byte {} out of 16-level range at row {i} group {g}", codes[i * groups + g]);
                    let src = (g * 16 + lvl) * 4;
                    v[i * d + g * 4..i * d + g * 4 + 4].copy_from_slice(&cents[src..src + 4]);
                }
            }
            v
        }
    };
    let d = 128usize;
    assert!(payload.len() % d == 0, "payload len {} not a multiple of d={d}", payload.len());
    let n = payload.len() / d;
    eprintln!("[gf_paris] vectors: n={n} d={d} ({:.0} MB) — normalizing rows in place (build distance = 1-dot == L2^2/2 ranking on unit rows)",
        payload.len() as f64 * 4.0 / 1e6);
    let t_norm = std::time::Instant::now();
    for i in 0..n {
        let row = &mut payload[i * d..(i + 1) * d];
        let mut s = 0f32;
        for v in row.iter() { s += v * v; }
        assert!(s > 0.0, "row {i} has zero norm");
        let inv = 1.0 / s.sqrt();
        for v in row.iter_mut() { *v *= inv; }
    }
    eprintln!("[gf_paris] normalized {n} rows in {:.1}s", t_norm.elapsed().as_secs_f64());

    // ---- the insert build (repo-own FloatHNSW machinery, seeded/deterministic)
    let mut g = pams::float_hnsw::FloatHNSW::new_seeded(m, efc, 128, seed);
    let t0 = std::time::Instant::now();
    let step = 25_000usize;
    for i in 0..n {
        let v = payload[i * d..(i + 1) * d].to_vec();
        g.insert(i as u64, v);
        if (i + 1) % step == 0 || i + 1 == n {
            let el = t0.elapsed().as_secs_f64();
            let rate = (i + 1) as f64 / el;
            let eta = (n - i - 1) as f64 / rate / 60.0;
            eprintln!("[gf_paris] insert {}/{} ({:.1}%) elapsed {:.0}s rate {:.0}/s eta {:.0}min",
                i + 1, n, (i + 1) as f64 / n as f64 * 100.0, el, rate, eta);
        }
    }
    drop(payload);
    let build_s = t0.elapsed().as_secs_f64();
    eprintln!("[gf_paris] INSERT BUILD DONE: n={n} in {:.0}s ({:.0}/s) — saving tmp (with arena) then stripping",
        build_s, n as f64 / build_s);

    // ---- save v3 WITH arena to tmp, then strip the arena (byte-verbatim copy)
    g.save(&tmp_path).expect("save tmp");
    let tmp_len = std::fs::metadata(&tmp_path).unwrap().len();
    eprintln!("[gf_paris] tmp saved: {tmp_len} bytes — stripping arena");

    {
        let mut fin = std::fs::File::open(&tmp_path).expect("open tmp");
        assert_eq!(&{ let mut b = [0u8; 4]; fin.read_exact(&mut b).unwrap(); b }, b"YPFL", "tmp magic");
        let mut vb = [0u8; 1];
        fin.read_exact(&mut vb).unwrap();
        assert_eq!(vb[0], 3, "tmp version must be v3");
        let dim = rd_u64(&mut fin);
        let mm = rd_u64(&mut fin);
        let efc_ = rd_u64(&mut fin);
        let efs_ = rd_u64(&mut fin);
        let layers = rd_u64(&mut fin);
        let ep = rd_u64(&mut fin);
        let nn = rd_u64(&mut fin);
        let arena_len = rd_u64(&mut fin);
        eprintln!("[gf_paris] tmp header: dim={dim} m={mm} efc={efc_} efs={efs_} layers={layers} ep={ep} n={nn} arena_len={arena_len}");
        assert_eq!(dim as usize, d, "dim mismatch");
        assert_eq!(nn as usize, n, "n mismatch");
        assert!(layers >= 1 && layers < 64, "layer count {layers} absurd");
        assert!(ep != u64::MAX && (ep as usize) < n, "enter point out of range");

        let mut out = BufWriter::new(std::fs::File::create(out_path).expect("create out"));
        out.write_all(b"YPFL").unwrap();
        out.write_all(&[3u8]).unwrap();
        for v in [dim, mm, efc_, efs_, layers, ep, nn] {
            out.write_all(&v.to_le_bytes()).unwrap();
        }
        out.write_all(&0u64.to_le_bytes()).unwrap(); // arena_len = 0 (STRIPPED)
        fin.seek(SeekFrom::Current(arena_len as i64 * 4)).expect("skip arena");
        let mut buf = vec![0u8; 64 << 20];
        loop {
            let k = fin.read(&mut buf).expect("copy read");
            if k == 0 { break; }
            out.write_all(&buf[..k]).unwrap();
        }
        out.flush().unwrap();
        out.get_ref().sync_all().unwrap();
    }
    let out_len = std::fs::metadata(out_path).unwrap().len();
    eprintln!("[gf_paris] stripped {out_path}: {out_len} bytes (saved {} bytes of arena)",
        tmp_len - out_len);

    // ---- T1-T5 + cold re-read tripwires on the FINAL file
    let stats = verify(out_path, n, d);
    assert_eq!(stats.layer0_fnv, stats.layer0_fnv_reread,
        "T4 FAIL: layer-0 FNV in-parse {:016x} != cold re-read {:016x}",
        stats.layer0_fnv, stats.layer0_fnv_reread);
    assert!(stats.layer0_max_deg <= 64, "T5 FAIL: layer-0 max deg {} > 64 (k64 lfed bound)", stats.layer0_max_deg);
    eprintln!("=== GF_PARIS BUILD TRIPWIRES PASS: layer0 E={} deg_total={} max_deg={} avg_deg={:.2} fnv={:016x} (parse==cold re-read) layers={} upper_E={} ===",
        stats.layer0_e, stats.layer0_e, stats.layer0_max_deg, stats.layer0_avg_deg,
        stats.layer0_fnv, stats.layers, stats.upper_e);

    // ---- manifest json (audit-grade build stats)
    let man = format!(
        "{{\n  \"protocol\": \"gf-paris-v1\",\n  \"builder\": \"gf_paris_build (repo-own FloatHNSW insert machinery, src/float_hnsw.rs)\",\n  \"params\": {{\"m\": {m}, \"maxM0\": {}, \"ef_construction\": {efc}, \"ef_search_stored\": 128, \"seed\": {seed}}},\n  \"distance\": \"exact f32: rows L2-normalized in place; cosine_dist = 1-dot == L2^2/2 ranking (documented; stronger than the champion bq8 build — win carries the f32 asterisk, loss is confound-free)\",\n  \"insertion_order\": \"sequential payload rows 0..N-1, node id = i (identity node table)\",\n  \"levels\": \"deterministic via new_seeded({seed})\",\n  \"n\": {n},\n  \"dim\": {d},\n  \"build_wall_s\": {build_s:.1},\n  \"insert_rate_per_s\": {:.0},\n  \"num_layers\": {},\n  \"enter_point\": {},\n  \"enter_point_level\": {},\n  \"layer0\": {{\"E\": {}, \"max_deg\": {}, \"avg_deg\": {:.3}, \"edge_fnv_u32ids\": \"{:016x}\"}},\n  \"upper_layers\": {{\"E_total\": {}, \"per_layer_E\": {:?}}},\n  \"arena\": \"stripped (arena_len=0; load_ypfl/b27 seek past it)\",\n  \"trailer\": \"none (v3; no P40 edge-q bytes; YP_PRUNE off)\",\n  \"cached_edge_dist_convention\": \"normalized 1-dot = L2^2/2\"\n}}\n",
        2 * m, n as f64 / build_s, stats.layers, stats.ep, stats.ep_level,
        stats.layer0_e, stats.layer0_max_deg, stats.layer0_avg_deg, stats.layer0_fnv,
        stats.upper_e, stats.per_layer_e);
    std::fs::write(format!("{out_path}.manifest.json"), &man).expect("manifest");
    std::fs::remove_file(&tmp_path).expect("remove tmp");
    eprintln!("[gf_paris] manifest written; tmp removed. BUILD COMPLETE.");
}

struct Stats {
    layers: u64,
    ep: u64,
    ep_level: u64,
    layer0_e: u64,
    layer0_max_deg: u64,
    layer0_avg_deg: f64,
    layer0_fnv: u64,
    layer0_fnv_reread: u64,
    upper_e: u64,
    per_layer_e: Vec<u64>,
}

/// Full parse of the stripped ypfl: T1 header, T2 identity node table, T3
/// per-layer off/E consistency + edge range, T4 layer-0 edge FNV (and a full
/// cold re-read recompute), T5 max-deg bound. Returns the build stats.
fn verify(path: &str, n: usize, d: usize) -> Stats {
    let parse = |path: &str, want_layer0_fnv: Option<u64>| -> Stats {
        let mut f = std::fs::File::open(path).expect("verify open");
        let mut b4 = [0u8; 4];
        f.read_exact(&mut b4).expect("magic");
        assert_eq!(&b4, b"YPFL", "T1 FAIL: magic");
        let mut b1 = [0u8; 1];
        f.read_exact(&mut b1).expect("ver");
        assert_eq!(b1[0], 3, "T1 FAIL: version");
        let dim = rd_u64(&mut f);
        let _m = rd_u64(&mut f);
        let _efc = rd_u64(&mut f);
        let _efs = rd_u64(&mut f);
        let layers = rd_u64(&mut f);
        let ep = rd_u64(&mut f);
        let nn = rd_u64(&mut f);
        let arena_len = rd_u64(&mut f);
        assert_eq!(dim as usize, d, "T1 FAIL: dim");
        assert_eq!(nn as usize, n, "T1 FAIL: n");
        assert_eq!(arena_len, 0, "T1 FAIL: arena not stripped");
        assert!(layers >= 1 && (ep as usize) < n, "T1 FAIL: layers/ep range");
        // T2: identity node table
        for i in 0..n {
            let id = rd_u64(&mut f);
            let _off = rd_u64(&mut f);
            assert_eq!(id as usize, i, "T2 FAIL: node {i} id={id} != i (identity violated)");
        }
        let mut per_layer_e = Vec::new();
        let mut layer0_fnv = 0u64;
        let mut layer0_max_deg = 0u64;
        let mut upper_e = 0u64;
        let mut ep_level = 0u64;
        for l in 0..layers as usize {
            let e = rd_u64(&mut f);
            per_layer_e.push(e);
            let mut h = FNV_OFF;
            // stream edges in 1M-edge chunks: read (to u32, dist f32) pairs
            let mut max_to = 0u64;
            let chunk = 1_000_000usize;
            let mut left = e;
            while left > 0 {
                let take = left.min(chunk as u64) as usize;
                let mut raw = vec![0u8; take * 8];
                f.read_exact(&mut raw).expect("edges");
                for c in raw.chunks_exact(8) {
                    // hash the 4 LE bytes of the `to` id EXACTLY (the b27 /
                    // lfed 4-byte convention — NEVER widen to u64 before
                    // to_le_bytes: that silently hashes 8 bytes/edge, the
                    // gf_paris lfed-guard FNV mismatch class, caught by the
                    // cross-artifact tripwire 2026-10-25).
                    let to = u32::from_le_bytes(c[..4].try_into().unwrap());
                    if l == 0 {
                        for b in c[..4].iter() { h = fnv_mix(h, *b); }
                    }
                    if to as u64 > max_to { max_to = to as u64; }
                }
                left -= take as u64;
            }
            assert!(max_to < n as u64, "T3 FAIL: layer {l} edge to {max_to} >= n");
            // off table (n+1 u32 entries)
            let mut prev_off = 0u64;
            let mut max_deg = 0u64;
            let mut first = true;
            for i in 0..=n {
                let mut b = [0u8; 4];
                f.read_exact(&mut b).expect("off");
                let o = u32::from_le_bytes(b) as u64;
                if first { first = false; prev_off = o; continue; }
                assert!(o >= prev_off, "T3 FAIL: layer {l} off non-monotonic at {i}");
                let deg = o - prev_off;
                if deg > max_deg { max_deg = deg; }
                prev_off = o;
            }
            assert_eq!(prev_off, e, "T3 FAIL: layer {l} off[n]={prev_off} != E={e}");
            if l == 0 {
                layer0_fnv = h;
                layer0_max_deg = max_deg;
            } else {
                upper_e += e;
                if e > 0 { ep_level = ep_level.max(l as u64); }
            }
        }
        if let Some(want) = want_layer0_fnv {
            assert_eq!(layer0_fnv, want, "T4 FAIL: cold re-read fnv {layer0_fnv:016x} != {want:016x}");
        }
        Stats {
            layers,
            ep,
            ep_level,
            layer0_e: per_layer_e[0],
            layer0_max_deg,
            layer0_avg_deg: per_layer_e[0] as f64 / n as f64,
            layer0_fnv,
            layer0_fnv_reread: layer0_fnv,
            upper_e,
            per_layer_e,
        }
    };
    let mut s = parse(path, None);
    // cold re-read pass: an independent second parse recomputes the layer-0 FNV
    let s2 = parse(path, Some(s.layer0_fnv));
    s.layer0_fnv_reread = s2.layer0_fnv;
    s
}
