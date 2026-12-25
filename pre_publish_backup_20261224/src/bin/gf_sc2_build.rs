// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer
//
// gf_sc2_build.rs — TRACK A SC2-0: ARTIFACT FREEZE. Materializes the int-key
// offline arrays (NR2_i / NR_i / R_i at margins P and P+2) + the fused 320B
// row format ([256B LFED-class edges][64B record]) + runs the T1-T7 tripwire
// matrix and the >=20M-pair calibration sweep. NO WALK CODE (R6: freeze first).
// Council: COUNCIL_SC2_PREREG_20261024.md R1-R8 (ledger 2026-10-25 ~00:2x);
// design: DESIGN_SUNBIRD_CORE_20261024.md A1.2/A1.4; algebra verified SC1
// (gf_sc1_fidelity, pearson 0.999980).
//
// FROZEN ALGEBRA (the spec, SC2_0_SPEC — any change re-opens SC2-0):
//   levels int:  L = round(lv * 2^8) = {-34,-10,10,34} (asserted)
//   SCALE_REF    = 2^e_ref, DATA-DERIVED (freeze rule: finest e s.t. the
//   DELTA_ref    = 2^-e_ref  analytic rank-span bound keeps |K| < 2^29;
//                  e_ref = floor(29 - log2(nr2_max + 2*k_inv_max*nr_q_max*
//                  max|lv|*sqrt(d))). The first fixed guess (2^-20) DIED on
//                  the headroom assert (nr2_max ~ 2.6e5 here — the corpus is
//                  NOT unit-normalized); the data-derived rule is the spec.
//                  ||qp||_2 == 1 exactly (rotated unit query), so the dot
//                  bound is max|lv|*sqrt(d) — no per-query pass needed.
//   K units: K ~ rank * SCALE_REF (i32, |K| < 2^29 targeted, 2^30 asserted)
//   NR2_i        = round(nr2_i * SCALE_REF)              (i32, offline)
//   NR_i         = max(1, round(k_inv_i * 2^10))         (i32, offline; R4 clamp; DELTA_k = 2^-10 fixed)
//                  k_inv_i = 2*nr_i/sv_i — the ACTUAL per-vertex key
//                  coefficient (sv cancels offline; the design's "NR_i from
//                  nr_i" gloss made the key coefficient per-vertex anyway)
//   gamma(query) = nr_q * 2^-(s+P) * DELTA_k/DELTA_ref
//                = nr_q * 2^(e_ref - 10 - s - P)           (f64, per query)
//   K_i          = NR2_i - round(gamma * NR_i * dot_int)   (f64 reconstruction —
//                  the R2 gap-1 closure decision; f32 ulp at |K|~2^28 is 32
//                  units >> the +2 margin, f64 ulp is 2^-24 at that scale)
//   eps margins ("P" and "P+2", folded): R_i = ceil(PRUNE_EPS0 * rv_i *
//                  k_inv_i * SCALE_REF) and R_i(+2) = R_i + 2 (the +2 folded
//                  rounding margin: NR2 rounding 0.5 + reconstruction round
//                  0.5, one unit each side — doubled headroom since f64)
//   per-candidate eps_int (SC2-b, documented here): eps_int_i =
//                  ceil(PRUNE_M * nr_q * R_i) + swap_drift_int + margin
//                  (swap_drift bound = k_inv_i*nr_q*E_dot*2^-(s+P), E_dot the
//                  SC1 deterministic budget; PRUNE_M*nr_q is the per-query
//                  piece R3 says must NOT be baked per-vertex)
//
// FUSED ROW (320B stride, the Lightfoot host per council §3; 5 lines/row):
//   [0..256)   64 x u32 edges, u32::MAX-padded (LFED-class; T2 recomputes
//              the edge-stream FNV + deg_total == the source .lfed header)
//   [256..288) 32B 2-bit code payload (== packed codes row; T3 sampled FNV)
//   [288..292) NR2_i i32 LE          \
//   [292..296) NR_i i32 LE            | T4: recomputed from SOURCE arrays
//   [296..300) R_i i32 LE (margin P)  |   (nr2=nr^2, k_inv=2nr/sv, rv) at the
//   [300..304) nr_i f32 LE            /   same sampled rows
//   [304..320) 16B zero pad (T5 full-scan)
//   Payload = 48B = EXACTLY the 48B filter bound (zero slack — any further
//   field breaks it, council §3); resident line 64B. Record base 64B-aligned
//   (T6; file offsets are 64B-aligned from a 64B-aligned base by construction:
//   HDR 64B + per-row 256B|64B).
//   SPEC DECISION (documented deviation from the council's literal field
//   list): the record carries NR_i i32 + R_i i32 — the two constants the int
//   walk + the re-based band actually read per eval — plus nr_i f32 for
//   diagnostics. rv f32 is NOT resident: its only hot-path role is fully
//   subsumed by the pre-scaled R_i (R3). Without NR_i resident, SC2-d would
//   keep a per-eval sidecar touch — the exact mechanism the fork exists to
//   kill. The T4 tripwire class (constants recompute from sources) is
//   unchanged.
//
// TRIPWIRES (all mandatory-loud; any FAIL = never deploy, exit nonzero):
//   T1 magic/version + n == lfed.n + k == 64 + row_bytes == 320
//   T2 edge-region FNV + deg_total == source .lfed values (byte-identical
//      edges — the fusion must not perturb the graph)
//   T3 code-region FNV: 256 sampled rows == packed argv codes (same samples
//      every run — deterministic LCG indices)
//   T4 constants consistency: same 256 rows, NR2/NR/R/nr recomputed from the
//      SOURCE arrays (the b7 off-table transcription class)
//   T5 zero-pad scan: bytes 304..320 of EVERY record == 0 (full N scan)
//   T6 base alignment: record region file offsets % 64 == 0 (and the loader
//      must align its in-memory base to 64B before use)
//   T7 cold re-read FNV stability: after write+fsync, re-read the file from
//      disk in this process and recompute ALL region FNVs — must equal the
//      in-memory values (b7 class, in-memory AND on-disk re-read)
//   gf_p2 poisoned-raw hardening: the .done completion marker is written
//      ONLY after T1-T7 pass on the re-read; the loader must require the
//      marker AND the exact byte size AND re-run T2/T3/T5 itself.
//   T-cal calibration sweep >= 20M (query,node) pairs: per-pair deterministic
//      bound B_pair = k_inv_i*nr_q*E_dot_row*2^-(s+P) + 2^-20 (the +2 rounding
//      units in rank scale); assert |K*DELTA_ref - rank_f32| <= B_pair for
//      EVERY pair (0 violations, the SC1 G3 class); print attained headroom.
//      rank_f32 = nr2 - k_inv*nr_q*d8 with d8 = the WALK's own 12-bit kernel
//      dot (rq2_gather8s, our body) — the champion rank key definition.
//
// USAGE: gf_sc2_build <codes.u8> <sv.f32> <norm.f32> <P.f32> <levels.f32>
//                     <rv.f32> <lfed> <queries.f32> [nq] [sample] [outdir]
// OUTDIR default: <repo>/data/step4/gf  (artifacts gf_sift_*_sc2*.bin +
// manifest + .done marker).
// SILICON: fidelity numbers are machine-independent; M3 SCOUT labels on
// anything timing-shaped.

use std::io::{Seek, Write};

const S_BITS: i32 = 8;
const DELTA_K_EXP: i32 = 10;   // DELTA_k = 2^-10 (NR units, fixed)
const PRUNE_EPS0: f64 = 0.25;  // rabitq.rs PRUNE_EPS0 (calibrated, not a knob)
const HDR: usize = 64;
const ROW_BYTES: usize = 320;  // 256B edges + 64B record
const REC_OFF: usize = 256;    // record offset within a row
const K_MAX: i64 = 1 << 30;    // |K| headroom assert

fn fnv1a(b: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn read_f32(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).expect(path);
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Deterministic sample index stream (LCG) — same indices every run, so T3/T4
/// re-runs are comparable across processes.
struct Lcg(u64);
impl Lcg {
    fn next_n(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % n
    }
}

fn main() {
    eprintln!("[sc2-0] PROTOCOL=gf-sc2-v1 ARTIFACT FREEZE argv={:?}",
        std::env::args().collect::<Vec<_>>());
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 9 {
        eprintln!("usage: {} <codes> <sv> <norm> <P> <levels> <rv> <lfed> <queries> [nq] [sample] [outdir]", a[0]);
        std::process::exit(2);
    }
    let codes = std::fs::read(&a[1]).expect("codes");
    let sv = read_f32(&a[2]);
    let nr = read_f32(&a[3]);
    let p_mat = read_f32(&a[4]);
    let lv_full = read_f32(&a[5]);
    assert!(lv_full.len() == 4, "SC2 is 2-bit (4 levels)");
    let rv = read_f32(&a[6]);
    let (m, d) = pams::rabitq::infer_m_d(p_mat.len());
    assert!(m == 1, "SC2: single rotation");
    let n = nr.len();
    let row_b = codes.len() / n;
    assert!(codes.len() == n * row_b, "codes: n*row mismatch");
    eprintln!("[sc2-0] NATIVEd: d={d} n={n} row_bytes={row_b} (payload bytes)");

    // ---- source-derived per-vertex arrays. THE ENGINE'S OWN f32 ARITHMETIC
    // VERBATIM (from_files_2bit: nr2 = v*v, k_inv = 2.0*a/b in f32) — a
    // f64 re-derivation rounds differently at i32 boundaries and FAILS the
    // runtime manifest FNV cross-check (caught at first SC2-a smoke,
    // 2026-10-25; the T4-class trap doing its job). f64 enters only at the
    // final fixed-point scaling, same as the runtime.
    let nr2: Vec<f32> = nr.iter().map(|&v| v * v).collect();
    let k_inv: Vec<f32> = nr.iter().zip(sv.iter()).map(|(&a, &b)| 2.0 * a / b).collect();
    assert!(sv.iter().all(|&v| v > 0.0), "sv must be > 0 (load oath)");

    // ---- DELTA_ref is DATA-DERIVED (a fixed 2^-20 died on the headroom
    // assert at first build: nr2_max ~ 2.6e5 on this corpus — these are NOT
    // unit-normalized vectors). Freeze rule: one pass over ALL queries for
    // nr_q stats; the dot bound uses ||qp||_2 == 1 EXACTLY (qp is the rotated
    // UNIT query — rotation preserves norm), so |dot| <= max|lv|*sqrt(d).
    // Pick the finest power-of-two K-scale keeping |K| < 2^29 over the
    // analytic rank-span bound (factor-2 safety on the dot side). Recorded
    // in the manifest; re-derived by the SC2-a loader with the SAME formula
    // (FNV cross-check binds them).
    let qbytes = std::fs::read(&a[8]).expect("queries.f32");
    assert!(qbytes.len() % (d * 4) == 0, "queries file not d-aligned");
    let nq_all = qbytes.len() / (d * 4);
    let mut nr_q_max = 0f64;
    let mut nr_q_min = f64::INFINITY;
    for qi in 0..nq_all {
        let s: f64 = qbytes[qi * d * 4..(qi + 1) * d * 4]
            .chunks_exact(4).map(|c| { let v = f32::from_le_bytes(c.try_into().unwrap()) as f64; v * v })
            .sum();
        let nq_ = s.sqrt();
        nr_q_max = nr_q_max.max(nq_);
        nr_q_min = nr_q_min.min(nq_);
    }
    let nr2_max_f = nr2.iter().map(|&v| (v as f64).abs()).fold(0.0f64, f64::max);
    let k_inv_max_f = k_inv.iter().map(|&v| (v as f64).abs()).fold(0.0f64, f64::max);
    let max_abs_lv = lv_full.iter().map(|&v| (v as f64).abs()).fold(0.0f64, f64::max);
    let dot_bound = max_abs_lv * (d as f64).sqrt(); // ||qp||_2 == 1 exactly
    let rank_span = nr2_max_f + 2.0 * k_inv_max_f * nr_q_max * dot_bound;
    let e_ref = (29.0 - rank_span.log2()).floor() as i32;
    assert!(e_ref >= 4, "rank span {rank_span} too large even at SCALE=2^4");
    let dref = (1i64 << e_ref) as f64; // SCALE_REF = 2^e_ref (K = rank * SCALE_REF)
    eprintln!("[sc2-0] SCALE_REF = 2^{e_ref} (DELTA_ref = 2^-{e_ref}, data-derived: nr2_max={nr2_max_f:.1} k_inv_max={k_inv_max_f:.2} nr_q in [{nr_q_min:.2},{nr_q_max:.2}] rank_span_bound={rank_span:.1} -> |K|max ~ {:.3e})", rank_span * dref);

    // ---- frozen derived arrays
    let s_nr2 = nr2.iter().map(|&v| (v as f64 * dref).round() as i64).collect::<Vec<i64>>();
    let s_nr: Vec<i64> = k_inv.iter().map(|&v| ((v as f64 * (1i64 << DELTA_K_EXP) as f64).round() as i64).max(1)).collect();
    let s_r: Vec<i64> = rv.iter().zip(k_inv.iter())
        .map(|(&r, &k)| (PRUNE_EPS0 * r as f64 * k as f64 * dref).ceil() as i64).collect();
    let nr2_max = s_nr2.iter().map(|&v| v.abs()).max().unwrap();
    let nr_max = s_nr.iter().map(|&v| v.abs()).max().unwrap();
    let r_max = s_r.iter().max().copied().unwrap_or(0);
    assert!(nr2_max < K_MAX && nr_max < K_MAX, "K-headroom assert: |NR2|max={nr2_max} |NR|max={nr_max} (must be < {K_MAX})");
    let st = |v: &[f32]| -> (f64, f64) {
        (v.iter().map(|&x| x as f64).fold(f64::INFINITY, f64::min),
         v.iter().map(|&x| x as f64).fold(0.0f64, f64::max))
    };
    let (n2a, n2b) = st(&nr2);
    let (kia, kib) = st(&k_inv);
    let (rva, rvb) = st(&rv);
    let (sva, svb) = st(&sv);
    eprintln!("[sc2-0] source stats: nr2 in [{n2a:.6},{n2b:.6}] k_inv in [{kia:.4},{kib:.4}] rv in [{rva:.4},{rvb:.4}] sv in [{sva:.4},{svb:.4}]");
    eprintln!("[sc2-0] derived: |NR2|max={nr2_max} NRmax={nr_max} (clamps fired: {}) Rmax={r_max} (i32 headroom OK: {} << 2^31)",
        k_inv.iter().filter(|&&v| (v as f64 * (1i64 << DELTA_K_EXP) as f64).round() as i64 == 0).count(),
        nr2_max.max(nr_max));
    eprintln!("[sc2-0] 48B-filter accounting: payload = 32B code + NR2 i32 + NR i32 + R i32 + nr f32 = 48B EXACTLY (zero slack); resident line 64B (16B zero pad)");

    // ---- int levels (SC1-verified)
    let mut lint = [0i32; 4];
    for c in 0..4 { lint[c] = (lv_full[c] as f64 * (1i64 << S_BITS) as f64).round() as i32; }
    let abs_l: [i32; 4] = [lint[0].abs(), lint[1].abs(), lint[2].abs(), lint[3].abs()];
    let max_abs_l = *abs_l.iter().max().unwrap();
    assert_eq!(lint, [-34, -10, 10, 34], "frozen L mismatch — re-open SC2-0");
    let abs_byte: [i32; 256] = {
        let mut t = [0i32; 256];
        for b in 0..256usize {
            t[b] = abs_l[(b >> 6) & 3] + abs_l[(b >> 4) & 3] + abs_l[(b >> 2) & 3] + abs_l[b & 3];
        }
        t
    };
    let groups = row_b; // 2-bit: one byte per 4-dim group
    assert!(groups * 4 == d, "group count = payload bytes (4 dims/byte)");

    // ---- lfed source (edges): header fields read directly from the file
    // (LfEdges keeps deg_total/fnv private — the header bytes are the
    // ground truth for the T2 == source comparison).
    let lf_bytes = std::fs::read(&a[7]).expect("lfed read");
    assert!(&lf_bytes[0..4] == b"LFED", "lfed magic");
    let lf_n = u64::from_le_bytes(lf_bytes[8..16].try_into().unwrap()) as usize;
    let k = u32::from_le_bytes(lf_bytes[16..20].try_into().unwrap()) as usize;
    let lf_deg_total = u64::from_le_bytes(lf_bytes[24..32].try_into().unwrap());
    let lf_fnv = u64::from_le_bytes(lf_bytes[32..40].try_into().unwrap());
    assert_eq!(lf_n, n, "lfed n == argv n");
    assert_eq!(k * 4, 256, "SC2 row host expects the 256B edge region");
    let lf = pams::rabitq::LfEdges::load(&a[7]).expect("lfed load (its own tripwire)");

    // ---- queries: nq/sample/outdir parsing (the nr_q stats pass lives
    // above, with the DELTA_ref derivation)
    let nq: usize = a.get(9).and_then(|s| s.parse().ok()).unwrap_or(nq_all).min(nq_all);
    let sample: usize = a.get(10).and_then(|s| s.parse().ok()).unwrap_or(2048);
    let repo = std::path::Path::new(&a[1]).canonicalize().ok()
        .and_then(|p| p.ancestors().find(|d| d.join("Cargo.toml").is_file()).map(|x| x.to_path_buf()))
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    let outdir = a.get(11).map(std::path::PathBuf::from)
        .unwrap_or_else(|| repo.join("data/step4/gf"));
    std::fs::create_dir_all(&outdir).expect("outdir");
    eprintln!("[sc2-0] nq={nq} sample_per_q={sample} -> ~{}M sweep pairs | outdir={}", nq as u64 * sample as u64 / 1_000_000, outdir.display());

    // ================= ARTIFACT 1-4: standalone int arrays =================
    let stem = "gf_sift_bq8_r32_l400_h2ssg";
    // GF_PARIS (gf-paris-v1, 2026-10-25): optional argv[12] = rows stem. When
    // set (a NON-champion build such as gf_paris_hnsw_m24efc200_k64), the
    // per-vertex arrays (sc2nr2/sc2nr/sc2r/sc2rp2) are the CHAMPION'S FROZEN
    // artifacts — same argv codes/sv/norm/rv => identical bytes by construction —
    // so they are hashed for the manifest but NOT rewritten (uchg class; a loud
    // banner names the class). The rows file, manifest + .done are namespaced
    // to the stem. Default (argv absent) = champion behavior BIT-IDENTICAL.
    let rows_stem = a.get(12).cloned().unwrap_or_else(|| format!("{stem}_pnsb_k64"));
    let paris_class = a.get(12).is_some();
    if paris_class {
        eprintln!("[sc2-0] GF_PARIS CLASS: rows stem '{rows_stem}' — per-vertex .i32 arrays are the champion's FROZEN artifacts (reused, NOT rewritten)");
    }
    let wr_i64 = |name: &str, v: &[i64]| -> (u64, u64) {
        let mut b = Vec::with_capacity(v.len() * 4);
        for &x in v { b.extend_from_slice(&(x as i32).to_le_bytes()); }
        let f = outdir.join(format!("{stem}_{name}.i32"));
        if !paris_class {
            let mut fh = std::fs::File::create(&f).expect(name);
            fh.write_all(&b).expect(name);
            fh.sync_all().expect(name);
        }
        let sz = b.len() as u64;
        let h = fnv1a(&b);
        eprintln!("[sc2-0] {} {f:?}: {sz} bytes fnv={h:016x}",
            if paris_class { "hashed (not rewritten, champion-frozen)" } else { "wrote" });
        (sz, h)
    };
    let m_nr2 = wr_i64("sc2nr2", &s_nr2);
    let m_nr = wr_i64("sc2nr", &s_nr);
    let m_r = wr_i64("sc2r", &s_r);
    let rp2: Vec<i64> = s_r.iter().map(|&v| v + 2).collect();
    let m_rp2 = wr_i64("sc2rp2", &rp2);

    // ================= ARTIFACT 5: fused 320B rows =================
    let rows_path = outdir.join(format!("{rows_stem}.sc2rows"));
    let rows_f = format!("{rows_stem}.sc2rows");
    let mut rowfile = std::fs::File::create(&rows_path).expect("sc2rows");
    let mut hdr = [0u8; HDR];
    hdr[0..5].copy_from_slice(b"YPSC2");
    hdr[5..8].copy_from_slice(&[0, 0, 1]); // version 1 (3 bytes)
    hdr[8..16].copy_from_slice(&(n as u64).to_le_bytes());
    hdr[16..20].copy_from_slice(&(k as u32).to_le_bytes());
    hdr[20..24].copy_from_slice(&(ROW_BYTES as u32).to_le_bytes());
    // [24..32] deg_total, [32..40] edge fnv — filled after the row pass.
    rowfile.write_all(&hdr).expect("sc2rows hdr");
    let mut deg_total = 0u64;
    let mut edge_fnv_in = 0xcbf2_9ce4_8422_2325u64;
    let mut full = Vec::with_capacity(16384 * ROW_BYTES);
    for i in 0..n {
        let er = lf.row(i);
        let deg = er.iter().position(|&e| e == u32::MAX).unwrap_or(k);
        // T2 input accounting (same rule as LfEdges::load)
        for &e in &er[..deg] {
            deg_total += 1;
            for b in e.to_le_bytes() { edge_fnv_in ^= b as u64; edge_fnv_in = edge_fnv_in.wrapping_mul(0x100_0000_01b3); }
        }
        // edges are u32 LE; the platform is LE (macOS/arm64, x86_64) —
        // byte-cast the row directly (the file is LE by spec, T2 re-verifies)
        let eb: &[u8] = unsafe { std::slice::from_raw_parts(er.as_ptr() as *const u8, k * 4) };
        full.extend_from_slice(eb);
        let mut rec = [0u8; 64];
        rec[..row_b].copy_from_slice(&codes[i * row_b..i * row_b + row_b]);
        rec[32..36].copy_from_slice(&(s_nr2[i] as i32).to_le_bytes());
        rec[36..40].copy_from_slice(&(s_nr[i] as i32).to_le_bytes());
        rec[40..44].copy_from_slice(&(s_r[i] as i32).to_le_bytes());
        rec[44..48].copy_from_slice(&nr[i].to_le_bytes());
        // rec[48..64] stays zero (T5)
        full.extend_from_slice(&rec);
        if i % 16384 == 16383 {
            rowfile.write_all(&full).expect("sc2rows write");
            full.clear();
        }
    }
    rowfile.write_all(&full).expect("sc2rows write");
    drop(full);
    // header checksum fields (edge fnv over the written edge region =
    // edge_fnv_in by construction; the T-pass re-verifies from disk).
    hdr[24..32].copy_from_slice(&deg_total.to_le_bytes());
    hdr[32..40].copy_from_slice(&edge_fnv_in.to_le_bytes());
    rowfile.seek(std::io::SeekFrom::Start(0)).expect("seek hdr");
    rowfile.write_all(&hdr).expect("sc2rows hdr final");
    rowfile.sync_all().expect("sc2rows sync");
    let file_len = HDR as u64 + n as u64 * ROW_BYTES as u64;
    eprintln!("[sc2-0] wrote {rows_path:?}: {file_len} bytes (n={n} x {ROW_BYTES}B + {HDR}B hdr)");

    // ================= re-read + TRIPWIRE MATRIX T1-T7 =================
    eprintln!("[sc2-0] T-pass: cold re-read from disk (T7 class)");
    let disk = std::fs::read(&rows_path).expect("re-read");
    assert_eq!(disk.len() as u64, file_len, "size mismatch");
    let mut fail = 0u32;
    let mut t = |ok: bool, name: &str, detail: String| {
        eprintln!("[sc2-0] {name}: {} {detail}", if ok { "PASS" } else { "FAIL" });
        if !ok { fail += 1; }
    };
    // T1
    let dn = u64::from_le_bytes(disk[8..16].try_into().unwrap()) as usize;
    let dk = u32::from_le_bytes(disk[16..20].try_into().unwrap()) as usize;
    let drb = u32::from_le_bytes(disk[20..24].try_into().unwrap()) as usize;
    t(&disk[0..5] == b"YPSC2" && disk[7] == 1 && dn == n && dk == k && drb == ROW_BYTES,
        "T1", format!("magic/version n={dn} k={dk} row_bytes={drb}"));
    // T2: edge region FNV + deg_total over the full disk array
    let mut h2 = 0xcbf2_9ce4_8422_2325u64;
    let mut dt2 = 0u64;
    for i in 0..n {
        let base = HDR + i * ROW_BYTES;
        let er: &[u32] = unsafe { std::slice::from_raw_parts(disk.as_ptr().add(base) as *const u32, k) };
        let deg = er.iter().position(|&e| e == u32::MAX).unwrap_or(k);
        if er[deg..].iter().any(|&e| e != u32::MAX) {
            t(false, "T2", format!("row {i}: non-contiguous pad"));
            break;
        }
        for &e in &er[..deg] {
            dt2 += 1;
            for b in e.to_le_bytes() { h2 ^= b as u64; h2 = h2.wrapping_mul(0x100_0000_01b3); }
        }
    }
    let hdr_dt = u64::from_le_bytes(disk[24..32].try_into().unwrap());
    let hdr_ef = u64::from_le_bytes(disk[32..40].try_into().unwrap());
    t(dt2 == hdr_dt && h2 == hdr_ef && dt2 == deg_total && h2 == edge_fnv_in
        && dt2 == lf_deg_total && h2 == lf_fnv,
        "T2", format!("deg_total {dt2}=={hdr_dt}==src:{lf_deg_total} fnv {h2:016x}=={hdr_ef:016x}==src:{lf_fnv:016x}"));
    // T3 + T4: 256 deterministic sampled rows
    let mut lcg = Lcg(0x9e3779b97f4a7c15);
    let mut code_fnv = 0xcbf2_9ce4_8422_2325u64;
    let mut cst_bad = 0usize;
    let mut pad_bad = 0u64;
    for _ in 0..256 {
        let i = lcg.next_n(n);
        let base = HDR + i * ROW_BYTES;
        let code = &disk[base + REC_OFF..base + REC_OFF + row_b];
        for &b in code { code_fnv ^= b as u64; code_fnv = code_fnv.wrapping_mul(0x100_0000_01b3); }
        if code != &codes[i * row_b..i * row_b + row_b] { cst_bad += 1; }
        // T4: recompute the record constants from SOURCE arrays (engine f32
        // arithmetic, then f64 scaling — identical to the runtime path).
        let g = |o: usize| i32::from_le_bytes(disk[base + REC_OFF + o..base + REC_OFF + o + 4].try_into().unwrap());
        let want_nr2 = (nr2[i] as f64 * dref).round() as i32;
        let want_nr = (((k_inv[i] as f64 * (1i64 << DELTA_K_EXP) as f64).round()) as i64).max(1) as i32;
        let want_r = (PRUNE_EPS0 * rv[i] as f64 * k_inv[i] as f64 * dref).ceil() as i32;
        let want_nrf = f32::from_le_bytes(disk[base + REC_OFF + 44..base + REC_OFF + 48].try_into().unwrap());
        if g(32) != want_nr2 || g(36) != want_nr || g(40) != want_r || want_nrf != nr[i] { cst_bad += 1; }
        // T5 (sampled here; full scan below)
        if disk[base + REC_OFF + 48..base + REC_OFF + 64].iter().any(|&b| b != 0) { pad_bad += 1; }
    }
    // reference code FNV over the same samples from the argv array
    let mut lcg2 = Lcg(0x9e3779b97f4a7c15);
    let mut code_fnv_ref = 0xcbf2_9ce4_8422_2325u64;
    for _ in 0..256 {
        let i = lcg2.next_n(n);
        for &b in &codes[i * row_b..i * row_b + row_b] { code_fnv_ref ^= b as u64; code_fnv_ref = code_fnv_ref.wrapping_mul(0x100_0000_01b3); }
    }
    t(code_fnv == code_fnv_ref && cst_bad == 0, "T3+T4",
        format!("code fnv {code_fnv:016x}=={code_fnv_ref:016x}, sampled mismatches={cst_bad}"));
    // T5: FULL zero-pad scan of all N records
    for i in 0..n {
        let base = HDR + i * ROW_BYTES + REC_OFF + 48;
        if disk[base..base + 16].iter().any(|&b| b != 0) { pad_bad += 1; }
    }
    t(pad_bad == 0, "T5", format!("non-zero pad records: {pad_bad} (full {n}-row scan)"));
    // T6: record file offsets 64B-aligned by construction
    let off0 = HDR + REC_OFF;
    t(off0 % 64 == 0 && ROW_BYTES % 64 == 0, "T6",
        format!("first record file offset {off0} % 64 == 0; stride {ROW_BYTES} % 64 == 0 (loader must 64B-align its base)"));
    // T7: region FNVs re-read == builder-side values (edge already checked in
    // T2; add the record-region FNV: constants+code+pad over all rows)
    let mut rec_fnv2 = 0xcbf2_9ce4_8422_2325u64;
    for i in 0..n {
        let base = HDR + i * ROW_BYTES + REC_OFF;
        for &b in &disk[base..base + 64] { rec_fnv2 ^= b as u64; rec_fnv2 = rec_fnv2.wrapping_mul(0x100_0000_01b3); }
    }
    // in-memory reference from the source arrays (independent transcription)
    let mut rec_fnv_ref = 0xcbf2_9ce4_8422_2325u64;
    for i in 0..n {
        let mut rec = [0u8; 64];
        rec[..row_b].copy_from_slice(&codes[i * row_b..i * row_b + row_b]);
        rec[32..36].copy_from_slice(&(s_nr2[i] as i32).to_le_bytes());
        rec[36..40].copy_from_slice(&(s_nr[i] as i32).to_le_bytes());
        rec[40..44].copy_from_slice(&(s_r[i] as i32).to_le_bytes());
        rec[44..48].copy_from_slice(&nr[i].to_le_bytes());
        for &x in &rec { rec_fnv_ref ^= x as u64; rec_fnv_ref = rec_fnv_ref.wrapping_mul(0x100_0000_01b3); }
    }
    t(rec_fnv2 == rec_fnv_ref, "T7",
        format!("record-region fnv re-read {rec_fnv2:016x} == in-memory {rec_fnv_ref:016x}"));

    // ================= T-cal: >=20M-pair calibration sweep =================
    eprintln!("[sc2-0] T-cal: calibration sweep ({nq}q x {sample} nodes, SC1 protocol)");
    let engine = pams::rabitq::Rabitq::from_files_2bit(&codes, &sv, &nr, &p_mat, lv_full.clone(), &rv);
    let mut budget_viol = 0u64;
    let mut worst_ratio = 0f64;
    let mut worst_abs = 0f64;
    let mut k_abs_max = 0i64;
    let mut p_min = i32::MAX; let mut p_max = i32::MIN; let mut p_sum = 0u64;
    let mut nr_q_min = f64::INFINITY; let mut nr_q_max = 0f64;
    let mut lcg3 = Lcg(0xdeadbeeff00d1234);
    let mut ids8 = [0u32; 8];
    let mut d8 = [0f32; 8];
    for qi in 0..nq {
        let q: Vec<f32> = qbytes[qi * d * 4..(qi + 1) * d * 4]
            .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let nr_q = q.iter().map(|&v| v as f64 * v as f64).sum::<f64>().sqrt();
        nr_q_min = nr_q_min.min(nr_q); nr_q_max = nr_q_max.max(nr_q);
        let qq = engine.prep(&q);
        let prep = qq.prep2().expect("2-bit prep");
        let qp = &qq.qp[..d];
        // P selection (SC1's exact loop)
        let l1_abs: f64 = qp.iter().map(|&v| (v as f64).abs()).sum();
        let max_qp = qp.iter().map(|&v| v.abs()).fold(0f32, f32::max) as f64;
        let mut psel: i32 = 1;
        for p in 1..=12i32 {
            let term_q = (1u64 << (p - 1).max(0)) as f64 * l1_abs;
            let bal_ok = term_q <= d as f64 * max_abs_l as f64 / 2.0;
            let qpq_max = (max_qp * (1u64 << p) as f64 + 0.5).ceil();
            let fit_ok = 2.0 * max_abs_l as f64 * qpq_max <= i16::MAX as f64;
            if bal_ok && fit_ok { psel = p; } else { break; }
        }
        p_min = p_min.min(psel); p_max = p_max.max(psel); p_sum += psel as u64;
        let gamma = nr_q * 2f64.powi(e_ref - DELTA_K_EXP - S_BITS - psel); // nr_q*2^-(s+P)*DELTA_k/DELTA_ref
        let scale = (1i64 << psel) as f64;
        let mut qpq = vec![0i32; d];
        for j in 0..d { qpq[j] = (qp[j] as f64 * scale).round() as i32; }
        let mut t01 = vec![0i16; groups * 16];
        let mut t23 = vec![0i16; groups * 16];
        for g in 0..groups {
            for ci in 0..4 { for cj in 0..4 {
                t01[g * 16 + (ci << 2) + cj] = (lint[ci] * qpq[4 * g] + lint[cj] * qpq[4 * g + 1]) as i16;
                t23[g * 16 + (ci << 2) + cj] = (lint[ci] * qpq[4 * g + 2] + lint[cj] * qpq[4 * g + 3]) as i16;
            }}
        }
        let e_dot_q = (1u64 << (psel - 1).max(0)) as f64 * l1_abs;
        let mut si = 0usize;
        while si < sample {
            let cnt = (sample - si).min(8);
            for j in 0..cnt { ids8[j] = lcg3.next_n(n) as u32; }
            for j in cnt..8 { ids8[j] = 0; }
            unsafe { pams::rabitq::rq2_gather8s(&prep.tables[..groups * 64], &prep.scales[..groups],
                prep.sum_mn, &codes, &ids8, &mut d8, groups, row_b) };
            for j in 0..cnt {
                let i = ids8[j] as usize;
                let row = &codes[i * row_b..i * row_b + row_b];
                let mut di = 0i64;
                let mut absum = 0i64;
                for g in 0..groups {
                    let b = row[g] as usize;
                    di += t01[g * 16 + (b >> 4)] as i64 + t23[g * 16 + (b & 15)] as i64;
                    absum += abs_byte[b] as i64;
                }
                let k = s_nr2[i] - (gamma * s_nr[i] as f64 * di as f64).round() as i64;
                k_abs_max = k_abs_max.max(k.abs());
                let rank_f32 = nr2[i] - k_inv[i] * ((nr_q as f32) * d8[j]); // champion order: k_inv*(nr_q*dot), f32
                let err = (k as f64 / dref - rank_f32 as f64).abs();
                // per-pair deterministic bound: swap drift + 2 rounding units
                let bound = k_inv[i] as f64 * nr_q * (absum as f64 / 2.0 + e_dot_q)
                    / (1i64 << (S_BITS + psel)) as f64 + 2.0 / dref;
                let ratio = err / bound;
                if ratio > 1.0 { budget_viol += 1; }
                if ratio > worst_ratio { worst_ratio = ratio; }
                if err > worst_abs { worst_abs = err; }
            }
            si += cnt;
        }
    }
    eprintln!("[sc2-0] T-cal: P in [{p_min},{p_max}] mean={:.2} | nr_q in [{nr_q_min:.2},{nr_q_max:.2}] | |K|max={k_abs_max} (headroom to 2^30: {})",
        p_sum as f64 / nq as f64, (1i64 << 30) - k_abs_max);
    eprintln!("[sc2-0] T-cal: violations={budget_viol}/{} worst err/bound={worst_ratio:.4} worst |err|={worst_abs:.6} rank units ({} rank units = eps_int-class resolution)",
        nq * sample, 1.0 / dref);
    t(budget_viol == 0, "T-cal", format!("0 violations required (worst ratio {worst_ratio:.4})"));

    // ================= manifest + completion marker =================
    let man_path = outdir.join(format!("{rows_stem}.sc2.manifest.txt"));
    let mut man = String::new();
    man.push_str("# gf_sc2 SC2-0 artifact manifest (FNV-1a 64, LE) — protocol gf-sc2-v1\n");
    man.push_str(&format!("delta_ref_exp {e_ref}\n"));
    man.push_str(&format!("nr2_i32 {bytes} {fnv:016x}\n", bytes = m_nr2.0, fnv = m_nr2.1));
    man.push_str(&format!("nr_i32  {bytes} {fnv:016x}\n", bytes = m_nr.0, fnv = m_nr.1));
    man.push_str(&format!("r_i32   {bytes} {fnv:016x}\n", bytes = m_r.0, fnv = m_r.1));
    man.push_str(&format!("rp2_i32 {bytes} {fnv:016x}\n", bytes = m_rp2.0, fnv = m_rp2.1));
    man.push_str(&format!("rows    {file_len} edge_fnv={h2:016x} rec_fnv={rec_fnv2:016x} deg_total={dt2}\n"));
    std::fs::write(&man_path, &man).expect("manifest");
    eprintln!("[sc2-0] manifest:\n{man}");

    if fail > 0 {
        eprintln!("=== SC2-0 TRIPWIRE FAIL: {fail} failures — artifacts NOT frozen, no .done marker ===");
        std::process::exit(1);
    }
    // completion marker ONLY after all T pass (gf_p2 poisoned-raw hardening)
    std::fs::write(outdir.join(format!("{rows_f}.done")), format!("gf-sc2-v1 {file_len} {rec_fnv2:016x}\n")).expect("done");
    eprintln!("=== SC2-0 ARTIFACT FREEZE COMPLETE: T1-T7 + T-cal ALL PASS, .done written ===");
}
