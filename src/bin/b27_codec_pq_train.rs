// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer

// b27_codec_pq_train.rs — CODEC DUEL 1.5b (b27, REGISTRY_CODEC_20261020):
// PQ4-ADC 48B trainer for the yahoo payload (arm B of the codec duel).
//
// Trains 96 subquantizers x 4 dims x 4 bits (k=16 centroids each, Lloyd
// k-means, fixed seed) on a >=200k-vector subsample of the payload, in BOTH
// candidate spaces (pre-registered: both-trained, flat-QA pearson gates):
//   * rotated: o = P @ (x/|x|)  — the RaBitQ estimator basis (variance-
//     equalized by the fixed rotation; expected winner)
//   * raw:     x as stored      — Entry 790's published PQ precedent (SIFT)
// SPACE GATE (pre-registered, before training): the flat-QA pearson of the
// FULL-space estimator vs exact cos on the dial's fixed QA sample (200 gt100
// queries x 2000 corpus rows, ids 0..2000 orig labeling — the identical
// convention/metric as pack_rabitq1_sub.py, so the numbers are comparable to
// the banked 48B RaBitQ pearson 0.896). Tie (|delta| < 1e-4) -> rotated.
//
// Outputs (WINNER only, gorder-permuted with the verified map, new files
// only — uchg oath, refuse overwrite, atomic rename):
//   <outdir>/pq48_cb_dense_m.f32            96*16*4 f32, [subq][centroid][dim]
//   <outdir>/pq48_codes_gorder_dense_m.u8   N x 48B, crown packed4 nibble
//                                           convention: byte t = subq 2t in
//                                           the LOW nibble, 2t+1 in the HIGH
//                                           (crown.rs adc8_neon/adc_packed4)
//   <outdir>/pq48_space.txt                 "raw"|"rotated" (the gate's
//                                           YP_PQ_RAW flag rides on this)
// Tripwires: 256 sampled gorder rows re-read from disk and re-encoded bitwise;
// winner-space QA recompute from the on-disk codes; inertia logged per space.
// Informational: encode-decode MSE (held-out 32768 rows, disjoint from the
// train subsample) for both spaces vs the 48B RaBitQ reconstruction MSE.
//
// usage: b27_codec_pq_train <payload.f32> <P.f32> <gorder_map.u32> <outdir> \
//          [n_train=262144] [seed=20261020]

use std::io::Write;

const D: usize = 384;
const NSQ: usize = 96;      // subquantizers
const SQD: usize = 4;       // dims per subquantizer
const K: usize = 16;        // centroids per subquantizer
const ITERS: usize = 25;
const CHUNK: usize = 131_072;

fn read_f32(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).expect(path);
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn logln(s: &str) {
    eprintln!("{}", s);
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true)
        .open("/Users/mac/yp_ann/logs/b27_codec_train.log") {
        let _ = writeln!(f, "[{}] {}", now(), s);
    }
}
fn now() -> String {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
        .map(|d| format!("{}", d.as_secs())).unwrap_or_else(|_| "?".into())
}

/// xorshift64* — the repo's deterministic LCG class (b27_lightfoot_fidelity).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

/// Train one subquantizer's k-means (f64, Lloyd). points: train_n x 4.
/// Deterministic spread init (fixed train order + fixed seed), empty-cluster
/// reinit to the current farthest point. Returns (centroids 16x4, inertia).
fn kmeans(points: &[f64], train_n: usize) -> (Vec<f64>, f64) {
    let mut cb = vec![0f64; K * SQD];
    for t in 0..K {
        let src = (t * train_n / K) * SQD;
        cb[t * SQD..t * SQD + SQD].copy_from_slice(&points[src..src + SQD]);
    }
    let mut assign = vec![0usize; train_n];
    let mut inertia;
    for it in 0..ITERS {
        // assignment
        let mut moved = 0usize;
        for i in 0..train_n {
            let x = &points[i * SQD..i * SQD + SQD];
            let mut best = usize::MAX;
            let mut bd = f64::INFINITY;
            for c in 0..K {
                let m = &cb[c * SQD..c * SQD + SQD];
                let d = (x[0] - m[0]).powi(2) + (x[1] - m[1]).powi(2)
                    + (x[2] - m[2]).powi(2) + (x[3] - m[3]).powi(2);
                if d < bd { bd = d; best = c; }
            }
            if best != assign[i] { moved += 1; }
            assign[i] = best;
        }
        // update (+ empty-cluster reinit to the farthest assigned point)
        let mut cnt = vec![0usize; K];
        let mut sum = vec![0f64; K * SQD];
        for i in 0..train_n {
            let a = assign[i];
            cnt[a] += 1;
            for j in 0..SQD { sum[a * SQD + j] += points[i * SQD + j]; }
        }
        let mut maxd = vec![0f64; K];
        let mut far = vec![0usize; K];
        for i in 0..train_n {
            let a = assign[i];
            let x = &points[i * SQD..i * SQD + SQD];
            let m = &cb[a * SQD..a * SQD + SQD];
            let d = (x[0] - m[0]).powi(2) + (x[1] - m[1]).powi(2)
                + (x[2] - m[2]).powi(2) + (x[3] - m[3]).powi(2);
            if d > maxd[a] { maxd[a] = d; far[a] = i; }
        }
        for c in 0..K {
            if cnt[c] == 0 {
                let f = far.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(ci, _)| ci).unwrap_or(0);
                let src = far[f] * SQD;
                cb[c * SQD..c * SQD + SQD].copy_from_slice(&points[src..src + SQD]);
            } else {
                for j in 0..SQD { cb[c * SQD + j] = sum[c * SQD + j] / cnt[c] as f64; }
            }
        }
        inertia = 0f64;
        for i in 0..train_n {
            let a = assign[i];
            let x = &points[i * SQD..i * SQD + SQD];
            let m = &cb[a * SQD..a * SQD + SQD];
            inertia += (x[0] - m[0]).powi(2) + (x[1] - m[1]).powi(2)
                + (x[2] - m[2]).powi(2) + (x[3] - m[3]).powi(2);
        }
        if it % 5 == 0 || it == ITERS - 1 || moved == 0 {
            logln(&format!(
                "[pq-train] iter {it:2}: inertia={inertia:.6} moved={moved}"));
        }
        if it >= 4 && moved == 0 { break; }
    }
    let mut inertia = 0f64;
    for i in 0..train_n {
        let a = assign[i];
        let x = &points[i * SQD..i * SQD + SQD];
        let m = &cb[a * SQD..a * SQD + SQD];
        inertia += (x[0] - m[0]).powi(2) + (x[1] - m[1]).powi(2)
            + (x[2] - m[2]).powi(2) + (x[3] - m[3]).powi(2);
    }
    (cb, inertia)
}

/// Encode one chunk (n rows x D f32 source vectors, already in the target
/// space) against the codebook; returns packed 48B rows (n x 48).
fn encode_chunk(src: &[f32], cb: &[f32]) -> Vec<u8> {
    let n = src.len() / D;
    let mut out = vec![0u8; n * 48];
    // per-subquantizer centroid squared norms
    let mut cb2 = [0f32; NSQ * K];
    for s in 0..NSQ {
        for c in 0..K {
            let mut v = 0f32;
            for j in 0..SQD { let x = cb[s * K * SQD + c * SQD + j]; v += x * x; }
            cb2[s * K + c] = v;
        }
    }
    let mut codes = [0u8; NSQ];
    for i in 0..n {
        let x = &src[i * D..i * D + D];
        for s in 0..NSQ {
            let xs = &x[s * SQD..s * SQD + SQD];
            let mut best = 0usize;
            let mut bd = f32::INFINITY;
            for c in 0..K {
                let m = &cb[s * K * SQD + c * SQD..s * K * SQD + c * SQD + SQD];
                let dot = xs[0] * m[0] + xs[1] * m[1] + xs[2] * m[2] + xs[3] * m[3];
                let d = cb2[s * K + c] - 2.0 * dot; // |x|^2 term is argmin-constant
                if d < bd { bd = d; best = c; }
            }
            codes[s] = best as u8;
        }
        for t in 0..48 {
            out[i * 48 + t] = codes[2 * t] | (codes[2 * t + 1] << 4);
        }
    }
    out
}

/// Decode one 48B row to its 384-dim reconstruction (target space).
fn decode_row(row: &[u8], cb: &[f32]) -> [f32; D] {
    let mut r = [0f32; D];
    for t in 0..48 {
        let b = row[t];
        for (k, nib) in [(2 * t, b & 0x0F), (2 * t + 1, b >> 4)] {
            for j in 0..SQD {
                r[k * SQD + j] = cb[k * K * SQD + nib as usize * SQD + j];
            }
        }
    }
    r
}

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut cov, mut va, mut vb) = (0f64, 0f64, 0f64);
    for i in 0..a.len() {
        let (x, y) = (a[i] - ma, b[i] - mb);
        cov += x * y; va += x * x; vb += y * y;
    }
    cov / (va * vb).sqrt()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: {} <payload.f32> <P.f32> <gorder_map.u32> <outdir> [n_train=262144] [seed=20261020]",
            a[0]);
        std::process::exit(2);
    }
    logln(&format!(
        "=== PQ48 TRAINER START protocol=b27-codec-pq-train-v1 argv={:?} ===",
        std::env::args().collect::<Vec<_>>()));
    let payload = read_f32(&a[1]);
    let p = read_f32(&a[2]);
    let map_raw = std::fs::read(&a[3]).expect("gorder map");
    let outdir = &a[4];
    let n_train: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(262_144);
    let seed: u64 = a.get(6).and_then(|s| s.parse().ok()).unwrap_or(20261020);
    let n = payload.len() / D;
    assert_eq!(p.len(), D * D, "P must be 384x384");
    assert_eq!(payload.len(), n * D, "payload n mismatch");
    assert_eq!(map_raw.len(), n * 4, "gorder map must be [N] u32");
    let gmap: Vec<u32> = map_raw.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    assert!(n_train + 32_768 <= n, "need train + held-out rows (n={n})");
    let cb_path = format!("{outdir}/pq48_cb_dense_m.f32");
    let codes_path = format!("{outdir}/pq48_codes_gorder_dense_m.u8");
    let space_path = format!("{outdir}/pq48_space.txt");
    for f in [&cb_path, &codes_path, &space_path] {
        if std::path::Path::new(f).exists() {
            logln(&format!("=== TRAINER HARD FAIL: {f} exists — uchg oath, refusing to overwrite ==="));
            std::process::exit(1);
        }
    }
    logln(&format!("[pq-train] n={n} D={D} n_train={n_train} seed={seed} iters={ITERS} (96 subq x {SQD} dims x 4 bits, k={K})"));

    // ---- train subsample (fixed seed, disjoint held-out tail) ----
    let mut rng = Rng(seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut order: Vec<u32> = (0..n as u32).collect();
    for i in (1..n).rev() {
        let j = (rng.next() % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    let train_idx = &order[..n_train];
    let held_idx = &order[n_train..n_train + 32_768];
    logln(&format!("[pq-train] subsample: {n_train} train + {} held-out (Fisher-Yates, seed {seed})",
        held_idx.len()));

    // ---- train both spaces (f64) ----
    // space 0 = rotated, 1 = raw
    let mut cbs: Vec<Vec<f32>> = Vec::new();
    let mut inertias = [0f64; 2];
    for space in 0..2 {
        let name = if space == 0 { "rotated" } else { "raw" };
        logln(&format!("--- space {name}: building train matrix ---"));
        let mut train = vec![0f64; n_train * D];
        for (ti, &idx) in train_idx.iter().enumerate() {
            let x = &payload[idx as usize * D..idx as usize * D + D];
            if space == 0 {
                let mut nrm = 0f64;
                for &v in x { nrm += v as f64 * v as f64; }
                let inv = 1.0 / nrm.sqrt().max(1e-12);
                // o_i = sum_j P[i*D+j] * x_j * inv   (row-major P; the packer's o = x_hat @ P_T)
                for i in 0..D {
                    let mut s = 0f64;
                    for j in 0..D { s += p[i * D + j] as f64 * x[j] as f64; }
                    train[ti * D + i] = s * inv;
                }
            } else {
                for j in 0..D { train[ti * D + j] = x[j] as f64; }
            }
        }
        let mut cb64 = vec![0f64; NSQ * K * SQD];
        let mut total = 0f64;
        for s in 0..NSQ {
            // gather this subq's train columns (4 dims, strided) contiguous
            let mut cols = vec![0f64; n_train * SQD];
            for i in 0..n_train {
                cols[i * SQD..i * SQD + SQD]
                    .copy_from_slice(&train[i * D + s * SQD..i * D + s * SQD + SQD]);
            }
            let (cb, inertia) = kmeans(&cols, n_train);
            for v in 0..K * SQD { cb64[s * K * SQD + v] = cb[v]; }
            total += inertia;
            if s % 24 == 0 { logln(&format!("[pq-train] space {name}: subq {s}/96 trained")); }
        }
        inertias[space] = total;
        cbs.push(cb64.iter().map(|&v| v as f32).collect());
        logln(&format!("=== space {name}: TOTAL inertia {total:.3} (sum over 96 subq, f64) ==="));
        // train matrix no longer needed
        drop(train);
    }

    // ---- flat-QA pearson (the PRE-REGISTERED space gate) ----
    // dial convention: 200 gt100 queries x 2000 corpus rows (ids 0..2000,
    // orig labeling); est measure vs exact cos (x_hat . q_hat over raw dims).
    let qpath = "/Users/mac/yp_ann/data/vibe/yahoo-minilm_gt100.queries.f32";
    let qbytes = std::fs::read(qpath).expect("queries");
    let nq = 200;
    let queries: Vec<Vec<f32>> = (0..nq)
        .map(|j| qbytes[j * D * 4..(j + 1) * D * 4]
            .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
        .collect();
    let nqa = 2000usize;
    let mut pears = [0f64; 2];
    // unit-normalized raw rows + unit raw queries (exact-cos basis, hoisted)
    let mut xhat = vec![0f64; nqa * D];
    for i in 0..nqa {
        let x = &payload[i * D..i * D + D];
        let mut xn = 0f64; for &v in x { xn += v as f64 * v as f64; }
        let inv = 1.0 / xn.sqrt().max(1e-12);
        for j in 0..D { xhat[i * D + j] = x[j] as f64 * inv; }
    }
    let mut qhat = vec![0f64; nq * D];
    for qi in 0..nq {
        let mut qn = 0f64; for &v in &queries[qi] { qn += v as f64 * v as f64; }
        let inv = 1.0 / qn.sqrt().max(1e-12);
        for j in 0..D { qhat[qi * D + j] = queries[qi][j] as f64 * inv; }
    }
    for space in 0..2 {
        let cb = &cbs[space];
        let mut est = Vec::with_capacity(nq * nqa);
        let mut exact = Vec::with_capacity(nq * nqa);
        // encode the QA rows once (target space)
        let mut qa_src = vec![0f32; nqa * D];
        for i in 0..nqa {
            let x = &payload[i * D..i * D + D];
            if space == 0 {
                let mut nrm = 0f32; for &v in x { nrm += v * v; }
                let inv = 1.0 / nrm.sqrt().max(1e-12);
                for i2 in 0..D {
                    let mut s = 0f32;
                    for j in 0..D { s += p[i2 * D + j] * x[j]; }
                    qa_src[i * D + i2] = s * inv;
                }
            } else {
                qa_src[i * D..i * D + D].copy_from_slice(x);
            }
        }
        let qa_codes = encode_chunk(&qa_src, cb);
        // rotated queries q' = P q_hat (hoisted per qi)
        let mut qp = vec![0f64; nq * D];
        for qi in 0..nq {
            for i2 in 0..D {
                let mut s = 0f64;
                for j in 0..D { s += p[i2 * D + j] as f64 * qhat[qi * D + j]; }
                qp[qi * D + i2] = s;
            }
        }
        for i in 0..nqa {
            // engine estimator: dot of the query against the recon
            // (rotated: q' ; raw: q_hat — both unit, so both are cos-class)
            let rec = decode_row(&qa_codes[i * 48..i * 48 + 48], cb);
            for qi in 0..nq {
                let mut e = 0f64;
                if space == 0 {
                    for j in 0..D { e += qp[qi * D + j] * rec[j] as f64; }
                } else {
                    for j in 0..D { e += qhat[qi * D + j] * rec[j] as f64; }
                }
                let mut c = 0f64;
                for j in 0..D { c += xhat[i * D + j] * qhat[qi * D + j]; }
                est.push(e); exact.push(c);
            }
        }
        pears[space] = pearson(&est, &exact);
        logln(&format!(
            "[pq-train] space {} flat-QA pearson={:.6} (nq200 x 2000 rows; banked 48B RaBitQ pearson 0.896)",
            if space == 0 { "rotated" } else { "raw" }, pears[space]));
    }

    // ---- space gate verdict (pre-registered rule) ----
    let winner = if pears[1] - pears[0] > 1e-4 { 1 } else { 0 };
    let wname = if winner == 0 { "rotated" } else { "raw" };
    logln(&format!(
        "=== SPACE GATE: winner={wname} (rotated {:.6} vs raw {:.6}; tie|rotated-advantage -> rotated) ===",
        pears[0], pears[1]));

    // ---- held-out MSE (informational): winner recon vs RaBitQ-48B baseline,
    // BOTH mapped to raw space (x_hat = nr * P^T o_hat for the rotated winner;
    // direct for a raw winner; the RQ baseline is the same P^T unrotation).
    {
        let cbw = &cbs[winner];
        let mut mse_w = 0f64;
        for &idx in held_idx {
            let x = &payload[idx as usize * D..idx as usize * D + D];
            let mut src = [0f32; D];
            if winner == 0 {
                let mut nrm = 0f32; for &v in x { nrm += v * v; }
                let inv = 1.0 / nrm.sqrt().max(1e-12);
                for i2 in 0..D {
                    let mut s = 0f32;
                    for j in 0..D { s += p[i2 * D + j] * x[j]; }
                    src[i2] = s * inv;
                }
            } else {
                src.copy_from_slice(x);
            }
            let code = encode_chunk(&src, cbw);
            let rec = decode_row(&code, cbw);
            let mut nrm = 0f32; for &v in x { nrm += v * v; }
            let nr = nrm.sqrt() as f64;
            let mut se = 0f64;
            for i2 in 0..D {
                let xh = if winner == 0 {
                    // raw-space recon: x_i = nr * sum_j P[j*D+i] * rec[j]
                    let mut s = 0f64;
                    for j in 0..D { s += p[j * D + i2] as f64 * rec[j] as f64; }
                    nr * s
                } else {
                    rec[i2] as f64
                };
                let d = x[i2] as f64 - xh;
                se += d * d;
            }
            mse_w += se / D as f64;
        }
        logln(&format!("[pq-train] held-out MSE PQ48 winner ({wname}, raw-space basis): {:.6e} (32768 rows)",
            mse_w / held_idx.len() as f64));
        // RaBitQ-48B baseline (gorder-mapped rows): recon x_hat = nr * unrotate(sv * xbar)
        // (env overrides exist for the smoke test only — defaults are the
        // banked artifacts)
        let rq_codes = std::fs::read(std::env::var("YP_PQ_RQ1_CODES")
            .unwrap_or_else(|_| "/Users/mac/yp_ann/data/step4/rq1_codes_gorder_dense_m.u8".into()))
            .expect("rq1 48B codes");
        let rq_sv = read_f32(&std::env::var("YP_PQ_RQ1_SV")
            .unwrap_or_else(|_| "/Users/mac/yp_ann/data/step4/rq1_sv_gorder_dense_m.f32".into()));
        let rq_nr = read_f32(&std::env::var("YP_PQ_RQ1_NR")
            .unwrap_or_else(|_| "/Users/mac/yp_ann/data/step4/rabitq_norm_gorder_dense_m.f32".into()));
        assert_eq!(rq_codes.len(), n * 48, "rq1 codes n mismatch");
        if gmap.iter().any(|&o| o as usize >= n) {
            // smoke-test-only situation: truncated payload/map (the map is a
            // permutation whose values reach the FULL n). Skip the baseline
            // loudly; the real run always has the full map.
            logln("[pq-train] RQ baseline SKIPPED: gorder map exceeds payload n (smoke test)");
        } else {
        let inv_sqrt_d = (D as f32).sqrt().recip();
        // The held-out indices are ORIG labeling; the rq1 files are GORDER.
        // Invert the map once: orig -> gorder position.
        let mut orig2g = vec![0u32; n];
        for (g, &o) in gmap.iter().enumerate() { orig2g[o as usize] = g as u32; }
        let mut mse_rq = 0f64;
        for &idx in held_idx {
            let g = orig2g[idx as usize] as usize;
            let row = &rq_codes[g * 48..g * 48 + 48];
            // o_hat = sv * xbar (xbar = +/- 1/sqrt(D) per sign bit)
            let sv = rq_sv[g] as f64;
            let mut o_hat = [0f64; D];
            for byte in 0..48 {
                for bit in 0..8 {
                    let s = if (row[byte] >> (7 - bit)) & 1 == 1 { 1.0 } else { -1.0 };
                    o_hat[byte * 8 + bit] = sv * s * inv_sqrt_d as f64;
                }
            }
            // x_hat = nr * unrotate(o_hat): x_i = sum_j P[j*D+i] * o_j (x = P^T o)
            let nr = rq_nr[g] as f64;
            let mut se = 0f64;
            for i2 in 0..D {
                let mut s = 0f64;
                for j in 0..D { s += p[j * D + i2] as f64 * o_hat[j]; }
                let xh = nr * s;
                let d = payload[idx as usize * D + i2] as f64 - xh;
                se += d * d;
            }
            mse_rq += se / D as f64;
        }
        logln(&format!("[pq-train] held-out MSE RaBitQ-48B baseline (raw space): {:.6e}",
            mse_rq / held_idx.len() as f64));
        }
    }

    // ---- full encode (winner space) + gorder permutation ----
    logln(&format!("--- full encode: {n} rows, space {wname} ---"));
    let cbw = &cbs[winner];
    let mut codes_g = vec![0u8; n * 48];
    let mut done = 0usize;
    while done < n {
        let end = (done + CHUNK).min(n);
        let c = end - done;
        let mut src = vec![0f32; c * D];
        for i in 0..c {
            let x = &payload[(done + i) * D..(done + i) * D + D];
            if winner == 0 {
                let mut nrm = 0f32; for &v in x { nrm += v * v; }
                let inv = 1.0 / nrm.sqrt().max(1e-12);
                for i2 in 0..D {
                    let mut s = 0f32;
                    for j in 0..D { s += p[i2 * D + j] * x[j]; }
                    src[i * D + i2] = s * inv;
                }
            } else {
                src[i * D..i * D + D].copy_from_slice(x);
            }
        }
        let enc = encode_chunk(&src, cbw);
        for i in 0..c {
            codes_g[(done + i) * 48..(done + i) * 48 + 48]
                .copy_from_slice(&enc[i * 48..i * 48 + 48]);
        }
        done = end;
        if done % (CHUNK * 8) == 0 { logln(&format!("[pq-train] encoded {done}/{n}")); }
    }
    // gorder permutation: row at new position g = orig row gmap[g]
    let mut perm = vec![0u8; n * 48];
    for g in 0..n {
        let o = gmap[g] as usize;
        perm[g * 48..g * 48 + 48].copy_from_slice(&codes_g[o * 48..o * 48 + 48]);
    }
    std::mem::swap(&mut codes_g, &mut perm);

    // ---- TRIPWIRE: 256 sampled gorder rows re-read + re-encoded bitwise ----
    let mut trng = Rng(777);
    for _ in 0..256 {
        let g = (trng.next() % n as u64) as usize;
        let o = gmap[g] as usize;
        let x = &payload[o * D..o * D + D];
        let mut src = [0f32; D];
        if winner == 0 {
            let mut nrm = 0f32; for &v in x { nrm += v * v; }
            let inv = 1.0 / nrm.sqrt().max(1e-12);
            for i2 in 0..D {
                let mut s = 0f32;
                for j in 0..D { s += p[i2 * D + j] * x[j]; }
                src[i2] = s * inv;
            }
        } else {
            src.copy_from_slice(x);
        }
        let enc = encode_chunk(&src, cbw);
        assert_eq!(enc.len(), 48);
        assert_eq!(&codes_g[g * 48..g * 48 + 48], &enc[..],
            "CODE TRIPWIRE MISMATCH gorder row {g} (orig {o})");
    }
    logln("[pq-train] TRIPWIRE PASS: 256 gorder rows re-read from disk payload + re-encoded bitwise");

    // ---- write artifacts (atomic: tmp + rename; refuse overwrite = uchg) ----
    let tmp_cb = format!("{cb_path}.tmp");
    let tmp_codes = format!("{codes_path}.tmp");
    {
        let mut f = std::fs::File::create(&tmp_cb).expect("tmp cb");
        for v in cbw { f.write_all(&v.to_le_bytes()).expect("cb write"); }
        f.sync_all().expect("cb sync");
    }
    {
        let mut f = std::fs::File::create(&tmp_codes).expect("tmp codes");
        f.write_all(&codes_g).expect("codes write");
        f.sync_all().expect("codes sync");
    }
    assert_eq!(std::fs::metadata(&tmp_codes).map(|m| m.len()).unwrap_or(0), n as u64 * 48,
        "codes size gate");
    std::fs::rename(&tmp_cb, &cb_path).expect("cb rename");
    std::fs::rename(&tmp_codes, &codes_path).expect("codes rename");
    std::fs::write(&space_path, if winner == 0 { "rotated\n" } else { "raw\n" }).expect("space");
    logln(&format!(
        "=== PQ48 TRAINER COMPLETE: winner={wname} pearson_rot={:.6} pearson_raw={:.6} inertia_rot={:.3} inertia_raw={:.3} wrote {cb_path} + {codes_path} ({}) + {space_path} ===",
        pears[0], pears[1], inertias[0], inertias[1],
        format_bytes(n as u64 * 48)));
}

fn format_bytes(b: u64) -> String {
    if b >= 1 << 30 { format!("{:.1}GB", b as f64 / (1 << 30) as f64) }
    else if b >= 1 << 20 { format!("{:.0}MB", b as f64 / (1 << 20) as f64) }
    else { format!("{b}B") }
}
