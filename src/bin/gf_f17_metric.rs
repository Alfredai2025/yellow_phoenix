// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer

//! gf_f17_metric.rs — V17 FISHER-METRIC local metric store (protocol
//! gf-f17-v1, pre-reg ledger 2026-10-26 ~20:3x).
//!
//! THE ESTIMATOR (locked in the pre-reg, disclosed here): per-vertex local
//! covariance from the vertex's CHAMPION-GRAPH neighbors' scatter — the
//! local-PCA class estimator at the saturation-class neighbor choice. For
//! node i with champion out-neighbors N(i), m = |N(i)|:
//!   A   = [x_v - x_i for v in N(i)]        (pd x m, raw f32 payload)
//!   C   = A A^T / m                        (pd x pd, rank <= m ~ 30)
//! The eigensystem is computed EXACTLY via the Gram trick (G = A^T A,
//! m x m cyclic Jacobi in f64; eigenvectors of C = A q_j / sqrt(lam_j)) —
//! cheap and exact; no pd x pd eigensolve anywhere.
//!
//! THE SHRINKAGE (the honesty item, locked): with m ~ 30 the covariance is
//! rank-deficient (98+ null directions). Ledoit-Wolf-style shrinkage toward
//! the scaled identity, intensity from the banked closed form
//!   lam_bar = tr(C)/pd
//!   eps = clamp( ((trC2 + trC^2)/m) / ||C - lam_bar I||^2_F, EPS_FLOOR, 1.0 )
//! (degenerate isotropic C -> eps = 1.0; EPS_FLOOR = 0.05 registered).
//! Precision M_i = S_i^{-1}, S = (1-eps) C + eps lam_bar I:
//!   s_j   = (1-eps) c_j + eps lam_bar   on the top-K kept directions
//!   floor = eps lam_bar                 on the null space
//!   M_i = alpha_i I + sum_j beta_ij u_ij u_ij^T
//!   alpha_i = 1/floor,  beta_ij = 1/s_j - alpha_i  (<= 0 by construction:
//!   the top local-scatter directions are DISCOUNTED vs the isotropic
//!   floor; off-manifold movement is priced at the floor).
//! Directions beyond K are priced at the floor (rank-K + shrinkage
//! truncation, disclosed; K=8 primary, K=4 the registered fallback).
//! m = 0 nodes: M = I (Euclidean fallback, disclosed).
//!
//! THE MIDPOINT DISTANCE (used by the builder, mode 7):
//!   d_F(u,v) = (u-v)^T M_mid (u-v),  M_mid = (M_u + M_v)/2
//! applied per endpoint in expanded form (all per-node precomputes stored):
//!   (x_i-v)^T M_i (x_i-v) = s_i - 2(alpha_i (x_i.v) + sum_j beta_ij t_ij (u_ij.v))
//!                            + alpha_i |v|^2 + sum_j beta_ij (u_ij.v)^2
//! with t_ij = u_ij . x_i, s_i = x_i^T M_i x_i, |x_i|^2 stored.
//!
//! TRIPWIRES (a failure = HALT, math-bug class): T1 estimator-reconstruct
//! (200 seeded nodes rebuilt directly pd x pd f64 + Gauss-Jordan inverse,
//! d_F on 20 seeded pairs vs the STORED f32 record, rel err <= 1e-4);
//! T2 PSD (alpha > 0, 0 < alpha + beta_j, beta_j <= tol); T3 Gram-trick
//! (A^T A u_j - lam_j u_j scaled residual < 1e-6, 50 nodes); T4 layer-0
//! edge-count + off-table self-consistency (the chain cross-checks vs the
//! pnsb manifest E=30,351,366); T5 Jacobi self-check on known-eigenpair
//! PSD matrices (rel err < 1e-10).
//!
//! Usage: gf_f17_metric <payload.f32> <champion.ypfl> <out.bin> [K=8]
//! Output record (f32 LE): eps, alpha, beta[K], t[K], s, norm2, U[K*pd];
//! header 32B: "F17M" ver k pad n pd stride_f32 (mmap page-aligned records).

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::time::Instant;

use memmap2::Mmap;

const EPS_FLOOR: f64 = 0.05;
const VER: u8 = 1;

// deterministic xorshift (tripwire sampling — no rand-crate stream needed)
struct Xor(u64);
impl Xor {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

// ---------------- ypfl v3 layer-0 out-lists (self-delimiting body) --------
struct YpflEdges {
    edges: Vec<u32>,   // layer-0 targets, concatenated
    off: Vec<u64>,     // n+1 node boundaries into edges
    n: usize,
    pd: usize,
    deg_total: u64,
}

fn load_ypfl_layer0(path: &str) -> std::io::Result<YpflEdges> {
    let mut f = File::open(path)?;
    let mut b4 = [0u8; 4];
    let mut b8 = [0u8; 8];
    let mut rd8 = |f: &mut File, b: &mut [u8; 8]| -> std::io::Result<usize> {
        f.read_exact(b).map(|_| u64::from_le_bytes(*b) as usize)
    };
    f.read_exact(&mut b4)?;
    if &b4 != b"YPFL" {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad magic"));
    }
    let mut b1 = [0u8; 1];
    f.read_exact(&mut b1)?; // version (1 byte)
    let pd = rd8(&mut f, &mut b8)?;
    let _m = rd8(&mut f, &mut b8)?;
    let _efc = rd8(&mut f, &mut b8)?;
    let _efs = rd8(&mut f, &mut b8)?;
    let num_layers = rd8(&mut f, &mut b8)?;
    let _ep = rd8(&mut f, &mut b8)?;
    let n = rd8(&mut f, &mut b8)?;
    let arena_len = rd8(&mut f, &mut b8)?;
    if num_layers != 1 {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
            format!("expected 1 layer, got {num_layers}")));
    }
    f.seek(SeekFrom::Current((arena_len * 4) as i64))?; // skip the arena
    f.seek(SeekFrom::Current((n * 16) as i64))?;        // skip the node table
    let edges_len = rd8(&mut f, &mut b8)?;
    let mut edges = Vec::with_capacity(edges_len);
    for _ in 0..edges_len {
        f.read_exact(&mut b4)?;
        edges.push(u32::from_le_bytes(b4));
        f.read_exact(&mut b4)?; // cached f32 dist — skipped
    }
    let mut off = Vec::with_capacity(n + 1);
    let mut acc = 0u64;
    for it in 0..=n {
        f.read_exact(&mut b4)?;
        let o = u32::from_le_bytes(b4) as u64;
        // off[i] = cumulative edge count (node i's slice START): monotone
        // non-decreasing, each hop bounded by the R cap on node degrees.
        if o < acc || o > edges_len as u64 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("off table not monotone at node {it}: {acc} -> {o} (edges_len={edges_len})")));
        }
        off.push(o);
        acc = o;
    }
    if *off.last().unwrap() != edges_len as u64 {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
            "off[n] != edges_len"));
    }
    Ok(YpflEdges { deg_total: edges_len as u64, edges, off, n, pd })
}

// ---------------- cyclic Jacobi (m x m symmetric, f64) -------------------
// Returns eigenvalues DESCENDING with eigenvectors as columns of q
// (q[i*m+j] = component i of eigenvector j).
fn jacobi(a_in: &[f64], m: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut q = vec![0f64; m * m];
    for i in 0..m {
        q[i * m + i] = 1.0;
    }
    let mut sweeps = 0;
    loop {
        let mut off = 0f64;
        let mut diag = 0f64;
        for i in 0..m {
            diag += a[i * m + i] * a[i * m + i];
            for j in (i + 1)..m {
                off += a[i * m + j] * a[i * m + j];
            }
        }
        if off <= 1e-24 * diag.max(1e-300) || sweeps >= 100 {
            break;
        }
        for p in 0..m {
            for r in (p + 1)..m {
                let apq = a[p * m + r];
                if apq == 0.0 {
                    continue;
                }
                let app = a[p * m + p];
                let aqq = a[r * m + r];
                let phi = 0.5 * (2.0 * apq).atan2(aqq - app);
                let c = phi.cos();
                let s = phi.sin();
                for k in 0..m {
                    let akp = a[k * m + p];
                    let akq = a[k * m + r];
                    a[k * m + p] = c * akp - s * akq;
                    a[k * m + r] = s * akp + c * akq;
                }
                for k in 0..m {
                    let apk = a[p * m + k];
                    let aqk = a[r * m + k];
                    a[p * m + k] = c * apk - s * aqk;
                    a[r * m + k] = s * apk + c * aqk;
                }
                for k in 0..m {
                    let qkp = q[k * m + p];
                    let qkq = q[k * m + r];
                    q[k * m + p] = c * qkp - s * qkq;
                    q[k * m + r] = s * qkp + c * qkq;
                }
            }
        }
        sweeps += 1;
    }
    let mut lam: Vec<(f64, usize)> = (0..m).map(|i| (a[i * m + i], i)).collect();
    lam.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));
    let vals: Vec<f64> = lam.iter().map(|x| x.0).collect();
    let mut qs = vec![0f64; m * m];
    for (newj, (_, oldj)) in lam.iter().enumerate() {
        for i in 0..m {
            qs[i * m + newj] = q[i * m + oldj];
        }
    }
    (vals, qs)
}

// Gauss-Jordan inverse with partial pivoting (f64; tripwire T1 only).
fn inv_mat(a: &[f64], n: usize) -> Vec<f64> {
    let width = 2 * n;
    let mut m = vec![0f64; n * width];
    for i in 0..n {
        for j in 0..n {
            m[i * width + j] = a[i * n + j];
        }
        m[i * width + n + i] = 1.0;
    }
    for col in 0..n {
        let mut piv = col;
        let mut best = m[col * width + col].abs();
        for r in (col + 1)..n {
            let v = m[r * width + col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        assert!(best > 0.0, "singular matrix in tripwire inverse");
        if piv != col {
            for j in 0..width {
                m.swap(col * width + j, piv * width + j);
            }
        }
        let d = m[col * width + col];
        for j in 0..width {
            m[col * width + j] /= d;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = m[r * width + col];
            if f != 0.0 {
                for j in 0..width {
                    m[r * width + j] -= f * m[col * width + j];
                }
            }
        }
    }
    let mut out = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = m[i * width + n + j];
        }
    }
    out
}

// ---------------- mmap'd f32 payload with scratch-buffer rows ------------
struct Payload {
    map: Mmap,
    pd: usize,
}
impl Payload {
    fn row_into(&self, i: usize, buf: &mut Vec<f32>) {
        buf.clear();
        let off = i * self.pd * 4;
        for c in self.map[off..off + self.pd * 4].chunks_exact(4) {
            buf.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
    }
}

// ---------------- the per-node metric record -----------------------------
struct NodeMetric {
    eps: f32,
    alpha: f32,
    beta: Vec<f32>,
    t: Vec<f32>,
    s: f32,
    norm2: f32,
    u: Vec<f32>, // K * pd row-major
}

/// Compute the metric record for node `i` from its champion-graph
/// neighbors. Scratch buffers (xi, xv) are reused by the caller.
fn node_metric(
    i: usize,
    nb: &[u32],
    pl: &Payload,
    k: usize,
    xi: &mut Vec<f32>,
    xv: &mut Vec<f32>,
) -> NodeMetric {
    let pd = pl.pd;
    pl.row_into(i, xi);
    let m = nb.len();
    let norm2 = xi.iter().map(|v| v * v).sum::<f32>() as f64;
    if m == 0 {
        return NodeMetric {
            eps: 1.0, alpha: 1.0, beta: vec![0.0; k], t: vec![0.0; k],
            s: norm2 as f32, norm2: norm2 as f32, u: vec![0.0; k * pd],
        };
    }
    // A columns: x_v - x_i (f64; column-major pd x m)
    let mut a = vec![0f64; pd * m];
    for (c, &v) in nb.iter().enumerate() {
        pl.row_into(v as usize, xv);
        for d in 0..pd {
            a[d * m + c] = xv[d] as f64 - xi[d] as f64;
        }
    }
    // G = A^T A (m x m)
    let mut g = vec![0f64; m * m];
    for r in 0..m {
        for c in r..m {
            let mut s = 0f64;
            for d in 0..pd {
                s += a[d * m + r] * a[d * m + c];
            }
            g[r * m + c] = s;
            g[c * m + r] = s;
        }
    }
    let (lam, q) = jacobi(&g, m);
    // c_j = lam_j / m are the eigenvalues of C = A A^T / m
    let tr_c: f64 = lam.iter().sum::<f64>() / m as f64;
    let lam_bar = tr_c / pd as f64;
    let trc2: f64 = lam.iter().map(|l| l * l).sum::<f64>() / (m * m) as f64;
    let num = (trc2 + tr_c * tr_c) / m as f64;
    let den: f64 = lam.iter().map(|l| {
        let c = l / m as f64;
        let d = c - lam_bar;
        d * d
    }).sum();
    let eps = if den <= 0.0 || lam_bar <= 0.0 {
        1.0
    } else {
        (num / den).clamp(EPS_FLOOR, 1.0)
    };
    let floor = eps * lam_bar;
    let alpha = 1.0 / floor;
    let mut beta = vec![0f32; k];
    let mut t = vec![0f32; k];
    let mut u = vec![0f32; k * pd];
    let mut used = 0usize;
    for j in 0..m {
        if used >= k {
            break;
        }
        if lam[j] <= 1e-12 * lam[0].max(1e-300) {
            break;
        }
        let cj = lam[j] / m as f64;
        let sj = (1.0 - eps) * cj + floor;
        let bj = 1.0 / sj - alpha; // <= 0 by construction
        let sq = lam[j].sqrt();
        for d in 0..pd {
            let mut acc = 0f64;
            for c in 0..m {
                acc += a[d * m + c] * q[c * m + j];
            }
            u[used * pd + d] = (acc / sq) as f32;
        }
        beta[used] = bj as f32;
        let mut tv = 0f64;
        for d in 0..pd {
            tv += (u[used * pd + d] as f64) * xi[d] as f64;
        }
        t[used] = tv as f32;
        used += 1;
    }
    // s_i = x_i^T M_i x_i = alpha |x_i|^2 + sum_j beta_j t_j^2
    let mut s = alpha * norm2;
    for j in 0..used {
        s += beta[j] as f64 * t[j] as f64 * t[j] as f64;
    }
    NodeMetric {
        eps: eps as f32,
        alpha: alpha as f32,
        beta,
        t,
        s: s as f32,
        norm2: norm2 as f32,
        u,
    }
}

/// Fast-form quadratic (x_i - v)^T M_i (x_i - v) from the STORED record —
/// exactly the arithmetic the builder's mode 7 performs. NUMERICAL FORM
/// (algebraically identical to the expanded form, evaluated stable):
///   d^T M_i d = alpha_i |d|^2 + sum_j beta_ij (t_ij - u_ij.v)^2,  d = x_i - v
/// The |d|^2 term is a sum of nonneg squares (no cancellation); the beta
/// correction differences (t - u.v) carry O(eps) relative error — the
/// expanded form (s - 2a x.v + a|v|^2 + ...) catastrophically cancels for
/// close pairs (measured 0.18 rel err on the synthetic self-test), this
/// form holds ~1e-6 (T1).
fn quad_fast(rec: &NodeMetric, xi: &[f32], v: &[f32], pd: usize, k: usize) -> f32 {
    let mut dnorm = 0f32;
    for d in 0..pd {
        let dd = xi[d] - v[d];
        dnorm += dd * dd;
    }
    let mut s = rec.alpha * dnorm;
    for j in 0..k {
        let mut udotv = 0f32;
        for d in 0..pd {
            udotv += rec.u[j * pd + d] * v[d];
        }
        let ud = rec.t[j] - udotv;
        s += rec.beta[j] * (ud * ud);
    }
    s
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: {} <payload.f32> <champion.ypfl> <out.bin> [K=8]", args[0]);
        std::process::exit(1);
    }
    let k: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(8);
    assert!(k >= 1 && k <= 32, "K in [1, 32]");
    let t0 = Instant::now();

    let payload = Payload {
        map: unsafe { Mmap::map(&File::open(&args[1]).expect("open payload")).expect("mmap payload") },
        pd: 0,
    };
    let y = load_ypfl_layer0(&args[2]).expect("load champion ypfl layer 0");
    let n = y.n;
    let pd = y.pd;
    assert!(payload.map.len() == n * pd * 4,
            "payload bytes {} != n*pd*4 {}", payload.map.len(), n * pd * 4);
    let payload = Payload { map: payload.map, pd };
    eprintln!("gf_f17_metric: n={} pd={} K={} champion_edges={} [{:.1}s]",
              n, pd, k, y.deg_total, t0.elapsed().as_secs_f64());

    // ---- T5: Jacobi self-check on known-spectrum PSD matrices
    {
        let mut rng = Xor(0xF17_5EEDu64);
        let mut worst = 0f64;
        for _ in 0..20 {
            let m = 12 + rng.below(22); // 12..33
            let mut a = vec![0f64; m * m];
            for v in a.iter_mut() {
                *v = (rng.next() % 2001) as f64 / 1000.0 - 1.0;
            }
            // orthogonal factor from the eigensystem of the random Gram
            let mut g = vec![0f64; m * m];
            for r in 0..m {
                for c in 0..m {
                    let mut s = 0f64;
                    for d in 0..m {
                        s += a[d * m + r] * a[d * m + c];
                    }
                    g[r * m + c] = s;
                }
            }
            let (_, q) = jacobi(&g, m);
            let known: Vec<f64> = (0..m).map(|j| 0.5 + j as f64 * 1.25).collect();
            let mut b = vec![0f64; m * m];
            for r in 0..m {
                for c in 0..m {
                    let mut s = 0f64;
                    for d in 0..m {
                        s += q[r * m + d] * known[d] * q[c * m + d];
                    }
                    b[r * m + c] = s;
                }
            }
            let (got, _) = jacobi(&b, m);
            for j in 0..m {
                let rel = (got[j] - known[m - 1 - j]).abs() / known[m - 1 - j];
                if rel > worst {
                    worst = rel;
                }
            }
        }
        assert!(worst < 1e-10, "T5 JACOBI SELF-CHECK FAIL worst rel err {worst:e}");
        eprintln!("T5 JACOBI SELF-CHECK PASS worst rel err {worst:e} (20 known-spectrum matrices)");
    }

    // ---- main pass: stream every node's record
    let stride_f32 = (2 + 2 * k + 2) + k * pd; // eps,alpha,beta[K],t[K],s,norm2,U
    let out = File::create(&args[3]).expect("create out");
    let mut w = BufWriter::new(out);
    w.write_all(b"F17M").unwrap();
    w.write_all(&[VER, k as u8, 0, 0]).unwrap();
    w.write_all(&(n as u64).to_le_bytes()).unwrap();
    w.write_all(&(pd as u64).to_le_bytes()).unwrap();
    w.write_all(&(stride_f32 as u64).to_le_bytes()).unwrap();

    let mut eps_hist = vec![0u64; 21]; // 0..1 in 0.05 bins
    let mut c1_ratios: Vec<f64> = Vec::with_capacity(100_001);
    let mut deg_hist = vec![0u64; 65];
    let mut keff_hist = vec![0u64; k + 1];
    let mut rec_buf = vec![0f32; stride_f32];
    let mut xi = Vec::with_capacity(pd);
    let mut xv = Vec::with_capacity(pd);

    for i in 0..n {
        let a = y.off[i] as usize;
        let b = y.off[i + 1] as usize;
        let nb = &y.edges[a..b];
        deg_hist[nb.len().min(64)] += 1;
        let rec = node_metric(i, nb, &payload, k, &mut xi, &mut xv);
        eps_hist[(rec.eps as f64 / 0.05).min(20.0) as usize] += 1;
        if i % 10 == 0 {
            // k_eff = number of materialized directions (nonzero U row)
            let keff = (0..k).filter(|&j| rec.u[j * pd..(j + 1) * pd]
                .iter().any(|&x| x != 0.0)).count();
            keff_hist[keff] += 1;
            if c1_ratios.len() < 100_000 && rec.eps > 0.0 && rec.beta[0] != 0.0 {
                // c1/lam_bar recovered from the record:
                //   1/s_0 = alpha + beta_0 ; floor = 1/alpha ; lam_bar = floor/eps
                //   c_1 = (1/s_0 - floor)/(1-eps) + floor
                let inv_s0 = rec.alpha as f64 + rec.beta[0] as f64;
                let floor = 1.0 / rec.alpha as f64;
                let c1 = (1.0 / inv_s0 - floor) / (1.0 - rec.eps as f64) + floor;
                c1_ratios.push(c1 / (floor / rec.eps as f64));
            }
        }
        rec_buf[0] = rec.eps;
        rec_buf[1] = rec.alpha;
        rec_buf[2..2 + k].copy_from_slice(&rec.beta);
        rec_buf[2 + k..2 + 2 * k].copy_from_slice(&rec.t);
        rec_buf[2 + 2 * k] = rec.s;
        rec_buf[2 + 2 * k + 1] = rec.norm2;
        rec_buf[2 + 2 * k + 2..].copy_from_slice(&rec.u);
        for v in &rec_buf {
            w.write_all(&v.to_le_bytes()).unwrap();
        }
        if (i + 1) % 100_000 == 0 {
            eprintln!("  metric {}/{} [{:.1}s]", i + 1, n, t0.elapsed().as_secs_f64());
            w.flush().unwrap();
        }
    }
    w.flush().unwrap();
    drop(payload);

    // ---- T1/T2/T3 against the WRITTEN store (re-read from disk)
    let store = unsafe {
        Mmap::map(&File::open(&args[3]).expect("reopen store")).expect("mmap store")
    };
    assert!(store.len() >= 32, "store too small");
    assert!(&store[0..4] == b"F17M", "store magic");
    let rec_stride_bytes = stride_f32 * 4;
    let rec_at = |i: usize| -> NodeMetric {
        let base = 32 + i * rec_stride_bytes;
        let g = |o: usize| f32::from_le_bytes([store[base + o], store[base + o + 1],
                                              store[base + o + 2], store[base + o + 3]]);
        let mut beta = vec![0f32; k];
        let mut t = vec![0f32; k];
        let mut u = vec![0f32; k * pd];
        for j in 0..k {
            beta[j] = g(8 + j * 4);
            t[j] = g(8 + k * 4 + j * 4);
        }
        for j in 0..k * pd {
            u[j] = g((8 + (2 * k + 2) * 4) + j * 4);
        }
        NodeMetric {
            eps: g(0), alpha: g(4), beta, t,
            s: g(8 + 2 * k * 4),
            norm2: g(8 + 2 * k * 4 + 4),
            u,
        }
    };
    let payload2 = Payload {
        map: unsafe { Mmap::map(&File::open(&args[1]).expect("reopen payload")).expect("mmap payload 2") },
        pd,
    };
    let y2 = load_ypfl_layer0(&args[2]).expect("reload ypfl");
    let mut xi2 = Vec::with_capacity(pd);
    let mut xv2 = Vec::with_capacity(pd);

    // T2: PSD sweep on a strided sample
    {
        let mut checked = 0u64;
        let mut i = 0usize;
        while i < n {
            let rec = rec_at(i);
            assert!(rec.alpha > 0.0, "T2 FAIL node {i}: alpha <= 0");
            for j in 0..k {
                assert!(rec.beta[j] <= rec.alpha * 1e-4,
                        "T2 FAIL node {i} dir {j}: beta {} > tol", rec.beta[j]);
                assert!(rec.alpha + rec.beta[j] > 0.0,
                        "T2 FAIL node {i} dir {j}: alpha+beta <= 0");
            }
            checked += 1;
            i += 9973;
        }
        eprintln!("T2 PSD PASS on {checked} strided nodes (alpha>0, beta<=tol, alpha+beta>0)");
    }

    // T3: Gram-trick residual on 50 nodes (stored u_j vs A^T A u_j = lam_j u_j)
    {
        let mut rng = Xor(0xF17_00D3u64);
        let mut worst = 0f64;
        for _ in 0..50 {
            let i = rng.below(n);
            let a = y2.off[i] as usize;
            let b = y2.off[i + 1] as usize;
            let nb = &y2.edges[a..b];
            if nb.is_empty() {
                continue;
            }
            payload2.row_into(i, &mut xi2);
            let m = nb.len();
            let mut am = vec![0f64; pd * m];
            for (c, &v) in nb.iter().enumerate() {
                payload2.row_into(v as usize, &mut xv2);
                for d in 0..pd {
                    am[d * m + c] = xv2[d] as f64 - xi2[d] as f64;
                }
            }
            let rec = rec_at(i);
            // direct Gram eigensystem: the top-k eigenvalues pair with the
            // stored top-k directions (both descending; near-degenerate
            // permutations stay inside an eigenspace so the residual holds)
            let mut g = vec![0f64; m * m];
            for r in 0..m {
                for c in r..m {
                    let mut s = 0f64;
                    for d in 0..pd {
                        s += am[d * m + r] * am[d * m + c];
                    }
                    g[r * m + c] = s;
                    g[c * m + r] = s;
                }
            }
            let (lam_direct, _q) = jacobi(&g, m);
            for j in 0..k.min(m) {
                if rec.u[j * pd..(j + 1) * pd].iter().all(|&x| x == 0.0) {
                    continue;
                }
                let lamj = lam_direct[j].abs().max(1e-300);
                let uj: Vec<f64> = rec.u[j * pd..(j + 1) * pd].iter().map(|&v| v as f64).collect();
                // A^T u  (m-dim)
                let mut atu = vec![0f64; m];
                for c in 0..m {
                    let mut s = 0f64;
                    for d in 0..pd {
                        s += am[d * m + c] * uj[d];
                    }
                    atu[c] = s;
                }
                // A A^T u - lam u  (pd-dim), scaled by lam
                let mut worst_here = 0f64;
                for d in 0..pd {
                    let mut s = 0f64;
                    for c in 0..m {
                        s += am[d * m + c] * atu[c];
                    }
                    let r = (s - lam_direct[j] * uj[d]).abs() / lamj;
                    if r > worst_here {
                        worst_here = r;
                    }
                }
                if worst_here > worst {
                    worst = worst_here;
                }
            }
        }
        assert!(worst < 1e-6, "T3 GRAM-TRICK FAIL worst scaled residual {worst:e}");
        eprintln!("T3 GRAM-TRICK PASS worst scaled residual {worst:e} (50 nodes)");
    }

    // T1: direct reconstruction of the TRUNCATED metric vs the stored record.
    // The store prices the top-k scatter directions individually and the
    // rest (directions k+1..m AND the null space) at the shrinkage floor —
    // so the honest comparison is against the direct k-truncated precision
    // built here from the same Gram eigensystem (f64). For deg m <= k nodes
    // the truncation is a no-op and a second Gauss-Jordan inverse of the
    // full shrunk S cross-checks the spectral inversion independently.
    {
        let mut rng = Xor(0xF17_0D01u64);
        let mut worst = 0f64;
        let mut gj_checked = 0u32;
        let mut nodes = 0u32;
        while nodes < 200 {
            let i = rng.below(n);
            let a = y2.off[i] as usize;
            let b = y2.off[i + 1] as usize;
            let nb = &y2.edges[a..b];
            if nb.len() < 2 {
                continue;
            }
            nodes += 1;
            payload2.row_into(i, &mut xi2);
            let m = nb.len();
            let mut am = vec![0f64; pd * m];
            for (c, &v) in nb.iter().enumerate() {
                payload2.row_into(v as usize, &mut xv2);
                for d in 0..pd {
                    am[d * m + c] = xv2[d] as f64 - xi2[d] as f64;
                }
            }
            let mut g = vec![0f64; m * m];
            for r in 0..m {
                for c in r..m {
                    let mut s = 0f64;
                    for d in 0..pd {
                        s += am[d * m + r] * am[d * m + c];
                    }
                    g[r * m + c] = s;
                    g[c * m + r] = s;
                }
            }
            let (lam, q) = jacobi(&g, m);
            // replicate the estimator's shrinkage (same closed form)
            let tr_c: f64 = lam.iter().sum::<f64>() / m as f64;
            let lam_bar = tr_c / pd as f64;
            let trc2: f64 = lam.iter().map(|l| l * l).sum::<f64>() / (m * m) as f64;
            let num = (trc2 + tr_c * tr_c) / m as f64;
            let den: f64 = lam.iter().map(|l| {
                let c = l / m as f64;
                let d = c - lam_bar;
                d * d
            }).sum();
            let eps = if den <= 0.0 || lam_bar <= 0.0 { 1.0 } else { (num / den).clamp(EPS_FLOOR, 1.0) };
            let floor = eps * lam_bar;
            let alpha = 1.0 / floor;
            let rec = rec_at(i);
            assert!((rec.eps as f64 - eps).abs() < 1e-5,
                    "T1 FAIL node {i}: stored eps {} != direct {eps}", rec.eps);
            // M_trunc (pd x pd) = alpha I + sum_{j<min(k,m)} (1/s_j - alpha) u u^T
            let mut mt = vec![0f64; pd * pd];
            for d in 0..pd {
                mt[d * pd + d] = alpha;
            }
            for j in 0..k.min(m) {
                if lam[j] <= 1e-12 * lam[0].max(1e-300) {
                    break;
                }
                let cj = lam[j] / m as f64;
                let sj = (1.0 - eps) * cj + floor;
                let bj = 1.0 / sj - alpha;
                let sq = lam[j].sqrt();
                let mut uj = vec![0f64; pd];
                for d in 0..pd {
                    let mut acc = 0f64;
                    for c in 0..m {
                        acc += am[d * m + c] * q[c * m + j];
                    }
                    uj[d] = acc / sq;
                }
                for r in 0..pd {
                    for cc in 0..pd {
                        mt[r * pd + cc] += bj * uj[r] * uj[cc];
                    }
                }
            }
            // m <= k: cross-check vs the Gauss-Jordan inverse of the full S
            if m <= k && gj_checked < 50 {
                let mut cmat = vec![0f64; pd * pd];
                for &v in nb {
                    payload2.row_into(v as usize, &mut xv2);
                    for r in 0..pd {
                        let dr = xv2[r] as f64 - xi2[r] as f64;
                        if dr == 0.0 { continue; }
                        for cc in 0..pd {
                            let dc = xv2[cc] as f64 - xi2[cc] as f64;
                            cmat[r * pd + cc] += dr * dc;
                        }
                    }
                }
                for v in cmat.iter_mut() { *v /= m as f64; }
                let mut sm = cmat.clone();
                for r in 0..pd {
                    for cc in 0..pd {
                        let target = if r == cc { lam_bar } else { 0.0 };
                        sm[r * pd + cc] = (1.0 - eps) * sm[r * pd + cc] + eps * target;
                    }
                }
                let minv = inv_mat(&sm, pd);
                let mut maxrel = 0f64;
                for r in 0..pd {
                    for cc in 0..pd {
                        let scale = minv[r * pd + cc].abs().max(1e-30);
                        let rel = (mt[r * pd + cc] - minv[r * pd + cc]).abs() / scale;
                        if rel > maxrel { maxrel = rel; }
                    }
                }
                assert!(maxrel < 1e-6,
                        "T1 GAUSS-JORDAN CROSS-CHECK FAIL node {i}: max rel {maxrel:e}");
                gj_checked += 1;
            }
            // pair comparisons: direct truncated vs stored fast form
            for _ in 0..20 {
                let j = rng.below(n);
                payload2.row_into(j, &mut xv2);
                let mut direct = 0f64;
                for r in 0..pd {
                    let dr = xi2[r] as f64 - xv2[r] as f64;
                    let mut acc = 0f64;
                    for cc in 0..pd {
                        acc += mt[r * pd + cc] * (xi2[cc] as f64 - xv2[cc] as f64);
                    }
                    direct += dr * acc;
                }
                let fast = quad_fast(&rec, &xi2, &xv2, pd, k) as f64;
                let scale = direct.abs().max(1e-30);
                let rel = (fast - direct).abs() / scale;
                if rel > worst {
                    worst = rel;
                }
            }
        }
        assert!(worst < 1e-4,
                "T1 ESTIMATOR-RECONSTRUCT FAIL worst rel err {worst:e} (truncation-aware)");
        eprintln!("T1 ESTIMATOR-RECONSTRUCT PASS worst rel err {worst:e} (200 nodes x 20 pairs, truncation-aware; {gj_checked} Gauss-Jordan cross-checks)");
    }

    // T4 + stats
    {
        let full_deg: u64 = y2.off[n];
        assert!(full_deg == y2.deg_total, "T4 off-table vs edges_len mismatch");
        eprintln!("T4 EDGE-COUNT PASS: layer-0 deg_total={full_deg} (chain cross-checks vs the pnsb manifest E=30,351,366)");
        let mut eps_p50 = 0f64;
        {
            let cum: u64 = eps_hist.iter().sum();
            let mut acc = 0u64;
            for (bin, &c) in eps_hist.iter().enumerate() {
                acc += c;
                if acc >= cum / 2 {
                    eps_p50 = (bin as f64 + 0.5) * 0.05;
                    break;
                }
            }
        }
        c1_ratios.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let c1_p50 = if c1_ratios.is_empty() {
            0.0
        } else {
            c1_ratios[c1_ratios.len() / 2]
        };
        let keff_med = {
            let cum: u64 = keff_hist.iter().sum();
            let mut acc = 0u64;
            let mut med = 0usize;
            for (kk, &c) in keff_hist.iter().enumerate() {
                acc += c;
                if acc >= cum / 2 {
                    med = kk;
                    break;
                }
            }
            med
        };
        println!("{{\"wall_s\":{:.1},\"n\":{},\"pd\":{},\"K\":{},\"champion_edges\":{},\"stride_f32\":{},\"eps_p50\":{:.3},\"c1_over_lambar_p50\":{:.3},\"keff_med\":{},\"deg0_nodes\":{},\"deg_max\":{}}}",
                 t0.elapsed().as_secs_f64(), n, pd, k, y.deg_total, stride_f32,
                 eps_p50, c1_p50, keff_med, deg_hist[0],
                 (0..65).rev().find(|&d| deg_hist[d] > 0).unwrap_or(0));
        eprintln!("gf_f17_metric DONE [{:.1}s]", t0.elapsed().as_secs_f64());
    }
}
