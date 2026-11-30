// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer

//! pq_vamana.rs — Vamana builder over PQ96 codes (2026-10-15, speed program).
//!
//! Adapted from vamana_build.rs (RobustPrune / alpha-RNG, single layer,
//! seeded shuffle, 2 passes fwd+rev) with the distance layer redesigned for
//! asymmetric PQ96-ADC (same LUT math as pq_hnsw.rs PqLut::new):
//!
//!   score(point p, code row c): build lut[g][l] = L2(raw_p[g*4..], cent[g][l])
//!   from the RAW payload row of p, then sum_g lut[g][c_g].
//!   d_code(row_a, row_b)      : sum_g D2[g][a_g][b_g] where
//!   D2[g][a][b] = sum_j (cent[g][a][j]-cent[g][b][j])^2 (98KB, built once).
//!   The alpha-RNG inequality uses D2 for BOTH terms (code-space, internally
//!   consistent — council design).
//!
//! Build scope: the Vamana insertion (2 shuffled passes) runs over the FIRST
//! YP_NBUILD nodes (default 100000). The remaining nodes are ATTACHED in
//! natural order (one greedy + prune + reverse-prune each) so the output
//! graph covers the whole corpus and loads into pq_gate unchanged
//! (pq_gate requires graph n == codes n). YP_NATTACH limits the attach
//! phase (default: all remaining; 0 for a pure-subset determinism build).
//!
//! DETERMINISM: single-threaded, fixed seed 0x5DEECE (same as vamana_build).
//!
//! Output: YPFL v3 (pq_hnsw::load_ypfl loads it with zero changes):
//!   magic "YPFL", ver 3, dim=384, m=R, efc=L, efs=64, num_layers=1,
//!   ep=medoid, n; arena = real payload f32 (streamed); nodes id=i off=i*384;
//!   one layer: edges_len + (to u32, cached f32 = D2 code-space dist) + off.
//!
//! Usage:
//!   pq_vamana <codes.u8> <meta.json> <payload.f32> <out.bin>
//! Env:
//!   YP_NBUILD   (default 100000) — core build subset, first rows
//!   YP_NATTACH  (default all remaining) — attach-phase node count
//!   YP_R        (default 32) — max degree
//!   YP_L        (default 50) — greedy beam
//!   YP_ALPHA_MILLI (default 1200) — RobustPrune alpha * 1000
//!   YP_GF_BUILDQ (GLASSFOOT Stage B G2 moat dial, 2026-10-21): "8" =
//!     SQ8U-class build quantization — ALL build-time distances (greedy
//!     candidate scoring, RobustPrune selection order, and BOTH alpha-RNG
//!     terms) are computed on per-dimension global-affine 8-bit scalar
//!     codes of the raw payload (glass M7's "8-bit for indexing" rule;
//!     symmetric code-code, the glass build style). Per dim j over the
//!     whole corpus: min_j/max_j, scale_j = (max_j-min_j)/255,
//!     code = round((x-min_j)/scale_j); d8(a,b) = sum_j w_j*(ca_j-cb_j)^2
//!     with w_j = scale_j^2 (exact integer diff squares, f32 weight
//!     accumulation). A build-time fidelity canary (pearson of d8 vs
//!     exact f32 L2 over seeded random pairs) is computed and logged at
//!     load. Default OFF = bit-identical current behavior (mode 6 only
//!     exists when this env is set; medoid + YPFL edge-cache dists stay
//!     d_code in ALL modes, unchanged).
//!   YP_PRUNE_MODE (default d2) — alpha-RNG distance terms://!     d2    : both terms via D2 code space (council design)
//!     mixed : d(p,c2) via ADC(raw p), d(c,c2) via D2
//!     adc   : both terms via ADC (lut from raw row)
//!     f32   : selection + both RNG terms via exact payload L2 (raw rows)
//!     f32rng: ADC selection, f32 RNG terms (hybrid)
//!     rabitq1 (BUILDER BLOCK 23, D2): CODE-MATCHED 1-bit construction —
//!       selection AND both RNG terms scored by the m1 RaBitQ estimator
//!       (est_L2 key = nr2 - 2*nr*nr_q*(xbar·q')/sv over the 48B codes),
//!       the same key space the 1-bit walk consumes. Assets via env:
//!       YP_RQ1_CODES/YP_RQ1_SV/YP_RQ1_NORM/YP_RQ1_P (48B codes, [N] sv,
//!       [N] raw norms, 384x384 P). Per construction point the rotated
//!       unit query q' = P @ (raw/|raw|) is prepped ONCE (amortized over
//!       all candidates); each candidate score is 48 popcount-class bytes.
//!   YP_GF_SELECT (GLASSFOOT Stage B2 "beam-collapse", 2026-10-21, council
//!     ruling R3): "h2" = Heuristic2-STYLE selection at the prune step
//!     (glass M7 build recipe / hnswlib getNeighborsByHeuristic2 keep rule,
//!     reimplemented from the PUBLISHED algorithm description in own code —
//!     no verbatim copying; hnswalg.h is MIT but this is a fresh write).
//!     Rule implemented: candidates sorted ascending by d(p,c) (in the active
//!     build distance space); keep c iff for EVERY already-selected s:
//!     d(c,s) > d(c,p)  — i.e. an already-kept neighbor may evict c only if
//!     that neighbor is CLOSER to c than the construction point p is.
//!     Early stop at R keeps. In this selection-order loop that is the
//!     alpha=1 elimination (d(keep,c2) < d(p,c2) -> evict c2), implemented
//!     as its own documented branch; the campaign's alpha dial (default
//!     1.05) is STRICTER than h2, so h2 keeps geometrically diverse edges
//!     the alpha-prune would evict. Distances ride the SAME build space as
//!     the active mode (d8 in YP_GF_BUILDQ=8). Default OFF = bit-identical
//!     current behavior.
//!   YP_GF_PASSES (Stage B2, council R3 "one extra refinement iteration"):
//!     core-pass count for the shuffled fwd/rev insertion loop (default 2,
//!     bit-identical; pass k even = fwd order, odd = rev order). 3 = the
//!     SymphonyQG/NGT N6 t3-4-iteration class one step up.
//! Note: 96x16 PQ codes have a high quantization noise floor; pure code-space
//! pruning over-prunes. f32 modes use the mmap'd payload directly.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::env;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::time::Instant;

use memmap2::Mmap;
use pams::pq_hnsw::{PQ_DIMS, PQ_GROUP_DIMS, PQ_GROUPS, PQ_LEVELS, PqCodes};
use rand::Rng;
use rand::SeedableRng;
use rand::seq::SliceRandom;

// ---------------------------------------------------------------- distances

struct Space {
    codes: PqCodes,      // all n rows (n * ng bytes)
    cents: Vec<f32>,     // [group][level][dim] flat, ng*16*4
    d2: Vec<f32>,       // [g][a][b] = ||cent[g][a] - cent[g][b]||^2, ng*256
    payload: Mmap,      // full corpus payload, n * pd f32
    n: usize,
    /// NATIVEd (b27, 2026-10-21): runtime dims — pd = payload row dim
    /// (resolved from the payload file + codes n; 384 champion, 128 SIFT
    /// native), ng = PQ group count (from the meta centroids table).
    pd: usize,
    ng: usize,
    /// D2 (rabitq1 mode): 1-bit m1 assets; None in every other mode.
    rq1: Option<Rq1>,
    /// RULING N (W2/W3, mode 8 "rqm3"): mean_M3 1-bit voting assets; None
    /// unless YP_PRUNE_MODE=rqm3. Selection AND RNG terms ride the W1-passing
    /// estimator (gf-b-v1 mean_M3 arm); construction keys only, never a
    /// sealed-surface value.
    rqm3: Option<Rqm3>,
    /// G2 moat dial (mode 6): SQ8U-class 8-bit build codes; None unless
    /// YP_GF_BUILDQ=8.
    sq8: Option<Sq8>,
    /// F17 (V17 Fisher-metric mode 7): per-vertex local precision store;
    /// None unless YP_GF_BUILDQ=fisher. See gf_f17_metric.rs for the
    /// estimator + shrinkage disclosure (protocol gf-f17-v1).
    f17: Option<F17>,
}

// ---------------------------------------------------- F17: Fisher metric

/// V17 FISHER-METRIC build space (protocol gf-f17-v1, ledger 2026-10-26
/// ~20:3x): the midpoint local-metric distance
///   d_F(u,v) = (u-v)^T M_mid (u-v),  M_mid = (M_u + M_v)/2
/// over the per-vertex precision store written by gf_f17_metric. Records are
/// mmap'd (4.2GB at K=8 — zero RAM copy); see that bin for the estimator
/// (local covariance from the champion-graph neighbors' scatter, exact
/// Gram-trick eigensystem), the Ledoit-Wolf-style shrinkage, and the
/// tripwire class. The midpoint mean of two PSD precision matrices is PSD
/// but NOT guaranteed a metric — vamana needs no triangle inequality
/// (disclosed in the pre-reg).
struct F17 {
    map: Mmap,
    k: usize,
    pd: usize,
    stride: usize, // bytes per record
    #[allow(dead_code)]
    n: usize,
}

impl F17 {
    fn load(path: &str, expect_n: usize, expect_pd: usize) -> Self {
        let map = unsafe {
            Mmap::map(&File::open(path).expect("open F17 metric store")).expect("mmap F17")
        };
        assert!(map.len() >= 32, "F17 store too small");
        assert!(&map[0..4] == b"F17M", "F17 store bad magic");
        let hdr = |o: usize| u64::from_le_bytes([map[o], map[o + 1], map[o + 2],
                                                 map[o + 3], map[o + 4], map[o + 5],
                                                 map[o + 6], map[o + 7]]) as usize;
        let n = hdr(8);
        let pd = hdr(16);
        let stride = hdr(24) * 4;
        let k = map[5] as usize;
        assert!(n == expect_n && pd == expect_pd,
                "F17 store n/pd {n}/{pd} != payload {expect_n}/{expect_pd}");
        assert!(stride == (2 + 2 * k + 2 + k * pd) * 4, "F17 stride mismatch");
        assert!(map.len() == 32 + n * stride,
                "F17 store truncated: {} bytes != expected {}",
                map.len(), 32 + n * stride);
        F17 { map, k, pd, stride, n }
    }

    /// (x_i - v)^T M_i (x_i - v) in the stored STABLE form (algebraically
    /// identical to the expanded form — see gf_f17_metric.rs for the
    /// cancellation analysis; the |d|^2 term is exact, the beta correction
    /// carries O(eps) relative error):
    ///   d^T M_i d = alpha_i |d|^2 + sum_j beta_ij (t_ij - u_ij.v)^2
    /// All f32, exactly the arithmetic the metric bin's tripwires verified.
    #[inline]
    fn quad(&self, i: usize, xi: &[f32], v: &[f32]) -> f32 {
        let base = unsafe { self.map.as_ptr().add(32 + i * self.stride) };
        let f = |o: usize| -> f32 {
            unsafe { (base.add(o) as *const f32).read_unaligned() }
        };
        let k = self.k;
        let alpha = f(4);
        let pd = self.pd;
        let mut dnorm = 0f32;
        for d in 0..pd {
            let dd = xi[d] - v[d];
            dnorm += dd * dd;
        }
        let mut s = alpha * dnorm;
        for j in 0..k {
            let beta = f(8 + j * 4);
            if beta == 0.0 {
                continue;
            }
            let t = f(8 + k * 4 + j * 4);
            let uj = unsafe {
                std::slice::from_raw_parts(base.add(8 + (2 * k + 2) * 4 + j * pd * 4) as *const f32, pd)
            };
            let mut udotv = 0f32;
            for d in 0..pd {
                udotv += uj[d] * v[d];
            }
            let ud = t - udotv;
            s += beta * (ud * ud);
        }
        s
    }

    /// The midpoint distance d_F(a,b) = (quad(a-side) + quad(b-side)) / 2.
    #[inline]
    fn d(&self, sp: &Space, a: usize, b: usize) -> f32 {
        let ra = sp.raw_row(a);
        let rb = sp.raw_row(b);
        0.5 * (self.quad(a, ra, rb) + self.quad(b, rb, ra))
    }
}

// ---------------------------------------------------- G2: SQ8U build dial

/// SQ8U-class 8-bit scalar build codes (GLASSFOOT Stage B, 2026-10-21).
/// Global-affine per dimension (dataset-level min/scale, NO per-vector
/// norm — the glass SQ8U shape), symmetric code-code distances.
struct Sq8 {
    codes: Vec<u8>, // [N, pd]
    w: Vec<f32>,    // [pd] per-dim scale_j^2
    dsq: Vec<f32>,  // [511] (d+255) -> d^2 for d in [-255,255]
    pd: usize,
    /// fidelity canary result (pearson of d8 vs exact f32), logged + JSON'd.
    pearson: f64,
}

impl Sq8 {
    /// Quantize the whole payload (two streaming passes over the mmap),
    /// then the fidelity canary: pearson of d8 vs exact f32 L2 over
    /// seeded random pairs. Loud about both.
    fn load(sp: &Space) -> Self {
        let (n, pd) = (sp.n, sp.pd);
        let t = Instant::now();
        let mut mn = vec![f32::INFINITY; pd];
        let mut mx = vec![f32::NEG_INFINITY; pd];
        for i in 0..n {
            let r = sp.raw_row(i);
            for j in 0..pd {
                if r[j] < mn[j] { mn[j] = r[j]; }
                if r[j] > mx[j] { mx[j] = r[j]; }
            }
        }
        let mut w = vec![0f32; pd];
        let mut scale = vec![0f32; pd];
        for j in 0..pd {
            let dif = mx[j] - mn[j];
            scale[j] = if dif > 0.0 { dif / 255.0 } else { 0.0 };
            w[j] = scale[j] * scale[j];
        }
        let mut codes = vec![0u8; n * pd];
        for i in 0..n {
            let r = sp.raw_row(i);
            let base = i * pd;
            for j in 0..pd {
                let s = scale[j];
                codes[base + j] = if s > 0.0 {
                    let v = ((r[j] - mn[j]) / s).round();
                    if v < 0.0 { 0 } else if v > 255.0 { 255 } else { v as u8 }
                } else { 0 };
            }
        }
        let mut dsq = vec![0f32; 511];
        for d in 0..511i32 {
            let v = d - 255;
            dsq[d as usize] = (v * v) as f32;
        }
        let mut sq = Sq8 { codes, w, dsq, pd, pearson: 0.0 };
        eprintln!("pq_vamana: GF BUILDQ=8 sq8 codes built n={} pd={} [{:.1}s]",
                  n, pd, t.elapsed().as_secs_f64());
        // ---- fidelity canary: pearson(d8, exact f32 L2) over seeded pairs ----
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x5DEECE);
        let npair = 4096usize;
        let mut xs = Vec::with_capacity(npair);
        let mut ys = Vec::with_capacity(npair);
        for _ in 0..npair {
            let a = rng.random_range(0..n);
            let b = rng.random_range(0..n);
            xs.push(sq.d8(a, b));
            ys.push(sp.d_f32(a, b));
        }
        let pa = xs.iter().map(|v| *v as f64).collect::<Vec<_>>();
        let pb = ys.iter().map(|v| *v as f64).collect::<Vec<_>>();
        let pearson = pearson_f64(&pa, &pb);
        eprintln!("pq_vamana: GF BUILDQ=8 FIDELITY CANARY pearson(d8,f32)={:.5} over {} pairs",
                  pearson, npair);
        sq.pearson = pearson;
        sq
    }

    /// Symmetric code-code distance on the 8-bit build codes.
    #[inline]
    fn d8(&self, a: usize, b: usize) -> f32 {

        let pd = self.pd;
        let ca = &self.codes[a * pd..a * pd + pd];
        let cb = &self.codes[b * pd..b * pd + pd];
        let w = &self.w;
        let dsq = &self.dsq;
        let mut s = 0f32;
        for j in 0..pd {
            let d = ca[j] as i32 - cb[j] as i32;
            s += w[j] * dsq[(d + 255) as usize];
        }
        s
    }
}

/// Pearson correlation over equal-length samples (f64 accumulation).
fn pearson_f64(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    let n = x.len() as f64;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let mut sxy = 0f64;
    let mut sxx = 0f64;
    let mut syy = 0f64;
    for i in 0..x.len() {
        let dx = x[i] - mx;
        let dy = y[i] - my;
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
    if sxx <= 0.0 || syy <= 0.0 { return 0.0; }
    sxy / (sxx * syy).sqrt()
}

impl Space {
    fn load(codes_path: &str, meta_path: &str, payload_path: &str) -> Self {
        let codes = PqCodes::load(codes_path, meta_path).expect("codes+meta load");
        let mut meta = String::new();
        File::open(meta_path).expect("open meta").read_to_string(&mut meta).expect("read meta");
        let cents = parse_f32_array(&meta, "\"centroids\":")
            .expect("centroids in meta");
        // NATIVEd: group count comes from the centroids table itself (the
        // PqCodes::load inference already validated ng % 8 == 0 and the
        // codes-file row pairing).
        assert_eq!(cents.len(), codes.ng * PQ_LEVELS * PQ_GROUP_DIMS,
                   "centroids len {} != {} (ng={})",
                   cents.len(), codes.ng * PQ_LEVELS * PQ_GROUP_DIMS, codes.ng);
        let payload_file = File::open(payload_path).expect("open payload");
        let payload = unsafe { Mmap::map(&payload_file) }.expect("mmap payload");
        // NATIVEd: payload row dim resolved from file sizes, never hardcoded.
        let n = codes.n;
        let pd = payload.len() / (n * 4);
        assert!(pd > 0 && n * pd * 4 == payload.len(),
            "payload size {} not a whole number of n={} rows", payload.len(), n);
        let ng = codes.ng;
        eprintln!("pq_vamana: NATIVEd load pd={pd} ng={ng} n={n} (resolved from input files)");
        // D2 tables
        let mut d2 = vec![0f32; ng * PQ_LEVELS * PQ_LEVELS];
        for g in 0..ng {
            let base = g * PQ_LEVELS * PQ_GROUP_DIMS;
            for a in 0..PQ_LEVELS {
                for b in 0..PQ_LEVELS {
                    let mut s = 0f32;
                    for j in 0..PQ_GROUP_DIMS {
                        let d = cents[base + a * PQ_GROUP_DIMS + j] - cents[base + b * PQ_GROUP_DIMS + j];
                        s += d * d;
                    }
                    d2[(g * PQ_LEVELS + a) * PQ_LEVELS + b] = s;
                }
            }
        }
        Space { codes, cents, d2, payload, n, pd, ng, rq1: None, rqm3: None, sq8: None, f17: None }
    }

    #[inline(always)]
    fn raw_row(&self, i: usize) -> &[f32] {
        let off = i * self.pd * 4;
        unsafe {
            std::slice::from_raw_parts(self.payload.as_ptr().add(off) as *const f32, self.pd)
        }
    }

    /// Asymmetric LUT from a RAW point (identical math to pq_hnsw::PqLut::new,
    /// exact f32 tables only — the u8 quantization is a walk-kernel concern).
    fn make_lut(&self, p: &[f32]) -> Vec<f32> {
        assert_eq!(p.len(), self.pd, "raw point len {} != pd {}", p.len(), self.pd);
        let ng = self.ng;
        let mut lut = vec![0f32; ng * PQ_LEVELS];
        for g in 0..ng {
            let qb = &p[g * PQ_GROUP_DIMS..(g + 1) * PQ_GROUP_DIMS];
            let cb = &self.cents[g * PQ_LEVELS * PQ_GROUP_DIMS..(g + 1) * PQ_LEVELS * PQ_GROUP_DIMS];
            for l in 0..PQ_LEVELS {
                let mut s = 0f32;
                for j in 0..PQ_GROUP_DIMS {
                    let d = cb[l * PQ_GROUP_DIMS + j] - qb[j];
                    s += d * d;
                }
                lut[g * PQ_LEVELS + l] = s;
            }
        }
        lut
    }

    /// score(point, code row) via LUT — ng byte-indexed gathers.
    #[inline]
    fn score_lut(lut: &[f32], row: &[u64], ng: usize) -> f32 {
        let mut s0 = 0f32;
        let mut s1 = 0f32;
        let mut s2 = 0f32;
        let mut s3 = 0f32;
        let words = ng / 8;
        for w in 0..words {
            let x = row[w];
            unsafe {
                s0 += *lut.get_unchecked((w * 8) * 16 + (x as usize & 0xFF));
                s1 += *lut.get_unchecked((w * 8 + 1) * 16 + ((x >> 8) as usize & 0xFF));
                s2 += *lut.get_unchecked((w * 8 + 2) * 16 + ((x >> 16) as usize & 0xFF));
                s3 += *lut.get_unchecked((w * 8 + 3) * 16 + ((x >> 24) as usize & 0xFF));
                s0 += *lut.get_unchecked((w * 8 + 4) * 16 + ((x >> 32) as usize & 0xFF));
                s1 += *lut.get_unchecked((w * 8 + 5) * 16 + ((x >> 40) as usize & 0xFF));
                s2 += *lut.get_unchecked((w * 8 + 6) * 16 + ((x >> 48) as usize & 0xFF));
                s3 += *lut.get_unchecked((w * 8 + 7) * 16 + (x >> 56) as usize);
            }
        }
        (s0 + s1) + (s2 + s3)
    }

    /// Code-vs-code distance in centroid space via the D2 tables.
    /// Exact payload L2 between rows a and b (pd f32 dims, NATIVEd runtime).
    #[inline]
    fn d_f32(&self, a: usize, b: usize) -> f32 {
        let ra = self.raw_row(a);
        let rb = self.raw_row(b);
        let mut s = 0f32;
        for i in 0..self.pd {
            let d = ra[i] - rb[i];
            s += d * d;
        }
        s
    }

    /// F17 (mode 7): the midpoint Fisher-metric distance over the local
    /// precision store (M_mid = (M_a + M_b)/2, both sides quad — see F17).
    #[inline]
    fn d_f17(&self, a: usize, b: usize) -> f32 {
        self.f17.as_ref().expect("fisher mode without the F17 metric store").d(self, a, b)
    }

    #[inline]
    fn d_code(&self, a: &[u64], b: &[u64]) -> f32 {
        let mut s = 0f32;
        for g in 0..self.ng {
            let aw = a[g / 8];
            let bw = b[g / 8];
            let sh = (g % 8) * 8;
            let ca = (aw >> sh) as usize & 0xFF;
            let cb = (bw >> sh) as usize & 0xFF;
            unsafe {
                s += *self.d2.get_unchecked((g * 16 + ca) * 16 + cb);
            }
        }
        s
    }
}

/// YP_PRUNE_MODE: 0=d2 (council), 1=mixed, 2=adc, 3=f32, 4=f32rng, 5=rabitq1 (D2),
/// 8=rqm3 (RULING N W2/W3: mean_M3 1-bit voting scorer, the W1-passing arm).
fn prune_mode() -> u8 {
    use std::sync::OnceLock;
    static M: OnceLock<u8> = OnceLock::new();
    *M.get_or_init(|| match env::var("YP_PRUNE_MODE").as_deref() {
        Ok("mixed") => 1,
        Ok("adc") => 2,
        Ok("f32") => 3,
        Ok("f32rng") => 4,
        Ok("rabitq1") => 5,
        Ok("rqm3") => 8,
        _ => 0,
    })
}

/// G2 moat dial: YP_GF_BUILDQ=8 -> mode 6 (SQ8U build codes for EVERY
/// build-time distance). Overrides YP_PRUNE_MODE for selection + RNG terms
/// (the dial is the experiment; default off = old resolution, bit-identical).
fn dist_mode() -> u8 {
    use std::sync::OnceLock;
    static M: OnceLock<u8> = OnceLock::new();
    *M.get_or_init(|| match env::var("YP_GF_BUILDQ").as_deref() {
        Ok("8") => 6,
        // GLASSFOOT F17 (V17 Fisher-metric, 2026-10-26, protocol gf-f17-v1):
        // the local-metric build space. ALL build distances (greedy scoring,
        // selection order, SSG angular test) ride d_F — the midpoint
        // Fisher-Mahalanobis distance over the per-vertex local precision
        // store (gf_f17_metric bin output, YP_GF_F17_METRIC). Every other
        // mode is bit-identical to before this arm existed.
        Ok("fisher") => 7,
        _ => prune_mode(),
    })
}

/// Stage B2 (council R3): YP_GF_SELECT=h2 -> Heuristic2-style keep-neighbor
/// selection at the prune step (see file header for the documented rule).
fn select_h2() -> bool {
    use std::sync::OnceLock;
    static M: OnceLock<bool> = OnceLock::new();
    *M.get_or_init(|| env::var("YP_GF_SELECT").as_deref() == Ok("h2"))
}

/// GLASSFOOT X0 (Cell D, 2026-10-22): SSG angular-prune A/B in the h2
/// keep rule — glass nsg.hpp (MIT) deep-study, reimplemented fresh in own
/// Rust (legal posture: study + own code, attribution at paper). glass's
/// sync_prune SSG mode: candidates sorted by d(p,·); a candidate c2 is
/// dropped if there is a kept neighbor c whose direction from the
/// construction point p is too aligned with c2's:
///   cos_ij = (d(p,c)² + d(p,c2)² − d(c,c2)²) / (2·sqrt(d(p,c)²·d(p,c2)²))
///   > threshold  =>  drop c2     (glass default threshold = cos(60°) = 0.5)
/// Computed in the build's OWN distance space (the dpc2/dcc2 terms the keep
/// loop already evaluated — zero new distance evals): f32 squared L2 (modes
/// 3/4) or sq8 quantized squared L2 (mode 6, the bq8 champion build). NOT
/// offered in mode 5 (rabitq1 estimator keys are not a metric — the cosine
/// law is meaningless there). Env: YP_GF_SSG=2 arms the glass-faithful mode
/// (angular test REPLACES the h2 distance test, exactly glass's
/// `if (use_ssg) ... else` branch); YP_GF_SSG=1 stacks it on top of h2 —
/// VERIFIED a mathematical no-op 2026-10-22: on a pool sorted ascending by
/// d(p,·), cos > 0.5 with d(p,c) ≤ d(p,c2) IMPLIES d(c,c2)² = a²+b²−2ab·cos
/// < b² = d(p,c2)² (since a ≤ b < 2b·cos), i.e. the h2 RNG test already
/// evicted every angular-illegal pair. YP_GF_SSG_COS overrides the threshold
/// (default 0.5). 0 / OFF (default) = bit-identical build.
fn ssg_mode() -> u8 {
    use std::sync::OnceLock;
    static M: OnceLock<u8> = OnceLock::new();
    *M.get_or_init(|| env::var("YP_GF_SSG").ok()
        .and_then(|v| v.parse().ok()).unwrap_or(0))
}

fn ssg_cos() -> f64 {
    use std::sync::OnceLock;
    static M: OnceLock<f64> = OnceLock::new();
    *M.get_or_init(|| env::var("YP_GF_SSG_COS").ok()
        .and_then(|v| v.parse().ok()).unwrap_or(0.5))
}

/// true if the angle at p between (p→c) and (p→c2) is too acute (cos above
/// the threshold). den == 0 cannot occur (p was retained-out of the pool),
/// but a non-finite cosine (degenerate quantized distances) never prunes.
#[inline]
fn ssg_acute(dpc: f64, dpc2j: f64, dcc2: f64) -> bool {
    let den = 2.0 * (dpc * dpc2j).sqrt();
    if den <= 0.0 { return false; }
    let cos = (dpc + dpc2j - dcc2) / den;
    cos.is_finite() && cos > ssg_cos()
}

/// A/B accounting: how many candidates the angular test removed (printed in
/// the build JSON — a zero here means the arm silently did nothing).
static SSG_PRUNED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// ---------------------------------------------------------- GLASSFOOT X1 Arm 2

/// GLASSFOOT X1 Arm 2 (gf_x1, 2026-10-22): NSG ARCHITECTURE build mode
/// (YP_GF_NSG=1), own-code reimplementation of the glass/nsg.hpp architecture
/// (MIT license = study + reimplement-own-Rust + attribution at paper; NO
/// verbatim copying): (a) kNNG seed via NN-Descent (simple neighbor-of-
/// neighbor pool joins, own code below); (b) the vamana search pass takes
/// candidates = visited ∪ kNNG[p] — the candidate MERGE (glass's nsg
/// search+merge step); (c) reverse links with degree cap + weakest-first
/// h2 eviction — the existing insert_node mechanism (g.out[j].push(p) +
/// prune on overflow) IS this pass; (d) connectivity repair: BFS from the
/// medoid, graft each unreachable node to its nearest reachable node.
/// Motivation: the X0 autopsy (99.9% of misses = never_seen / wrong basin)
/// + the github sweep finding that glass's ef~40 is an ARCHITECTURE
/// (kNNG-seed -> merge -> SSG prune -> reverse links -> repair), not dials.
/// Env: YP_GF_NSG=1 arms it (default OFF = bit-identical build);
/// YP_GF_NNDK = NN-Descent degree (default 32); YP_GF_NNDITERS = join
/// iterations (default 8, early-stops on convergence).
fn nsg_on() -> bool {
    use std::sync::OnceLock;
    static M: OnceLock<bool> = OnceLock::new();
    *M.get_or_init(|| env::var("YP_GF_NSG").as_deref() == Ok("1"))
}
fn nnd_k() -> usize {
    use std::sync::OnceLock;
    static M: OnceLock<usize> = OnceLock::new();
    *M.get_or_init(|| env::var("YP_GF_NNDK").ok().and_then(|v| v.parse().ok()).unwrap_or(32))
}
fn nnd_iters() -> usize {
    use std::sync::OnceLock;
    static M: OnceLock<usize> = OnceLock::new();
    *M.get_or_init(|| env::var("YP_GF_NNDITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(8))
}

// ------------------------------------------------- GLASSFOOT ELPIS arm (gf_elp)

/// GLASSFOOT ELPIS arm (gf_elp, 2026-10-22): ELPIS-VLDB'23-STYLE clustered-graph
/// construction (the paper's IDEA — clustered graph + inter-cluster routing with
/// a smaller effective beam — reimplemented in own Rust from the published
/// description; no code copying). Modeled on the gf_landmarks k-means machinery
/// (X1) extended to a FULL assignment of every node. Armed by YP_GF_CLUSTER=K
/// (default 0 = OFF = bit-identical build). Scheme as built:
///   (1) PARTITION: k-means++ seeding + Lloyd refinement (deterministic xorshift,
///       fixed 50k seed sample / 100k Lloyd sample, f32 L2 on the native payload),
///       then FULL assignment of all n nodes. Each center is snapped to its
///       nearest real payload point = the cluster MEDOID (a graph node).
///   (2) GROUPED INSERTION: the vamana core passes visit nodes CLUSTER-BY-CLUSTER
///       (shuffled cluster order, shuffled within a cluster) instead of one
///       global shuffle — ELPIS's clustered insertion order.
///   (3) DEGREE SPLIT: the intra-cluster prune cap is R_intra = R - R_bridge
///       (YP_GF_RBRIDGE, default 8), reserving budget for inter-cluster edges.
///   (4) TOP-LEVEL MINI-VAMANA: over the K cluster medoids. K <= 400 makes the
///       exact (dense) variant affordable: every medoid's candidate set = all
///       other medoids, pruned by the SAME active selection rule (h2/alpha/SSG
///       per the armed recipe) — a dense medoid graph, exact where the paper
///       approximates. YP_GF_RTOP (default 8) caps its out-degree.
///   (5) BRIDGES: each node u in cluster c adds, for each top-level neighbor
///       cluster c2 of c, ONE edge to the nearest node of c2 among
///       {c2's medoid} + {YP_GF_BSAMPLE (default 32) evenly-spaced members of c2}
///       (bridge candidates — a deterministic per-cluster sample; full scans of
///       c2 per node are O(n * R_top * |c2|) = tens of billions of evals, ruled
///       out at 1M scale). Bridges are DIRECTED (documented deviation; the NSG
///       arm measured reverse-link value at ~0), deduped against intra edges,
///       total out-degree capped at R. Max deg stays <= 32 -> the lightfoot
///       k64 row format needs no changes (bridges are plain edges).
/// Motivation: X0 autopsy REACH class (99.8% of misses band-reachable but
/// never touched) + the last unexplored architecture class. Env: YP_GF_CLUSTER
/// = K (0/OFF default = bit-identical); YP_GF_RBRIDGE; YP_GF_RTOP;
/// YP_GF_BSAMPLE; YP_GF_KITERS (Lloyd iters, default 8); YP_GF_KSAMPLE (Lloyd
/// sample, default 100000). Asserts against rabitq1 mode (not a metric space),
/// same as the NSG arm.
fn elp_on() -> bool {
    use std::sync::OnceLock;
    static M: OnceLock<bool> = OnceLock::new();
    *M.get_or_init(|| elp_k() > 0)
}
fn elp_k() -> usize {
    use std::sync::OnceLock;
    static M: OnceLock<usize> = OnceLock::new();
    *M.get_or_init(|| env::var("YP_GF_CLUSTER").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
fn elp_rbridge() -> usize {
    use std::sync::OnceLock;
    static M: OnceLock<usize> = OnceLock::new();
    *M.get_or_init(|| env::var("YP_GF_RBRIDGE").ok().and_then(|v| v.parse().ok()).unwrap_or(8))
}
fn elp_rtop() -> usize {
    use std::sync::OnceLock;
    static M: OnceLock<usize> = OnceLock::new();
    *M.get_or_init(|| env::var("YP_GF_RTOP").ok().and_then(|v| v.parse().ok()).unwrap_or(8))
}
fn elp_bsample() -> usize {
    use std::sync::OnceLock;
    static M: OnceLock<usize> = OnceLock::new();
    *M.get_or_init(|| env::var("YP_GF_BSAMPLE").ok().and_then(|v| v.parse().ok()).unwrap_or(32))
}
fn elp_kiters() -> usize {
    use std::sync::OnceLock;
    static M: OnceLock<usize> = OnceLock::new();
    *M.get_or_init(|| env::var("YP_GF_KITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(8))
}
fn elp_ksample() -> usize {
    use std::sync::OnceLock;
    static M: OnceLock<usize> = OnceLock::new();
    *M.get_or_init(|| env::var("YP_GF_KSAMPLE").ok().and_then(|v| v.parse().ok()).unwrap_or(100_000))
}

/// ELPIS partition: full cluster assignment + per-cluster member lists + medoids.
struct Elplan {
    /// [n] cluster id per node.
    assign: Vec<u32>,
    /// per-cluster member node lists (every node appears exactly once).
    members: Vec<Vec<u32>>,
    /// [K] cluster medoid = nearest real payload point to the final center.
    medoid: Vec<u32>,
}

/// K-means over the native payload (own code, gf_landmarks scheme extended to a
/// full assignment). Seeded k-means++ on a deterministic 50k seed sample,
/// Lloyd refinement on a deterministic evenly-spaced sample, then EVERY node
/// assigned to its nearest final center. Deterministic xorshift (seed
/// 20261022, same as gf_landmarks). Distances: exact f32 L2 on raw rows
/// (the partition space is the native payload, matching gf_landmarks).
fn elp_partition(sp: &Space) -> Elplan {
    let k = elp_k();
    let n = sp.n;
    let pd = sp.pd;
    let t0 = Instant::now();
    let mut rng = 20261022u64;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let sq = |a: &[f32], b: &[f32]| -> f32 {
        let mut s = 0f32;
        for j in 0..pd {
            let d = a[j] - b[j];
            s += d * d;
        }
        s
    };
    // ---- k-means++ seeding over the 50k seed sample
    let seed_sample: Vec<usize> = (0..50_000usize.min(n)).map(|i| i * n / 50_000usize.min(n)).collect();
    let mut centers: Vec<Vec<f32>> = Vec::with_capacity(k);
    let c0 = seed_sample[(next() % seed_sample.len() as u64) as usize];
    centers.push(sp.raw_row(c0).to_vec());
    let mut min_d: Vec<f32> = seed_sample.iter().map(|&i| sq(sp.raw_row(i), &centers[0])).collect();
    while centers.len() < k {
        let total: f64 = min_d.iter().map(|&d| (d as f64) * (d as f64)).sum();
        let mut r = (next() as f64 / u64::MAX as f64) * total;
        let mut pick = seed_sample.len() - 1;
        for (j, &d) in min_d.iter().enumerate() {
            r -= (d as f64) * (d as f64);
            if r <= 0.0 {
                pick = j;
                break;
            }
        }
        let cnew = seed_sample[pick];
        centers.push(sp.raw_row(cnew).to_vec());
        if centers.len() == k {
            break;
        }
        for (j, &i) in seed_sample.iter().enumerate() {
            let d = sq(sp.raw_row(i), centers.last().unwrap());
            if d < min_d[j] {
                min_d[j] = d;
            }
        }
    }
    // ---- Lloyd refinement over the evenly-spaced Lloyd sample
    let step = (n / elp_ksample().max(1)).max(1);
    let samp: Vec<usize> = (0..n).step_by(step).take(elp_ksample()).collect();
    let mut assign = vec![0u32; samp.len()];
    for it in 0..elp_kiters() {
        for (si, &i) in samp.iter().enumerate() {
            let x = sp.raw_row(i);
            let mut best = 0usize;
            let mut bd = f32::INFINITY;
            for (c, cen) in centers.iter().enumerate() {
                let d = sq(x, cen);
                if d < bd {
                    bd = d;
                    best = c;
                }
            }
            assign[si] = best as u32;
        }
        let mut cnt = vec![0u64; k];
        let mut acc = vec![vec![0f64; pd]; k];
        for (si, &i) in samp.iter().enumerate() {
            let c = assign[si] as usize;
            cnt[c] += 1;
            let x = sp.raw_row(i);
            for d in 0..pd {
                acc[c][d] += x[d] as f64;
            }
        }
        let mut moved = 0f64;
        for c in 0..k {
            if cnt[c] == 0 {
                continue;
            }
            for d in 0..pd {
                acc[c][d] /= cnt[c] as f64;
            }
            let mut m = 0f64;
            for d in 0..pd {
                let dd = acc[c][d] - centers[c][d] as f64;
                m += dd * dd;
            }
            moved += m.sqrt();
            centers[c] = acc[c].iter().map(|&v| v as f32).collect();
        }
        eprintln!("elp kmeans iter {}: moved={:.3} nonempty={}/{} [{:.1}s]", it, moved,
            cnt.iter().filter(|&&c| c > 0).count(), k, t0.elapsed().as_secs_f64());
    }
    // ---- snap each center to its nearest real payload point (a graph node)
    let mut medoid = vec![0u32; k];
    for c in 0..k {
        let mut best = usize::MAX;
        let mut bd = f32::INFINITY;
        for &i in &samp {
            let d = sq(sp.raw_row(i), &centers[c]);
            if d < bd {
                bd = d;
                best = i;
            }
        }
        medoid[c] = best as u32;
    }
    // ---- FULL assignment of every node to its nearest final center
    let mut assign_full = vec![0u32; n];
    for i in 0..n {
        let x = sp.raw_row(i);
        let mut best = 0usize;
        let mut bd = f32::INFINITY;
        for (c, cen) in centers.iter().enumerate() {
            let d = sq(x, cen);
            if d < bd {
                bd = d;
                best = c;
            }
        }
        assign_full[i] = best as u32;
    }
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); k];
    for (i, &c) in assign_full.iter().enumerate() {
        members[c as usize].push(i as u32);
    }
    eprintln!("elp partition done: K={} n={} sizes min={} max={} [{:.1}s]",
        k, n,
        members.iter().map(|m| m.len()).min().unwrap_or(0),
        members.iter().map(|m| m.len()).max().unwrap_or(0),
        t0.elapsed().as_secs_f64());
    Elplan { assign: assign_full, members, medoid }
}

/// ELPIS bridge edges (own code): top-level medoid graph (dense prune with the
/// SAME active selection rule) + per-node bridges to the nearest bridge
/// candidate of each top-level neighbor cluster. Returns edges added.
fn elp_add_bridges(g: &mut Vamana, plan: &Elplan) -> u64 {
    let k = elp_k();
    let t0 = Instant::now();
    // medoid node -> cluster id (for translating pruned medoid lists)
    let mut med2c = vec![u32::MAX; g.sp.n];
    for (c, &m) in plan.medoid.iter().enumerate() {
        med2c[m as usize] = c as u32;
    }
    // ---- top-level mini-vamana: dense candidate sets over all K medoids,
    // pruned by the active recipe's own prune() (h2/alpha/SSG as armed).
    let mut topn: Vec<Vec<u32>> = Vec::with_capacity(k);
    for c in 0..k {
        let m = plan.medoid[c] as usize;
        let cand: Vec<u32> = (0..k as u32).filter(|&c2| c2 as usize != c)
            .map(|c2| plan.medoid[c2 as usize]).collect();
        let mut pruned = g.prune(m, cand);
        pruned.truncate(elp_rtop());
        topn.push(pruned.iter().map(|&m2| med2c[m2 as usize]).collect());
    }
    // ---- per-cluster bridge candidate sets: {medoid} + evenly-spaced sample
    let bsample = elp_bsample();
    let cand_of = |c: usize| -> Vec<u32> {
        let mem = &plan.members[c];
        let mut v: Vec<u32> = Vec::with_capacity(bsample + 1);
        v.push(plan.medoid[c]);
        if !mem.is_empty() {
            let step = (mem.len() / bsample.max(1)).max(1);
            let mut i = 0;
            while i < mem.len() && v.len() < bsample + 1 {
                if !v.contains(&mem[i]) {
                    v.push(mem[i]);
                }
                i += step;
            }
        }
        v
    };
    // ---- per-node bridges (directed; dedup vs intra edges; total cap g.r... the
    // caller sets g.r to the FULL R for this phase).
    let mut added = 0u64;
    for c in 0..k {
        let cands: Vec<Vec<u32>> = topn[c].iter().map(|&c2| cand_of(c2 as usize)).collect();
        if cands.is_empty() {
            continue;
        }
        for &u in &plan.members[c] {
            let uu = u as usize;
            for cand in &cands {
                let mut best = u32::MAX;
                let mut bd = f32::INFINITY;
                for &x in cand {
                    let d = build_d(g.sp, uu, x as usize);
                    if d < bd {
                        bd = d;
                        best = x;
                    }
                }
                if best != u32::MAX
                    && !g.out[uu].contains(&best)
                    && g.out[uu].len() < g.r
                {
                    g.out[uu].push(best);
                    added += 1;
                }
            }
        }
        if (c + 1) % 64 == 0 {
            eprintln!("elp bridges {}/{} clusters [{:.1}s]", c + 1, k, t0.elapsed().as_secs_f64());
        }
    }
    eprintln!("elp bridges done: {} added [{:.1}s]", added, t0.elapsed().as_secs_f64());
    added
}

/// Build-space distance in the ACTIVE dist mode (same contract as greedy's
/// score closure and prune's RNG terms). Mode 5 (rabitq1 estimator keys)
/// is NOT a metric — NSG mode asserts against it at arm time.
fn build_d(sp: &Space, u: usize, v: usize) -> f32 {
    match dist_mode() {
        6 => sp.sq8.as_ref().expect("sq8 mode without buildq assets").d8(u, v),
        7 => sp.d_f17(u, v),
        3 | 4 => sp.d_f32(u, v),
        _ => sp.d_code(sp.codes.row_dyn(u), sp.codes.row_dyn(v)),
    }
}

/// Simple NN-Descent (own code): double-buffered neighbor-of-neighbor pool
/// joins until convergence or the iteration cap. Init = k distinct random
/// neighbors per node (deterministic xorshift). Each iteration rebuilds every
/// node's list from the deduped pool of its neighbors' neighbors, scored in
/// the active build space. SIFT-1M scale: pool ~ k^2/node/iter, 8 iters.
fn nn_descent(sp: &Space, k: usize, iters: usize, seed: u64) -> Vec<Vec<u32>> {
    let n = sp.n;
    let t0 = Instant::now();
    let mut rng = seed;
    let mut xnext = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut nb: Vec<Vec<u32>> = (0..n).map(|u| {
        let mut v: Vec<u32> = Vec::with_capacity(k);
        while v.len() < k {
            let c = (xnext() % n as u64) as u32;
            if c as usize != u && !v.contains(&c) {
                v.push(c);
            }
        }
        v
    }).collect();
    eprintln!("nndescent init done [{:?}]", t0.elapsed());
    let mut stamp = vec![u32::MAX; n];
    for it in 0..iters {
        let gen = it as u32; // stamp values from the PREVIOUS layout
        let mut updates = 0u64;
        let mut new_nb: Vec<Vec<u32>> = Vec::with_capacity(n);
        for u in 0..n {
            // pool: own neighbors + neighbors-of-neighbors, generation-deduped
            let mut pool: Vec<u32> = Vec::with_capacity(k + k * k);
            for &v in &nb[u] {
                if stamp[v as usize] != gen {
                    stamp[v as usize] = gen;
                    pool.push(v);
                }
                for &w in &nb[v as usize] {
                    if stamp[w as usize] != gen {
                        stamp[w as usize] = gen;
                        pool.push(w);
                    }
                }
            }
            let mut scored: Vec<(f32, u32)> = pool.iter()
                .map(|&x| (build_d(sp, u, x as usize), x)).collect();
            scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
            scored.truncate(k);
            let lst: Vec<u32> = scored.into_iter().map(|(_, x)| x).collect();
            if lst != nb[u] {
                updates += 1;
            }
            new_nb.push(lst);
        }
        nb = new_nb;
        eprintln!("nndescent iter {}: changed={}/{} [{:?}]", it, updates, n, t0.elapsed());
        if updates == 0 {
            break;
        }
    }
    nb
}

/// NSG connectivity repair (own code): BFS from the medoid over the final
/// out-lists; every unreachable node grafts an edge to the nearest REACHABLE
/// node found by a medoid-rooted beam search with the node as the query (and
/// a direct medoid edge as the guaranteed fallback), with reverse-link cap
/// enforcement (weakest-first h2 prune) on the graft target.
fn connectivity_repair(g: &mut Vamana) {
    let n = g.out.len();
    let mut reach = vec![false; n];
    reach[g.medoid as usize] = true;
    let mut stack = vec![g.medoid as usize];
    while let Some(u) = stack.pop() {
        for i in 0..g.out[u].len() {
            let v = g.out[u][i] as usize;
            if !reach[v] {
                reach[v] = true;
                stack.push(v);
            }
        }
    }
    let missing = (0..n).filter(|&u| !reach[u]).count();
    if missing == 0 {
        eprintln!("nsg repair: graph fully connected from medoid");
        return;
    }
    eprintln!("nsg repair: {}/{} unreachable from medoid — grafting", missing, n);
    let tr = Instant::now();
    let mut repaired = 0usize;
    for u in 0..n {
        if reach[u] {
            continue;
        }
        // best-40 visited from the medoid, ordered by build-space key to u:
        // the first reachable entry is the graft target.
        let vis = g.greedy(u, 40);
        let mut grafted = false;
        for &v in &vis {
            if reach[v as usize] {
                g.out[u].push(v);
                g.out[v as usize].push(u as u32);
                if g.out[v as usize].len() > g.r {
                    let c2: Vec<u32> = g.out[v as usize].clone();
                    let pruned = g.prune(v as usize, c2);
                    g.out[v as usize] = pruned;
                }
                grafted = true;
                break;
            }
        }
        if !grafted {
            // guaranteed fallback (the medoid is reachable by construction)
            g.out[u].push(g.medoid);
        }
        reach[u] = true;
        // propagate: u's out-list may unlock further nodes
        let mut st2 = vec![u];
        while let Some(x) = st2.pop() {
            for i in 0..g.out[x].len() {
                let v = g.out[x][i] as usize;
                if !reach[v] {
                    reach[v] = true;
                    st2.push(v);
                }
            }
        }
        repaired += 1;
        if repaired % 10000 == 0 {
            eprintln!("  nsg repair {}/{} [{:.1}s]", repaired, missing, tr.elapsed().as_secs_f64());
        }
    }
    eprintln!("nsg repair done: {} grafted", repaired);
}

// ---------------------------------------------------------- D2: 1-bit assets

/// 1-bit RaBitQ construction assets (rabitq_codes_m1.u8 etc., pack_rabitq.py).
/// key(c) = nr2[c] - 2*nr[c]*nr_q * est_cos(c), est_cos = (xbar·q')/sv[c],
/// xbar·q' = (2*set_sum - sum_qp)/sqrt(384) — verbatim the engine's key()
/// 1-bit path (rabitq.rs), so the graph is built in the walk's own key space
/// (code-matched construction: the RNG/attach decisions see the same
/// estimator noise the walk will see).
struct Rq1 {
    codes: Vec<u8>,   // [N, d/8]
    sv: Vec<f32>,     // [N]
    nr: Vec<f32>,     // [N] raw norms
    nr2: Vec<f32>,    // [N]
    p: Vec<f32>,      // [d,d] rotation, row-major
    /// NATIVEd: d resolved from the P file; row bytes = d/8.
    d: usize,
    row: usize,
    inv_sqrt_d: f32,
}

/// Per-construction-point prep: rotated unit query + constants (amortized:
/// one 384x384 matvec per prune/greedy call, ~147k FLOPs).
struct Rq1Prep {
    qp: Vec<f32>,   // q' = P @ (raw/nr_q)
    sum_qp: f32,    // sum_j q'_j
    nr_q: f32,      // ||raw||
}

impl Rq1 {
    fn load() -> Self {
        let pth = |k: &str| env::var(k).unwrap_or_else(|_| {
            eprintln!("pq_vamana: YP_PRUNE_MODE=rabitq1 requires {k}");
            std::process::exit(2);
        });
        let codes = std::fs::read(pth("YP_RQ1_CODES")).expect("rq1 codes");
        let rd = |k: &str| -> Vec<f32> {
            let b = std::fs::read(pth(k)).expect(k);
            assert!(b.len() % 4 == 0, "{k} not f32-aligned");
            b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        let sv = rd("YP_RQ1_SV");
        let nr = rd("YP_RQ1_NORM");
        let p = rd("YP_RQ1_P");
        // NATIVEd: d from the P file (d x d), row = d/8 bytes.
        let d = (p.len() as f64).sqrt() as usize;
        assert!(d > 0 && d * d == p.len(), "rq1 P must be d x d, got {} f32", p.len());
        assert!(d % 8 == 0, "rq1 d must be a multiple of 8 (got {d})");
        let row = d / 8;
        let n = nr.len();
        assert!(sv.len() == n && codes.len() == n * row, "rq1 asset n mismatch: codes {} sv {} nr {}",
            codes.len() / row, sv.len(), n);
        assert!(sv.iter().all(|&v| v > 0.0), "rq1 sv must be > 0");
        let nr2 = nr.iter().map(|v| v * v).collect();
        eprintln!("pq_vamana: rabitq1 assets loaded n={} d={d} ({}B codes + sv/nr/P)", n, row);
        Rq1 { codes, sv, nr, nr2, p, d, row,
              inv_sqrt_d: (d as f32).sqrt().recip() }
    }

    /// q' = P @ (raw / ||raw||); sum_qp = sum_j q'_j.
    fn prep(&self, raw: &[f32]) -> Rq1Prep {
        let d = self.d;
        assert_eq!(raw.len(), d, "rq1 prep dim");
        let mut nr_q = 0f32;
        for &v in raw { nr_q += v * v; }
        let nr_q = nr_q.sqrt();
        let inv = if nr_q > 0.0 { 1.0 / nr_q } else { 0.0 };
        let mut qp = vec![0f32; d];
        for i in 0..d {
            let base = i * d;
            let mut s = 0f32;
            for j in 0..d {
                s += self.p[base + j] * raw[j];
            }
            qp[i] = s * inv;
        }
        let sum_qp = qp.iter().sum();
        Rq1Prep { qp, sum_qp, nr_q }
    }

    /// est_L2 key of candidate c against a prepped construction point.
    /// Identical math to rabitq.rs key() (1-bit, m=1), including the bit
    /// convention: dim 8g+j at byte g, bit 7-j.
    #[inline]
    fn key(&self, prep: &Rq1Prep, c: usize) -> f32 {
        let row = &self.codes[c * self.row..c * self.row + self.row];
        let mut set_sum = 0f32;
        for (g, &byte) in row.iter().enumerate() {
            let mut b = byte;
            while b != 0 {
                let k = b.trailing_zeros() as usize; // LSB k -> dim 8g+7-k
                set_sum += prep.qp[g * 8 + (7 - k)];
                b &= b - 1;
            }
        }
        let dot = 2.0 * set_sum - prep.sum_qp;      // xbar · q' * sqrt(D)
        let est_cos = dot * self.inv_sqrt_d / self.sv[c];
        self.nr2[c] - 2.0 * self.nr[c] * prep.nr_q * est_cos
    }
}

// ------------------------------------------------------------------ RULING N
// mode 8 "rqm3": the mean_M3 1-bit voting scorer — the W1-PASSING estimator
// arm (gf-b-v1, rev3 sheet, banked 2026-11-12: pearson 0.98765, cos-axis MAE
// ratio 1.2284x <= 1.5x). Math mirrors gf_b_fidelity.py line by line:
//   prep:  nr_q in f64; qhat = raw / nr_q AS F32 (the harness divides by the
//          f32-cast nr_q); qp_m = P_m @ qhat f32; sum_qp_m f32.
//   key:   per rotation dot_m = (2*set_sum - sum_qp_m) * (1/sqrt(d)) in f32;
//          est_cos_m = f64(dot_m) / f64(sv[c][m]); EQUAL-WEIGHT mean in f64
//          (the harness's documented BLUE — sv-weighting is NOT built);
//          est_L2 = nr^2 - 2*nr*nr_q*est_cos in f64, RETURNED AS f32 into the
//          mode-5-shaped (f32) plumbing. NO bias correction (the banked W1
//          numbers were measured without it). M=3 is a compile-time constant.
struct Rqm3 {
    codes: Vec<u8>,   // n x 48B INTERLEAVED rows: [m0 16B | m1 16B | m2 16B]
    sv: Vec<f32>,     // n x 3, node-major (sv[c*3 + m])
    nr: Vec<f32>,     // [n] norms
    p: Vec<f32>,      // 3 rotations x d x d, rotation-major (slice m = m*d*d)
    d: usize,
    inv_sqrt_d: f32,
}

struct Rqm3Prep {
    qp: [Vec<f32>; 3],
    sum_qp: [f32; 3],
    nr_q: f64,
}

impl Rqm3 {
    fn load() -> Self {
        let pth = |k: &str| env::var(k).unwrap_or_else(|_| {
            eprintln!("pq_vamana: YP_PRUNE_MODE=rqm3 requires {k}");
            std::process::exit(2);
        });
        let codes = std::fs::read(pth("YP_RQM3_CODES")).expect("rqm3 codes");
        let rd = |k: &str| -> Vec<f32> {
            let b = std::fs::read(pth(k)).expect(k);
            assert!(b.len() % 4 == 0, "{k} not f32-aligned");
            b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        let sv = rd("YP_RQM3_SV");
        let nr = rd("YP_RQM3_NORM");
        let p = rd("YP_RQM3_P");
        let d = (p.len() as f64 / 3.0).sqrt() as usize;
        assert!(3 * d * d == p.len(), "rqm3 P must be 3 rotations of d x d, got {} f32", p.len());
        assert!(d % 8 == 0, "rqm3 d must be a multiple of 8 (got {d})");
        let row = d / 8;                 // 16B per rotation at d=128
        let n = nr.len();
        assert!(sv.len() == 3 * n, "rqm3 sv len {} != 3*n {}", sv.len(), n);
        assert!(codes.len() == n * 3 * row,
            "rqm3 codes {} bytes != n*48 (n={} row={})", codes.len(), n, row);
        assert!(sv.iter().all(|&v| v > 0.0), "rqm3 sv must be > 0");
        eprintln!("pq_vamana: [rqm3] W1-PASS ARM mean_M3 armed: M=3 EQUAL-WEIGHT vote, \
                   no bias correction, f64 est_L2 -> f32 keys, bit-convention dim 8g+j (MSB j), \
                   n={n} d={d} ({}B codes x3 rot + sv/nr/P)", 3 * row);
        Rqm3 { codes, sv, nr, p, d, inv_sqrt_d: (d as f32).sqrt().recip() }
    }

    /// normalize-first prep (the harness order: qhat = raw/nr_q THEN rotate —
    /// do NOT copy Rq1::prep, which rotates then scales).
    fn prep(&self, raw: &[f32]) -> Rqm3Prep {
        let d = self.d;
        assert_eq!(raw.len(), d, "rqm3 prep dim");
        let mut nr_q = 0f64;
        for &v in raw { nr_q += (v as f64) * (v as f64); }
        let nr_q = nr_q.sqrt();
        let nr_q32 = nr_q as f32;        // B1: f32 cast used ONLY for qhat
        let mut qp: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut sum_qp = [0f32; 3];
        for m in 0..3 {
            let mut qm = vec![0f32; d];
            for i in 0..d {
                let base = (m * d + i) * d;
                let mut s = 0f32;
                for j in 0..d {
                    s += self.p[base + j] * (raw[j] / nr_q32);
                }
                qm[i] = s;
            }
            sum_qp[m] = qm.iter().sum();
            qp[m] = qm;
        }
        Rqm3Prep { qp, sum_qp, nr_q }   // nr_q f64 used in est_L2 (B1)
    }

    /// est_L2 key (f64 compute, f32 out — B2). Same bit convention as Rq1.
    #[inline]
    fn key(&self, prep: &Rqm3Prep, c: usize) -> f32 {
        let base = c * 3 * (self.d / 8);
        let mut est_cos = 0f64;
        for m in 0..3 {
            let row = &self.codes[base + m * (self.d / 8)..base + (m + 1) * (self.d / 8)];
            let mut set_sum = 0f32;
            for (g, &byte) in row.iter().enumerate() {
                let mut b = byte;
                while b != 0 {
                    let k = b.trailing_zeros() as usize; // LSB k -> dim 8g+7-k
                    set_sum += prep.qp[m][g * 8 + (7 - k)];
                    b &= b - 1;
                }
            }
            let dot = (2.0 * set_sum - prep.sum_qp[m]) * self.inv_sqrt_d; // f32 (harness)
            est_cos += dot as f64 / self.sv[c * 3 + m] as f64;
        }
        let est_cos = est_cos / 3.0;     // equal-weight mean, f64
        let nr = self.nr[c] as f64;
        (nr * nr - 2.0 * nr * prep.nr_q * est_cos) as f32
    }
}

fn parse_f32_array(meta: &str, key: &str) -> Option<Vec<f32>> {
    let start = meta.find(key)? + key.len();
    let open = meta[start..].find('[')? + start;
    let close = meta[open..].find(']')? + open;
    Some(meta[open + 1..close].split(',').filter_map(|t| t.trim().parse().ok()).collect())
}

// ordered-f32 helpers for the heaps
#[derive(PartialEq, Clone, Copy, Debug)]
struct OF(pub f32);
impl Eq for OF {}
impl Ord for OF {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.partial_cmp(&o.0).unwrap_or(Ordering::Equal)
    }
}
impl PartialOrd for OF {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

// ------------------------------------------------------------------ builder

struct Vamana<'a> {
    sp: &'a Space,
    out: Vec<Vec<u32>>,
    r: usize,
    alpha: f64,
    medoid: u32,
    /// GLASSFOOT X1 Arm 2: NN-Descent kNNG seed (empty when YP_GF_NSG off).
    knn: Vec<Vec<u32>>,
}

impl<'a> Vamana<'a> {
    /// Beam search from the medoid; returns best-L visited node ids.
    /// Candidates scored by score_lut from the RAW payload row of q — or, in
    /// rabitq1 mode (D2), by the 1-bit est_L2 key with q' prepped once.
    fn greedy(&self, q: usize, l: usize) -> Vec<u32> {
        let mode = dist_mode();
        let rq1_prep = if mode == 5 {
            Some(self.sp.rq1.as_ref().expect("rabitq1 mode without rq1 assets").prep(self.sp.raw_row(q)))
        } else {
            None
        };
        let rqm3_prep = if mode == 8 {
            Some(self.sp.rqm3.as_ref().expect("rqm3 mode without rqm3 assets").prep(self.sp.raw_row(q)))
        } else {
            None
        };
        let ng = self.sp.ng;
        let score = |sp: &Space, j: usize, lut: &[f32]| -> f32 {
            if mode == 5 {
                sp.rq1.as_ref().unwrap().key(rq1_prep.as_ref().unwrap(), j)
            } else if mode == 8 {
                sp.rqm3.as_ref().unwrap().key(rqm3_prep.as_ref().unwrap(), j)
            } else if mode == 6 {
                sp.sq8.as_ref().expect("sq8 mode without buildq assets").d8(q, j)
            } else if mode == 7 {
                sp.d_f17(q, j)
            } else {
                Space::score_lut(lut, sp.codes.row_dyn(j), ng)
            }
        };
        // mode 6 scores on the sq8 codes only, mode 7 on the Fisher store —
        // in both the PQ lut is dead work.
        let lut = if mode == 6 || mode == 7 { Vec::new() } else { self.sp.make_lut(self.sp.raw_row(q)) };
        let mut visited: HashSet<u32> = HashSet::new();
        let mut cand: BinaryHeap<(ReverseOF, u32)> = BinaryHeap::new(); // min-heap
        let mut top: BinaryHeap<(OF, u32)> = BinaryHeap::new();         // max-heap, best-l
        let ep = self.medoid as usize;
        let d0 = OF(score(self.sp, ep, &lut));
        cand.push((ReverseOF(d0), ep as u32));
        visited.insert(ep as u32);
        while let Some((ReverseOF(dc), c)) = cand.pop() {
            if let Some(&(t, _)) = top.peek() {
                if top.len() >= l && dc > t {
                    break;
                }
            }
            top.push((dc, c));
            if top.len() > l {
                top.pop();
            }
            for &j in &self.out[c as usize] {
                if visited.insert(j) {
                    let dj = OF(score(self.sp, j as usize, &lut));
                    if top.len() < l || dj < top.peek().map(|t| t.0).unwrap() {
                        cand.push((ReverseOF(dj), j));
                    }
                }
            }
        }
        let mut vis: Vec<(u32, u32)> = top.into_iter().map(|(d, v)| (d.0.to_bits(), v)).collect();
        vis.sort();
        vis.into_iter().take(l.max(1)).map(|(_, v)| v).collect()
    }

    /// RobustPrune(p, cand, alpha, R). Selection order: ascending
    /// score(p,c) = ADC(raw p, c) — or the 1-bit est_L2 key in rabitq1 mode
    /// (D2, code-matched: selection AND both RNG terms in estimator space).
    /// alpha-RNG elimination distance terms per YP_PRUNE_MODE.
    fn prune(&self, p: usize, cand: Vec<u32>) -> Vec<u32> {
        let mode = dist_mode();
        let prow = self.sp.codes.row_dyn(p);
        // mode 6 selects on sq8 codes, mode 7 on the Fisher store — in both
        // the PQ lut is dead work (mode 5 keeps its historical behavior, lut
        // unused but built).
        let lut_storage = if mode == 6 || mode == 7 { Vec::new() } else { self.sp.make_lut(self.sp.raw_row(p)) };
        let lut: &[f32] = &lut_storage;
        // D2: per-point prep + precomputed candidate keys (selection order and
        // the d(p,c2) RNG term share ONE key evaluation per candidate).
        let (rq1, rq1_prep, mut rq1_keys) = if mode == 5 {
            let rq1 = self.sp.rq1.as_ref().expect("rabitq1 mode without rq1 assets");
            let prep = rq1.prep(self.sp.raw_row(p));
            let keys: Vec<f32> = cand.iter().map(|&c2| rq1.key(&prep, c2 as usize)).collect();
            (Some(rq1), Some(prep), keys)
        } else {
            (None, None, Vec::new())
        };
        // RULING N mode 8: same shape, the mean_M3 voting scorer.
        let (rqm3, rqm3_prep, mut rkeys) = if mode == 8 {
            let rqm3 = self.sp.rqm3.as_ref().expect("rqm3 mode without rqm3 assets");
            let prep = rqm3.prep(self.sp.raw_row(p));
            let keys: Vec<f32> = cand.iter().map(|&c2| rqm3.key(&prep, c2 as usize)).collect();
            (Some(rqm3), Some(prep), keys)
        } else {
            (None, None, Vec::new())
        };
        let mut cand = cand;
        if mode == 5 || mode == 8 {
            // B4 (Sheriff): keys were computed PRE-dedup; the selection order
            // consumes them wholesale, then dpc2 below RECOMPUTES post-dedup —
            // position-shifted reuse is wrong (mode-5 comment verbatim).
            let keys: &Vec<f32> = if mode == 5 { &rq1_keys } else { &rkeys };
            let mut order: Vec<usize> = (0..cand.len()).collect();
            order.sort_by(|&a, &b| keys[a].partial_cmp(&keys[b]).unwrap_or(Ordering::Equal));
            let mut cand2 = Vec::with_capacity(cand.len());
            let mut keys2 = Vec::with_capacity(keys.len());
            for &ix in &order {
                cand2.push(cand[ix]);
                keys2.push(keys[ix]);
            }
            cand = cand2;
            if mode == 5 { rq1_keys = keys2; } else { rkeys = keys2; }
        } else {
            cand.sort_by(|&a, &b| {
                let (da, db) = if mode == 3 {
                    (self.sp.d_f32(p, a as usize), self.sp.d_f32(p, b as usize))
                } else if mode == 6 {
                    let sq = self.sp.sq8.as_ref().expect("sq8 mode without buildq assets");
                    (sq.d8(p, a as usize), sq.d8(p, b as usize))
                } else if mode == 7 {
                    (self.sp.d_f17(p, a as usize), self.sp.d_f17(p, b as usize))
                } else {
                    let da = Space::score_lut(&lut, self.sp.codes.row_dyn(a as usize), self.sp.ng);
                    let db = Space::score_lut(&lut, self.sp.codes.row_dyn(b as usize), self.sp.ng);
                    (da, db)
                };
                da.partial_cmp(&db).unwrap_or(Ordering::Equal)
            });
        }
        cand.dedup();
        cand.retain(|&c| c as usize != p);
        // d(p, c2) for every candidate, once (pair-independent)
        let dpc2: Vec<f32> = match mode {
            0 => cand.iter()
                .map(|&c2| self.sp.d_code(prow, self.sp.codes.row_dyn(c2 as usize)))
                .collect(),
            3 | 4 => cand.iter()
                .map(|&c2| self.sp.d_f32(p, c2 as usize))
                .collect(),
            6 => cand.iter()
                .map(|&c2| self.sp.sq8.as_ref().expect("sq8 mode").d8(p, c2 as usize))
                .collect(),
            7 => cand.iter()
                .map(|&c2| self.sp.d_f17(p, c2 as usize))
                .collect(),
            5 => cand.iter().enumerate()
                // position-shifted by the dedup/retain above: recompute by key
                // is wrong — instead recompute directly (same estimator, cheap).
                .map(|(_i, &c2)| rq1.unwrap().key(rq1_prep.as_ref().unwrap(), c2 as usize))
                .collect(),
            8 => cand.iter().enumerate()
                // same recompute discipline as mode 5 (B4).
                .map(|(_i, &c2)| rqm3.unwrap().key(rqm3_prep.as_ref().unwrap(), c2 as usize))
                .collect(),
            _ => cand.iter()
                .map(|&c2| Space::score_lut(&lut, self.sp.codes.row_dyn(c2 as usize), self.sp.ng))
                .collect(),
        };
        // GLASSFOOT X0 (Cell D): SSG angular prune — arms only with h2 in
        // metric distance modes; 2 = glass-faithful REPLACEMENT of the h2
        // distance test, 1 = stacked on top (verified no-op, kept for the
        // record). 0 = bit-identical h2.
        // F17 (mode 7) rides the SSG angular test in the Fisher space like
        // modes 3/4/6 in theirs.
        let ssg = if select_h2() && matches!(mode, 3 | 4 | 6 | 7) { ssg_mode() } else { 0 };
        let mut keep: Vec<u32> = Vec::with_capacity(self.r);
        let mut removed = vec![false; cand.len()];
        for i in 0..cand.len() {
            if removed[i] || keep.len() >= self.r {
                if keep.len() >= self.r {
                    break;
                }
                continue;
            }
            let c = cand[i];
            keep.push(c);
            let crow = self.sp.codes.row_dyn(c as usize);
            // lut for the kept node, built lazily and only in adc mode
            let mut clut_storage: Vec<f32> = Vec::new();
            let clut: Option<&[f32]> = if mode == 2 {
                clut_storage = self.sp.make_lut(self.sp.raw_row(c as usize));
                Some(&clut_storage)
            } else {
                None
            };
            // D2: the kept node's own prep, built lazily and only in rabitq1 mode
            let rq1_cprep = if mode == 5 {
                Some(rq1.unwrap().prep(self.sp.raw_row(c as usize)))
            } else {
                None
            };
            // RULING N mode 8: same lazy kept-node prep shape.
            let rqm3_cprep = if mode == 8 {
                Some(rqm3.unwrap().prep(self.sp.raw_row(c as usize)))
            } else {
                None
            };
            for j in (i + 1)..cand.len() {
                if removed[j] {
                    continue;
                }
                // remove c2 if d(c,c2) < alpha * d(p,c2)
                let dcc2 = if mode == 3 || mode == 4 {
                    self.sp.d_f32(c as usize, cand[j] as usize)
                } else if mode == 5 {
                    rq1.unwrap().key(rq1_cprep.as_ref().unwrap(), cand[j] as usize)
                } else if mode == 8 {
                    rqm3.unwrap().key(rqm3_cprep.as_ref().unwrap(), cand[j] as usize)
                } else if mode == 6 {
                    self.sp.sq8.as_ref().expect("sq8 mode").d8(c as usize, cand[j] as usize)
                } else if mode == 7 {
                    self.sp.d_f17(c as usize, cand[j] as usize)
                } else {
                    match clut {
                        Some(l) => Space::score_lut(l, self.sp.codes.row_dyn(cand[j] as usize), self.sp.ng),
                        None => self.sp.d_code(crow, self.sp.codes.row_dyn(cand[j] as usize)),
                    }
                };
                if select_h2() {
                    // h2 keep rule (published description, own code): the
                    // kept neighbor c evicts c2 iff c is closer to c2 than
                    // the construction point p is (alpha fixed at 1.0 — h2
                    // has no alpha dial).
                    if ssg == 2 {
                        // glass-faithful SSG: the ANGULAR test replaces the
                        // h2 distance test (glass nsg.hpp use_ssg branch).
                        if ssg_acute(dpc2[i] as f64, dpc2[j] as f64, dcc2 as f64) {
                            removed[j] = true;
                            SSG_PRUNED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    } else if (dcc2 as f64) < dpc2[j] as f64 {
                        removed[j] = true;
                    } else if ssg == 1 {
                        // stacked variant — documented no-op on sorted pools
                        // (see ssg_mode doc); kept for the A/B record.
                        if ssg_acute(dpc2[i] as f64, dpc2[j] as f64, dcc2 as f64) {
                            removed[j] = true;
                            SSG_PRUNED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                } else if (dcc2 as f64) < self.alpha * dpc2[j] as f64 {
                    removed[j] = true;
                }
            }
        }
        keep
    }
}

#[derive(PartialEq, Clone, Copy, Debug)]
struct ReverseOF(OF);
impl Eq for ReverseOF {}
impl Ord for ReverseOF {
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.cmp(&self.0) // reversed: BinaryHeap becomes a min-heap on OF
    }
}
impl PartialOrd for ReverseOF {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

/// One Vamana insertion step (shared by the 2 core passes and the attach phase).
/// GLASSFOOT X1 Arm 2 (YP_GF_NSG=1): the candidate set is the MERGE
/// visited ∪ out[p] ∪ kNNG[p] — glass's nsg search+merge architecture.
fn insert_node(g: &mut Vamana, p: usize, l: usize) {
    let mut cand = g.greedy(p, l);
    cand.extend_from_slice(&g.out[p]);
    if !g.knn.is_empty() {
        cand.extend_from_slice(&g.knn[p]);
    }
    let keep = g.prune(p, cand);
    g.out[p] = keep.clone();
    for &j in &keep {
        g.out[j as usize].push(p as u32);
        if g.out[j as usize].len() > g.r {
            let c2: Vec<u32> = g.out[j as usize].clone();
            let pruned = g.prune(j as usize, c2);
            g.out[j as usize] = pruned;
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 5 {
        eprintln!("Usage: {} <codes.u8> <meta.json> <payload.f32> <out.bin>", args[0]);
        std::process::exit(1);
    }
    let r: usize = env::var("YP_R").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    let l: usize = env::var("YP_L").ok().and_then(|v| v.parse().ok()).unwrap_or(50);
    let alpha = env::var("YP_ALPHA_MILLI").ok().and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(1200) as f64 / 1000.0;
    // Stage B2 (council R3): core-pass count (default 2 = bit-identical;
    // even pass = fwd shuffled order, odd pass = reversed).
    let n_passes: usize = env::var("YP_GF_PASSES").ok().and_then(|v| v.parse().ok())
        .unwrap_or(2usize).max(1);

    let t0 = Instant::now();
    let mut sp = Space::load(&args[1], &args[2], &args[3]);
    if prune_mode() == 5 {
        let rq1 = Rq1::load();
        assert_eq!(rq1.nr.len(), sp.n, "rq1 assets n {} != payload n {}", rq1.nr.len(), sp.n);
        sp.rq1 = Some(rq1);
    }
    if prune_mode() == 8 {
        let r = Rqm3::load();
        assert_eq!(r.nr.len(), sp.n, "rqm3 assets n {} != payload n {}", r.nr.len(), sp.n);
        sp.rqm3 = Some(r);
    }
    let buildq_sq8 = dist_mode() == 6;
    if buildq_sq8 {
        sp.sq8 = Some(Sq8::load(&sp));
    }
    // F17 (V17 Fisher-metric, mode 7): the local precision store is mmap'd
    // alongside the payload; the sq8 codes are NOT built (d8 unused).
    if dist_mode() == 7 {
        let path = env::var("YP_GF_F17_METRIC")
            .expect("YP_GF_BUILDQ=fisher requires YP_GF_F17_METRIC=<metric store>");
        sp.f17 = Some(F17::load(&path, sp.n, sp.pd));
        eprintln!("pq_vamana: F17 fisher metric store loaded: {} (K={} pd={})",
                  path, sp.f17.as_ref().unwrap().k, sp.pd);
    }
    let ssg_banner = if select_h2() && matches!(dist_mode(), 3 | 4 | 6 | 7) { ssg_mode() } else { 0 };
    // GLASSFOOT ELPIS arm (gf_elp): partition BEFORE anything that consumes the
    // StdRng stream; the arm's own k-means uses a separate xorshift, so OFF
    // builds draw the identical StdRng sequence as before (bit-identical).
    let plan: Option<Elplan> = if elp_on() {
        assert!(!matches!(dist_mode(), 5 | 8), "YP_GF_CLUSTER: rabitq1/rqm3 build modes (5/8) are not metric spaces — unsupported");
        eprintln!("elp mode ON: K={} rbridge={} rtop={} bsample={} kiters={} ksample={} (build space mode {})",
            elp_k(), elp_rbridge(), elp_rtop(), elp_bsample(), elp_kiters(), elp_ksample(), dist_mode());
        Some(elp_partition(&sp))
    } else {
        None
    };
    // ELPIS degree split: intra prune cap = R - R_bridge (full R restored for
    // the bridge phase after the attach pass; OFF = unchanged R).
    let r_eff = if elp_on() { r.saturating_sub(elp_rbridge()).max(1) } else { r };
    let n = sp.n;
    let n_build = env::var("YP_NBUILD").ok().and_then(|v| v.parse().ok())
        .unwrap_or(100000usize).min(n);
    let n_attach: usize = env::var("YP_NATTACH").ok().and_then(|v| v.parse().ok())
        .map(|x: usize| x.min(n - n_build)).unwrap_or(n - n_build);
    // V2-2 (2026-11-09): build seed exposed as YP_SEED (default 0x5DEECE =
    // champion-verbatim). Tooling knob only — touches no algorithm; default-path
    // bit-identity is enforced by the A3 control tripwire (edge FNV
    // 3610dc7be0082dfe must reproduce). The fidelity canary (~line 277) and the
    // nsg path keep the fixed constant (nsg is OFF in the champion recipe).
    let seed: u64 = env::var("YP_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(0x5DEECE);
    eprintln!("pq_vamana: n={} n_build={} n_attach={} R={} L={} alpha={} mode={} buildq={} select={} passes={} nsg={} nnd_k={} (seed {:#x}{})",
              n, n_build, n_attach, r, l, alpha,
              env::var("YP_PRUNE_MODE").unwrap_or_else(|_| "d2".into()),
              if buildq_sq8 { "sq8" } else { "off" },
              if ssg_banner == 2 { "h2>ssg" } else if ssg_banner == 1 { "h2+ssg" } else if select_h2() { "h2" } else { "off" }, n_passes,
              if nsg_on() { "on" } else { "off" }, if nsg_on() { nnd_k() } else { 0 },
              seed, if env::var("YP_SEED").is_ok() { " YP_SEED-override" } else { "" });

    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);

    // medoid: smallest avg d_code to a fixed sample (over the core subset)
    use rand::seq::IndexedRandom;
    let all: Vec<u32> = (0..n_build as u32).collect();
    let samp_a: Vec<u32> = all.choose_multiple(&mut rng, 4096.min(n_build)).cloned().collect();
    let samp_b: Vec<u32> = all.choose_multiple(&mut rng, 2048.min(n_build)).cloned().collect();
    let mut medoid = 0u32;
    let mut best_avg = f64::MAX;
    for &a in &samp_a {
        let da: f64 = samp_b.iter()
            .map(|&b| sp.d_code(sp.codes.row_dyn(a as usize), sp.codes.row_dyn(b as usize)) as f64)
            .sum();
        let avg = da / samp_b.len() as f64;
        if avg < best_avg {
            best_avg = avg;
            medoid = a;
        }
    }
    eprintln!("medoid={} avg_code_dist={:.3} [{:.1}s]", medoid, best_avg, t0.elapsed().as_secs_f64());

    // ELPIS: insertion order GROUPED BY CLUSTER (shuffled cluster blocks,
    // shuffled within a block) instead of one global shuffle.
    let mut order: Vec<u32> = if let Some(pl) = &plan {
        let mut corder: Vec<u32> = (0..elp_k() as u32).collect();
        corder.shuffle(&mut rng);
        let mut o: Vec<u32> = Vec::with_capacity(n_build);
        for &c in &corder {
            let mut block: Vec<u32> = pl.members[c as usize].iter()
                .copied().filter(|&u| (u as usize) < n_build).collect();
            block.shuffle(&mut rng);
            o.extend_from_slice(&block);
        }
        assert_eq!(o.len(), n_build, "elp grouped order must cover the core subset");
        o
    } else {
        let mut o: Vec<u32> = (0..n_build as u32).collect();
        o.shuffle(&mut rng);
        o
    };

    // GLASSFOOT X1 Arm 2: NN-Descent kNNG seed BEFORE the search passes.
    let knn: Vec<Vec<u32>> = if nsg_on() {
        assert!(!matches!(dist_mode(), 5 | 8), "YP_GF_NSG: rabitq1/rqm3 build modes (5/8) are not metric spaces — unsupported");
        let k = nnd_k();
        let iters = nnd_iters();
        eprintln!("nsg mode ON: NN-Descent seed k={} iters={} (build space mode {})", k, iters, dist_mode());
        nn_descent(&sp, k, iters, 0x5DEECE)
    } else {
        Vec::new()
    };

    let mut g = Vamana { sp: &sp, out: vec![Vec::new(); n], r: r_eff, alpha, medoid, knn };

    // core: n_passes over the shuffled subset (fwd, rev, fwd, ...)
    for pass in 0..n_passes {
        let tp = Instant::now();
        let ord: Vec<u32> = if pass == 0 { order.clone() } else { order.iter().rev().cloned().collect() };
        for (k, &p) in ord.iter().enumerate() {
            insert_node(&mut g, p as usize, l);
            if (k + 1) % 10000 == 0 {
                eprintln!("  core pass{} {}/{} ({:?})", pass, k + 1, n_build, tp.elapsed());
            }
        }
        let avg_deg = g.out.iter().take(n_build).map(|v| v.len()).sum::<usize>() as f64 / n_build as f64;
        eprintln!("core pass{} done avg_deg(core)={:.2} [{:.1}s total]", pass, avg_deg, t0.elapsed().as_secs_f64());
    }

    // attach: remaining nodes in natural order so the graph covers the corpus.
    // V2-2 S2 (2026-11-09, pre-reg PREREG_V2_2_CONSTRUCTION_20261109.md): build-time
    // schedule knob YP_ATTACH_STRIDE=S>0 attaches in stride order p = n_build +
    // (k*S mod n_attach) — a full permutation when gcd(S, n_attach)=1 (S is a
    // fixed constant, seed-independent; the RNG is untouched). OFF (default 0,
    // or any S with gcd(S,n_attach)!=1 -> loud refuse) = the natural-order loop
    // verbatim, bit-identical to the champion build path (A3-guarded).
    let attach_stride: usize = env::var("YP_ATTACH_STRIDE").ok()
        .and_then(|v| v.parse().ok()).unwrap_or(0);
    if attach_stride > 0 {
        let gcd = |mut a: usize, mut b: usize| { while b != 0 { let t = a % b; a = b; b = t; } a };
        assert!(gcd(attach_stride, n_attach) == 1,
            "YP_ATTACH_STRIDE={} not coprime with n_attach={} — not a permutation, refusing",
            attach_stride, n_attach);
    }
    if n_attach > 0 {
        let ta = Instant::now();
        for k in 0..n_attach {
            let p = if attach_stride == 0 { n_build + k }
                else { n_build + ((k * attach_stride) % n_attach) };
            insert_node(&mut g, p, l);
            if (k + 1) % 50000 == 0 {
                eprintln!("  attach {}/{} ({:?})", k + 1, n_attach, ta.elapsed());
            }
        }
        eprintln!("attach done [{:.1}s]", ta.elapsed().as_secs_f64());
    }

    // GLASSFOOT X1 Arm 2: connectivity repair (BFS from medoid + grafts).
    if nsg_on() {
        connectivity_repair(&mut g);
    }

    // GLASSFOOT ELPIS arm: inter-cluster bridge edges on top of the intra
    // graph (full-R cap for the total out-degree; directed, documented).
    let elp_bridges: u64 = if let Some(pl) = &plan {
        g.r = r; // total out-degree cap = R for intra+bridge
        elp_add_bridges(&mut g, pl)
    } else {
        0
    };

    let build_s = t0.elapsed().as_secs_f64();
    let avg_deg = g.out.iter().map(|v| v.len()).sum::<usize>() as f64 / n as f64;

    // ---- structural QA
    let mut hist = vec![0u64; r + 1]; // 0..=R
    let mut deg_sum = 0u64;
    for e in &g.out {
        deg_sum += e.len() as u64;
        hist[e.len().min(r)] += 1;
    }
    // asymmetric-edge rate on a 10k sample
    let qa_n = n.min(10000);
    let mut asy = 0u64;
    let mut tot_edges = 0u64;
    for i in 0..qa_n {
        for &j in &g.out[i] {
            tot_edges += 1;
            if !g.out[j as usize].contains(&(i as u32)) {
                asy += 1;
            }
        }
    }

    // ---- write YPFL v3
    let mut w = BufWriter::new(File::create(&args[4]).expect("create out"));
    w.write_all(b"YPFL").unwrap();
    w.write_all(&[3u8]).unwrap();
    let pd = sp.pd; // NATIVEd: payload dim rides the header's dim field
    for v in [pd as u64, r as u64, l as u64, 64u64, 1u64, medoid as u64, n as u64] {
        w.write_all(&v.to_le_bytes()).unwrap();
    }
    // arena: the real payload, streamed straight from the mmap
    w.write_all(&((n * pd) as u64).to_le_bytes()).unwrap();
    let mut written = 0usize;
    while written < sp.payload.len() {
        let end = (written + 8 * 1024 * 1024).min(sp.payload.len());
        w.write_all(&sp.payload[written..end]).unwrap();
        written = end;
    }
    // nodes: id = row index, off = i * pd (gate pairs rows 1:1 with codes)
    for i in 0..n {
        w.write_all(&(i as u64).to_le_bytes()).unwrap();
        w.write_all(&((i * pd) as u64).to_le_bytes()).unwrap();
    }
    // one layer: edges (to u32, cached f32 = D2 code-space dist) + off table
    let edges_len: u64 = g.out.iter().map(|e| e.len() as u64).sum();
    w.write_all(&edges_len.to_le_bytes()).unwrap();
    let mut off = Vec::with_capacity(n + 1);
    off.push(0u32);
    let mut fnv = 0xcbf2_9ce4_8422_2325u64; // edge-section checksum (determinism proof)
    for i in 0..n {
        let prow = sp.codes.row_dyn(i);
        for &j in &g.out[i] {
            w.write_all(&j.to_le_bytes()).unwrap();
            let d = sp.d_code(prow, sp.codes.row_dyn(j as usize));
            w.write_all(&d.to_le_bytes()).unwrap();
            for b in j.to_le_bytes().iter().chain(d.to_le_bytes().iter()) {
                fnv ^= *b as u64;
                fnv = fnv.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        off.push(off[i] + g.out[i].len() as u32);
    }
    for &o in &off {
        w.write_all(&o.to_le_bytes()).unwrap();
    }
    w.flush().unwrap();
    let size = std::fs::metadata(&args[4]).map(|m| m.len()).unwrap_or(0);

    let sq8_pearson = sp.sq8.as_ref().map(|s| s.pearson);
    println!("{{\"build_s\":{:.1},\"n\":{},\"n_build\":{},\"n_attach\":{},\"R\":{},\"L\":{},\"alpha\":{},\"medoid\":{},\"avg_deg\":{:.3},\"asym_rate\":{:.4},\"file_bytes\":{},\"edge_fnv\":\"{:016x}\",\"buildq\":{},\"select\":{},\"passes\":{},\"sq8_pearson\":{},\"ssg_pruned\":{},\"nsg\":{},\"nnd_k\":{},\"elp_k\":{},\"rbridge\":{},\"bridges\":{}}}",
             build_s, n, n_build, n_attach, r, l, alpha, medoid, avg_deg,
             asy as f64 / tot_edges.max(1) as f64, size, fnv,
             if buildq_sq8 { "\"sq8\"" } else if dist_mode() == 7 { "\"fisher\"" } else { "\"off\"" },
             if ssg_banner == 2 { "\"h2>ssg\"" } else if ssg_banner == 1 { "\"h2+ssg\"" } else if select_h2() { "\"h2\"" } else { "\"off\"" }, n_passes,
             sq8_pearson.map(|p| format!("{:.5}", p)).unwrap_or_else(|| "null".into()),
             SSG_PRUNED.load(std::sync::atomic::Ordering::Relaxed),
             if nsg_on() { "true" } else { "false" },
             if nsg_on() { nnd_k() } else { 0 },
             elp_k(), elp_rbridge(), elp_bridges);
    eprintln!("QA degree histogram (deg 0..={}): {:?}", r, hist);
    eprintln!("build complete: {:.1}s, file {} bytes, edge_fnv={:016x}", build_s, size, fnv);
}
