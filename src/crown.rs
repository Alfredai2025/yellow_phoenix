//! crown.rs — payload-free crown engine core (Crown Build Step 4, 2026-10-11).
//!
//! Implements the rung-4 spec locked in Entry 796 and scored by registry P11
//! (Entry 797): stage 1 = route candidates by M=4 centroid-distance cell
//! union (R=8, C=256 kmeans route, 1 B/vec) with a W cap on the pool; stage 2
//! = per-dim b=2 Lloyd-Max codec re-rank (32 B/vec, ADC via per-query LUT);
//! top-10 by codec score. ZERO payload — total storage is the pack itself.
//!
//! Ported from /Users/mac/yp_ann/probe_fusion_rung4.py. Semantics preserved;
//! two documented, immaterial differences (P11 interval covers both):
//!   1. Ranking score: the probe uses s2 = 2*r.q - |r|^2 - |q|^2; here the
//!      algebraically identical dist^2 = sum_d (r_d - q_d)^2 is ranked
//!      ascending. Identical reals, different f32 rounding order.
//!   2. Summation order: sequential per-dimension here vs numpy pairwise/BLAS
//!      in the probe. b=2 code ties make most boundary items exactly equal,
//!      so order differences move only near-tie boundaries.
//!
//! std-only. The Swift/app side (Step 5) links this module via the existing
//! FFI pattern: `crown_ffi_query_top10` at the bottom.

use std::fs;

/// Locked rung-4 spec constants.
pub const SPEC_C: usize = 256;      // route cells (R = 8 bits)
pub const SPEC_M: usize = 4;        // centroid-distance multi-probe
pub const SPEC_W: usize = 30_000;   // candidate pool cap

/// The crown pack: little-endian raw files (see yp_ann/pack_crown.py).
pub struct CrownPack {
    pub n: usize,
    pub d: usize,
    pub nq: usize,
    k_levels: usize,     // codec levels per dim (2^bits)
    centroids: Vec<f32>, // C*d
    cells: Vec<u8>,      // N (row order)
    order: Vec<u32>,     // row ids sorted by cell (stable)
    coffs: Vec<usize>,   // C+1 offsets into `order`
    dcen: Vec<f32>,      // N, ||x - centroid_cell||^2 (route score for the W cap)
    books: Vec<f32>,     // d * k_levels, sorted per-dim levels (k_levels = 2^bits)
    codes: Vec<u8>,      // N*d, per-dim codes 0..3
    mu: Vec<f32>,        // d
    queries: Vec<f32>,   // nq*d
    gt: Vec<i32>,        // nq*10
    rx: Vec<f32>,        // N, per-vector ||recon||^2 (for the s2 = 2*r.q - rx - qx ranking,
                         // the probe's exact formula — see module doc note 1)
}

/// Packed unpack, `bits` per dim (1/2/4/8), LSB-first fields: byte b holds
/// dims (8/bits)*b.., field k at bits k..k+bits.
fn unpack_bits(packed: &[u8], n: usize, d: usize, bits: usize) -> Vec<u8> {
    let mut out = vec![0u8; n * d];
    let per_byte = 8 / bits;
    let row = d.div_ceil(per_byte);   // dims may not divide per_byte (e.g. 25d @ 1 bit)
    let mask = (1u8 << bits) - 1;
    for i in 0..n {
        for b in 0..row {
            let byte = packed[i * row + b];
            for k in 0..per_byte {
                let dim = per_byte * b + k;
                if dim < d {
                    out[i * d + dim] = (byte >> (bits * k)) & mask;
                }
            }
        }
    }
    out
}

fn read_bytes(path: &str) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|e| format!("crown pack read {path}: {e}"))
}

fn f32s(bytes: &[u8], tag: &str) -> Result<Vec<f32>, String> {
    if bytes.len() % 4 != 0 {
        return Err(format!("crown pack {tag}: bad f32 length {}", bytes.len()));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// Pub wrapper for the exact-L2 kernel (P22 bench, onebit path).
pub fn l2_exact_pub(q: &[f32], p: &[f32]) -> f32 {
    l2_exact(q, p, q.len())
}

/// Exact L2 over `d` dims, NEON-accelerated on aarch64 (fallback scalar).
/// No gathers — pure subtract/FMA, the bandwidth-bound friendliest loop.
#[inline]
fn l2_exact(q: &[f32], p: &[f32], d: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut acc = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 4 <= d {
            let va = vld1q_f32(q.as_ptr().add(i));
            let vp = vld1q_f32(p.as_ptr().add(i));
            let diff = vsubq_f32(va, vp);
            acc = vmlaq_f32(acc, diff, diff);
            i += 4;
        }
        let mut out = [0f32; 4];
        vst1q_f32(out.as_mut_ptr(), acc);
        let mut s = out.iter().sum::<f32>();
        while i < d {
            let v = q[i] - p[i];
            s += v * v;
            i += 1;
        }
        return s;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut s = 0f32;
        for i in 0..d {
            let v = q[i] - p[i];
            s += v * v;
        }
        s
    }
}

/// Exact IEEE half -> f32 (all cases: normal, subnormal, inf, nan).
#[inline]
fn f16_bits_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            let mut e2 = 113u32; // 127 - 14
            let mut mm = m;
            while mm & 0x400 == 0 { mm <<= 1; e2 -= 1; }
            (s << 31) | (e2 << 23) | ((mm & 0x3ff) << 13)
        }
    } else if e == 0x1f {
        (s << 31) | 0x7f80_0000 | (m << 13)
    } else {
        (s << 31) | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// Exact L2 vs an fp16 payload (u16 bits per dim), computed in f32 via a
/// 65536-entry decode LUT (built once; 256KB L2-resident).
fn f16_lut() -> &'static [f32; 65536] {
    static LUT: std::sync::OnceLock<Box<[f32; 65536]>> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut v = Box::new([0f32; 65536]);
        for h in 0..65536u32 {
            v[h as usize] = f16_bits_to_f32(h as u16);
        }
        v
    })
}

#[inline]
fn l2_exact_f16(q: &[f32], p16: &[u16], d: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let lut = f16_lut();
        let mut acc = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 4 <= d {
            let mut dec = [0f32; 4];
            for k in 0..4 {
                dec[k] = *lut.get_unchecked(p16[i + k] as usize);
            }
            let vp = vld1q_f32(dec.as_ptr());
            let va = vld1q_f32(q.as_ptr().add(i));
            let diff = vsubq_f32(va, vp);
            acc = vmlaq_f32(acc, diff, diff);
            i += 4;
        }
        let mut out = [0f32; 4];
        vst1q_f32(out.as_mut_ptr(), acc);
        let mut s = out.iter().sum::<f32>();
        while i < d {
            let v = q[i] - lut[p16[i] as usize];
            s += v * v;
            i += 1;
        }
        return s;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let lut = f16_lut();
        let mut s = 0f32;
        for i in 0..d {
            let v = q[i] - lut[p16[i] as usize];
            s += v * v;
        }
        s
    }
}


impl CrownPack {
    pub fn load(dir: &str) -> Result<CrownPack, String> {
        let p = |name: &str| format!("{dir}/{name}");
        let centroids = f32s(&read_bytes(&p("centroids.f32"))?, "centroids")?;
        let cells = read_bytes(&p("cells.u8"))?;
        let dcen = f32s(&read_bytes(&p("dcen.f32"))?, "dcen")?;
        let books = f32s(&read_bytes(&p("books2b.f32"))?, "books")?;
        let mu = f32s(&read_bytes(&p("mu.f32"))?, "mu")?;
        let d = mu.len();
        let codes_raw = read_bytes(&p("codes2b.u8"))?;
        // Slim packs store codes 2-bit packed (n*d/4 bytes): dim d lives in
        // byte d/4, bits (d%4)*2..+2, LSB-first. Unpack at load so adc() stays
        // fast; fat packs (n*d bytes) pass through unchanged.
        let n = cells.len();
        let row_of = |bits: usize| n * ((d * bits + 7) / 8);   // n * ceil(d*bits/8)
        let codes = match codes_raw.len() {
            l if l == n * d => codes_raw,                       // unpacked (b=8)
            l if l == row_of(1) => unpack_bits(&codes_raw, n, d, 1),
            l if l == row_of(2) => unpack_bits(&codes_raw, n, d, 2),
            l if l == row_of(4) => unpack_bits(&codes_raw, n, d, 4),
            l => return Err(format!("crown pack codes2b: bad length {l} for n={n}, d={d}")),
        };
        let queries = f32s(&read_bytes(&p("queries.f32"))?, "queries")?;
        let gt_b = read_bytes(&p("gt.i32"))?;
        let gt: Vec<i32> = gt_b
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let c = SPEC_C;
        let n = cells.len();
        let d = mu.len();
        let nq = gt.len() / 10;
        if centroids.len() != c * d || dcen.len() != n || books.len() % d != 0
            || codes.len() != n * d || queries.len() != nq * d || gt.len() != nq * 10
        {
            return Err(format!(
                "crown pack shape mismatch: n={n} d={d} c={c} nq={nq} centroids={} dcen={} books={} codes={} q={} gt={}",
                centroids.len(), dcen.len(), books.len(), codes.len(), queries.len(), gt.len()
            ));
        }
        let klevels = books.len() / d;    // 2^bits per dim (b=1 -> 2, b=2 -> 4, ...)
        // rx per vector: ||book_level + mu||^2 over the decoded dims (O(N*d) once)
        let kl = books.len() / d;
        let mut rx = vec![0f32; n];
        for i in 0..n {
            let base = i * d;
            let mut acc = 0f32;
            for dim in 0..d {
                let r = books[dim * kl + codes[base + dim] as usize] + mu[dim];
                acc += r * r;
            }
            rx[i] = acc;
        }
        // cell-sorted order + offsets (probe: np.argsort(cell, kind='stable'))
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_by_key(|&i| cells[i as usize]);
        let mut coffs = vec![0usize; c + 1];
        for cell_id in 0..c {
            coffs[cell_id] = order.partition_point(|&i| cells[i as usize] < cell_id as u8);
        }
        coffs[c] = n;
        Ok(CrownPack { n, d, nq, k_levels: klevels, centroids, cells, order, coffs, dcen, books, codes, mu, queries, gt, rx })
    }

    /// Per-query dot LUT: lut[dim*k_levels + k] = q_d * (book + mu) — the
    /// probe's s2 = 2*r.q - rx - qx ranking (probe_fusion_rung4.py verbatim).
    fn lut(&self, q: &[f32]) -> Vec<f32> {
        let d = self.d;
        let kl = self.k_levels;
        let mut lut = vec![0f32; d * kl];
        for dim in 0..d {
            for k in 0..kl {
                lut[dim * kl + k] = q[dim] * (self.books[dim * kl + k] + self.mu[dim]);
            }
        }
        lut
    }

    /// Dot term of one vector: sum_d q_d * recon_d (pair with precomputed rx).
    #[inline]
    fn adc(&self, lut: &[f32], id: u32) -> f32 {
        let d = self.d;
        let base = id as usize * d;
        let mut acc = 0f32;
        for dim in 0..d {
            acc += lut[dim * self.k_levels + self.codes[base + dim] as usize];
        }
        acc
    }

    /// AVX2 gather ADC: scores for 8 docs in one pass (b=8, 256-entry LUT).
    /// Doc-major codes, doc ids arbitrary: byte offsets gathered via an
    /// aligned i32 gather + variable shift (srlv), then the LUT gather.
    /// Exact same summation terms as `adc` (order differs per-lane only).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn adc8_avx2(&self, lut: &[f32], docs: &[u32; 8]) -> [f32; 8] {
        use std::arch::x86_64::*;
        let d = self.d;
        let kl = self.k_levels;
        let codes = self.codes.as_ptr();
        let mut acc = _mm256_setzero_ps();
        // per-doc byte offsets for this dim round; base dim*n folded in-loop
        for dim in 0..d {
            // byte offset of docs[j]'s code at this dim (doc-major codes)
            let mut offs = [0i32; 8];
            for j in 0..8 {
                offs[j] = (docs[j] as usize * d + dim) as i32;
            }
            let voff = _mm256_loadu_si256(offs.as_ptr() as *const __m256i);
            let aligned = _mm256_srli_epi32(voff, 2);           // /4
            let lane = _mm256_and_si256(voff, _mm256_set1_epi32(3)); // %4
            let shift = _mm256_slli_epi32(lane, 3);             // *8 bits
            let raw = _mm256_i32gather_epi32(codes as *const i32, aligned, 4);
            let byte = _mm256_and_si256(_mm256_srlv_epi32(raw, shift),
                                        _mm256_set1_epi32(0xFF));
            // LUT gather: base lut + dim*kl (4-aligned), index = code, scale 4
            let vals = _mm256_i32gather_ps(lut.as_ptr().add(dim * kl) as *const f32,
                                           byte, 4);
            acc = _mm256_add_ps(acc, vals);
        }
        let mut out = [0f32; 8];
        _mm256_storeu_ps(out.as_mut_ptr(), acc);
        out
    }

    // ---- Step-1 batch kernels over PACKED b=4 codes (2026-10-09) ----------
    //
    // The walk today decodes packed 4-bit Lloyd-Max codes to f32 before the
    // HNSW step; these kernels score candidates directly against the pack.
    // Packed layout is the CURRENT pipeline's b4 convention — identical to
    // unpack_bits(bits=4) above and to pack_crown_ladder.py's `g << bits*k`:
    // dim d lives in byte d/2, nibble (d%2)*4 (low nibble = even dim),
    // LSB-first; row = d/2 bytes (384d -> 192B). LUT layout matches lut():
    // lut[dim*16 + k] = q_d * (book_k + mu_d). Every kernel accumulates each
    // candidate over dims in ASCENDING order — the same summation terms and
    // order as `adc` — so scores are bit-identical to the scalar path.

    /// Scalar ADC over one packed b=4 code — the packed twin of `adc`
    /// (baseline access pattern; kept bit-exact with the batch kernels).
    /// SAFETY: `codes` must hold >= (id+1)*row bytes (row = d/2), `lut`
    /// >= d*16 entries, d even.
    #[inline]
    pub unsafe fn adc_packed4(codes: &[u8], d: usize, lut: &[f32], id: u32) -> f32 {
        let row = d / 2;
        let base = id as usize * row;
        let mut acc = 0f32;
        for dim in 0..d {
            let b = *codes.get_unchecked(base + (dim >> 1));
            let nib = (b >> ((dim & 1) * 4)) & 0x0F;
            acc += *lut.get_unchecked(dim * 16 + nib as usize);
        }
        acc
    }

    /// aarch64 NEON batch-8 ADC over packed b=4 codes — the drop-in aarch64
    /// twin of adc8_avx2 semantics: same LUT, same per-lane ascending-dim
    /// summation, same [f32; 8] output (bit-identical to adc_packed4 per
    /// lane). NEON has no gather, so the per-dim 16-entry f32 LUT lookup is
    /// 8 scalar L1 loads per dim (the same trade FAISS's NEON ADC makes);
    /// the nibble unpack path and the 8-lane accumulation are vectorized.
    /// SAFETY: `codes` must hold >= (max(docs)+1)*row bytes (row = d/2),
    /// `lut` >= d*16 entries, d even. Docs may repeat.
    #[cfg(target_arch = "aarch64")]
    pub unsafe fn adc8_neon(codes: &[u8], d: usize, lut: &[f32], docs: &[u32; 8]) -> [f32; 8] {
        use std::arch::aarch64::*;
        let row = d / 2;
        let lutp = lut.as_ptr();
        // per-doc byte bases for this dim pair round
        let bases: [usize; 8] = core::array::from_fn(|j| docs[j] as usize * row);
        let mut acc0 = vdupq_n_f32(0.0); // docs 0..3
        let mut acc1 = vdupq_n_f32(0.0); // docs 4..7
        let mut t = 0;
        while t < row {
            let dim = 2 * t;
            // SAFETY: dim+1 < d; lut rows dim*16 and dim*16+16 are in-bounds.
            let lut0 = lutp.add(dim * 16);
            let lut1 = lut0.add(16);
            let mut lo = [0f32; 8];
            let mut hi = [0f32; 8];
            for j in 0..8 {
                // one byte carries dims 2t (low nibble) and 2t+1 (high)
                let b = *codes.get_unchecked(bases[j] + t);
                lo[j] = *lut0.add((b & 0x0F) as usize);
                hi[j] = *lut1.add((b >> 4) as usize);
            }
            acc0 = vaddq_f32(acc0, vld1q_f32(lo.as_ptr())); // dim 2t,   docs 0..3
            acc0 = vaddq_f32(acc0, vld1q_f32(hi.as_ptr())); // dim 2t+1, docs 0..3
            acc1 = vaddq_f32(acc1, vld1q_f32(lo.as_ptr().add(4)));
            acc1 = vaddq_f32(acc1, vld1q_f32(hi.as_ptr().add(4)));
            t += 1;
        }
        let mut out = [0f32; 8];
        vst1q_f32(out.as_mut_ptr(), acc0);
        vst1q_f32(out.as_mut_ptr().add(4), acc1);
        out
    }

    /// AVX2 gather ADC over packed b=4 codes — adc8_avx2's exact two-gather
    /// structure (aligned i32 gather for the code byte via variable shift,
    /// then the f32 LUT gather), with packed-nibble addressing: byte offset
    /// id*row + dim/2, nibble select by dim&1. Bit-identical per lane to
    /// adc_packed4. For benches on x86_64 targets without AVX-512.
    /// SAFETY: same contract as adc8_neon; requires AVX2 (caller checks
    /// is_x86_feature_detected!("avx2")).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    pub unsafe fn adc8_avx2_packed4(
        codes: &[u8],
        d: usize,
        lut: &[f32],
        docs: &[u32; 8],
    ) -> [f32; 8] {
        use std::arch::x86_64::*;
        let row = d / 2;
        let cp = codes.as_ptr();
        let mut acc = _mm256_setzero_ps();
        for dim in 0..d {
            // byte offset of docs[j]'s code byte at this dim (row = d/2 B)
            let mut offs = [0i32; 8];
            for j in 0..8 {
                offs[j] = (docs[j] as usize * row + (dim >> 1)) as i32;
            }
            let voff = _mm256_loadu_si256(offs.as_ptr() as *const __m256i);
            let aligned = _mm256_srli_epi32(voff, 2);            // /4
            let lane = _mm256_and_si256(voff, _mm256_set1_epi32(3)); // %4
            let shift = _mm256_slli_epi32(lane, 3);            // *8 bits
            let raw = _mm256_i32gather_epi32(cp as *const i32, aligned, 4);
            let byte = _mm256_and_si256(_mm256_srlv_epi32(raw, shift),
                                        _mm256_set1_epi32(0xFF));
            // nibble select: low for even dim, high for odd dim
            let nib = if dim & 1 == 0 {
                _mm256_and_si256(byte, _mm256_set1_epi32(0x0F))
            } else {
                _mm256_srli_epi32(byte, 4)
            };
            let vals = _mm256_i32gather_ps(lut.as_ptr().add(dim * 16), nib, 4);
            acc = _mm256_add_ps(acc, vals);
        }
        let mut out = [0f32; 8];
        _mm256_storeu_ps(out.as_mut_ptr(), acc);
        out
    }

    /// Whether the 8-wide gather path may run (x86_64 + AVX2 + 256-entry LUT).
    fn simd8_ok(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            self.k_levels == 256
                && std::env::var("YP_CROWN_SIMD").ok().as_deref() != Some("off")
                && std::arch::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// P22 accessor: route_pool is already pub; this alias documents intent.
    pub fn route_pool_pub(&self, q: &[f32], m: usize, w: usize) -> Vec<u32> {
        self.route_pool(q, m, w)
    }

    /// P23: split the pack's 2-bit codes into two popcount planes.
    /// Plane bit for dim i sits at byte i/8, bit 7-(i%8) (self-consistent
    /// convention; popcount only needs both sides to match). Cost: one pass.
    pub fn two_bit_planes(&self) -> (Vec<u8>, Vec<u8>) {
        assert_eq!(self.d % 8, 0);
        let row = self.d / 8;
        let mut p0 = vec![0u8; self.n * row];
        let mut p1 = vec![0u8; self.n * row];
        for id in 0..self.n {
            for dim in 0..self.d {
                let c = self.codes[id * self.d + dim] & 3;
                let bit = 1u8 << (7 - (dim % 8));
                if c & 1 != 0 { p0[id * row + dim / 8] |= bit; }
                if c & 2 != 0 { p1[id * row + dim / 8] |= bit; }
            }
        }
        (p0, p1)
    }

    /// P23: encode a query into two planes using the pack books (nearest of
    /// k_levels levels per dim), same bit layout as `two_bit_planes`.
    pub fn encode_query_planes(&self, q: &[f32]) -> ([u8; 16], [u8; 16]) {
        let d = self.d;
        assert!(d <= 128, "plane layout sized for d<=128");
        let mut q0 = [0u8; 16];
        let mut q1 = [0u8; 16];
        let kl = self.k_levels;
        for dim in 0..d {
            let mut best = 0usize;
            let mut bd = f32::MAX;
            for k in 0..kl {
                let v = self.books[dim * kl + k] + self.mu[dim];
                let dd = (v - q[dim]).abs();
                if dd < bd { bd = dd; best = k; }
            }
            let bit = 1u8 << (7 - (dim % 8));
            if best & 1 != 0 { q0[dim / 8] |= bit; }
            if best & 2 != 0 { q1[dim / 8] |= bit; }
        }
        (q0, q1)
    }

    /// P25/YPC: seed doc for graph warm-start — the pool member closest to
    /// its cell centroid (route-local ground). O(pool), no full scan.
    pub fn closest_doc(&self, q: &[f32], m: usize, w: usize) -> u32 {
        let pool = self.route_pool(q, m, w);
        pool.iter()
            .copied()
            .min_by(|&a, &b| {
                self.dcen[a as usize]
                    .partial_cmp(&self.dcen[b as usize])
                    .unwrap()
                    .then(a.cmp(&b))
            })
            .unwrap_or(0)
    }

    /// Query j (d f32s) — fusion bench accessor.
    pub fn query_vec(&self, j: usize) -> &[f32] {
        &self.queries[j * self.d..(j + 1) * self.d]
    }

    /// GT row j (10 i32s) — fusion bench accessor.
    pub fn gt_vec(&self, j: usize) -> &[i32] {
        &self.gt[j * 10..j * 10 + 10]
    }

    /// P21 FUSION, fp16 payload variant: same route/pre-rank, exact L2 vs
    /// fp16-stored payload (halves verify bandwidth; recall guarded).
    pub fn query_top10_verify16(
        &self,
        q: &[f32],
        m: usize,
        w: usize,
        payload16: &[u16],
        pre_rank: usize,
    ) -> ([u32; 10], usize) {
        let (pool, _scores_first) = (self.route_pool(q, m, w), ());
        let d = self.d;
        let candidates: Vec<u32> = if pre_rank > 0 && pre_rank < pool.len() {
            let lut = self.lut(q);
            let mut scored: Vec<(f32, u32)> = pool
                .iter()
                .map(|&id| (2.0 * self.adc(&lut, id) - self.rx[id as usize], id))
                .collect();
            scored.select_nth_unstable_by(pre_rank, |a, b| {
                b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1))
            });
            scored.truncate(pre_rank);
            scored.into_iter().map(|(_, id)| id).collect()
        } else {
            pool.clone()
        };
        let mut top_s = [f32::MAX; 10];
        let mut top_i = [u32::MAX; 10];
        for &id in &candidates {
            let base = id as usize * d;
            let dist = l2_exact_f16(q, &payload16[base..base + d], d);
            if dist < top_s[9] {
                let mut k = 9;
                while k > 0 && dist < top_s[k - 1] {
                    top_s[k] = top_s[k - 1];
                    top_i[k] = top_i[k - 1];
                    k -= 1;
                }
                top_s[k] = dist;
                top_i[k] = id;
            }
        }
        (top_i, pool.len())
    }

    /// P21 FUSION: route pool -> optional codec pre-rank (keep `pre_rank`
    /// best by ADC; 0 = verify the whole pool) -> EXACT L2 verify against the
    /// raw payload -> top-10. Recall ceiling = pool coverage (P17); the
    /// ordering is exact, so the ceiling is reachable. Returns (top10, pool).
    /// k-generic variant (P25 VIBE protocol: k=100). Pass k=10 via the
    /// query_top10_verify wrapper for all pre-existing banked callers.
    pub fn query_topk_verify(
        &self,
        q: &[f32],
        m: usize,
        w: usize,
        payload: &[f32],
        pre_rank: usize,
        k: usize,
    ) -> (Vec<u32>, usize) {
        let pool = self.route_pool(q, m, w);
        let d = self.d;
        let candidates: Vec<u32> = if pre_rank > 0 && pre_rank < pool.len() {
            let lut = self.lut(q);
            let mut scored: Vec<(f32, u32)> = pool
                .iter()
                .map(|&id| (2.0 * self.adc(&lut, id) - self.rx[id as usize], id))
                .collect();
            scored.select_nth_unstable_by(pre_rank, |a, b| {
                b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1))
            });
            scored.truncate(pre_rank);
            scored.into_iter().map(|(_, id)| id).collect()
        } else {
            pool.clone()
        };
        let mut top_s = vec![f32::MAX; k];
        let mut top_i = vec![u32::MAX; k];
        for &id in &candidates {
            let base = id as usize * d;
            let dist = l2_exact(q, &payload[base..base + d], d);
            if dist < top_s[k - 1] {
                let mut kk = k - 1;
                while kk > 0 && dist < top_s[kk - 1] {
                    top_s[kk] = top_s[kk - 1];
                    top_i[kk] = top_i[kk - 1];
                    kk -= 1;
                }
                top_s[kk] = dist;
                top_i[kk] = id;
            }
        }
        (top_i, pool.len())
    }

    /// Banked k=10 entry point (unchanged semantics for all prior benches).
    pub fn query_top10_verify(
        &self,
        q: &[f32],
        m: usize,
        w: usize,
        payload: &[f32],
        pre_rank: usize,
    ) -> ([u32; 10], usize) {
        let (v, plen) = self.query_topk_verify(q, m, w, payload, pre_rank, 10);
        (v.try_into().unwrap(), plen)
    }

    /// Stage 1: route candidates — top-M cells by query-centroid distance,
    /// union of their members, capped at `w` by ascending dcen (probe: same).
    pub fn route_pool(&self, q: &[f32], m: usize, w: usize) -> Vec<u32> {
        let c = SPEC_C;
        let mut cd: Vec<(f32, usize)> = Vec::with_capacity(c);
        for cell in 0..c {
            let mut s = 0f32;
            for dim in 0..self.d {
                let v = q[dim] - self.centroids[cell * self.d + dim];
                s += v * v;
            }
            cd.push((s, cell));
        }
        cd.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
        let mut pool: Vec<u32> = Vec::new();
        for &(_, cell) in cd.iter().take(m) {
            pool.extend_from_slice(&self.order[self.coffs[cell]..self.coffs[cell + 1]]);
        }
        if pool.len() > w {
            // O(U) selection, not O(U log U) sort — the probe's argpartition
            // semantics (nth smallest at w, partition around it), P20-server.
            pool.select_nth_unstable_by(w, |&a, &b| {
                self.dcen[a as usize]
                    .partial_cmp(&self.dcen[b as usize])
                    .unwrap()
                    .then(a.cmp(&b))
            });
            pool.truncate(w);
        }
        pool
    }

    /// Full composition query path: route pool -> codec re-rank -> top-10 ids.
    pub fn query_top10(&self, q: &[f32], m: usize, w: usize) -> [u32; 10] {
        let pool = self.route_pool(q, m, w);
        let lut = self.lut(q);
        let qx: f32 = q.iter().map(|v| v * v).sum();
        let mut top_s = [f32::NEG_INFINITY; 10];
        let mut top_i = [u32::MAX; 10];
        let mut push = |s: f32, id: u32, top_s: &mut [f32; 10], top_i: &mut [u32; 10]| {
            if s > top_s[9] {
                let mut k = 9;
                while k > 0 && s > top_s[k - 1] {
                    top_s[k] = top_s[k - 1];
                    top_i[k] = top_i[k - 1];
                    k -= 1;
                }
                top_s[k] = s;
                top_i[k] = id;
            }
        };
        if self.simd8_ok() {
            #[cfg(target_arch = "x86_64")]
            let mut it = pool.chunks_exact(8);
            #[cfg(target_arch = "x86_64")]
            for ch in &mut it {
                let docs: [u32; 8] = ch.try_into().unwrap();
                let dots = unsafe { self.adc8_avx2(&lut, &docs) };
                for (j, &id) in ch.iter().enumerate() {
                    let s = 2.0 * dots[j] - self.rx[id as usize] - qx;
                    push(s, id, &mut top_s, &mut top_i);
                }
            }
            #[cfg(target_arch = "x86_64")]
            for &id in it.remainder() {
                let s = 2.0 * self.adc(&lut, id) - self.rx[id as usize] - qx;
                push(s, id, &mut top_s, &mut top_i);
            }
        } else {
            for &id in &pool {
                let s = 2.0 * self.adc(&lut, id) - self.rx[id as usize] - qx;
                push(s, id, &mut top_s, &mut top_i);
            }
        }
        let _ = top_s;
        top_i
    }

    /// P11 guard: flat full-pool codec recall@10 over all N (no route stage).
    pub fn guard_flat(&self, nq: usize) -> f64 {
        self.bench_inner(nq, |pack, q| {
            let lut = pack.lut(q);
            let qx: f32 = q.iter().map(|v| v * v).sum();
            let mut top_s = [f32::NEG_INFINITY; 10];
            let mut top_i = [u32::MAX; 10];
            for id in 0..pack.n as u32 {
                let s = 2.0 * pack.adc(&lut, id) - pack.rx[id as usize] - qx;
                if s > top_s[9] {
                    let mut k = 9;
                    while k > 0 && s > top_s[k - 1] {
                        top_s[k] = top_s[k - 1];
                        top_i[k] = top_i[k - 1];
                        k -= 1;
                    }
                    top_s[k] = s;
                    top_i[k] = id;
                }
            }
            top_i
        })
    }

    /// Composition bench (the P11a cell): recall@10 + wall seconds, threaded.
    pub fn bench(&self, nq: usize, m: usize, w: usize) -> (f64, f64) {
        let t0 = std::time::Instant::now();
        let rec = self.bench_inner(nq, |pack, q| pack.query_top10(q, m, w));
        (rec, t0.elapsed().as_secs_f64())
    }

    /// Run `path` for queries 0..nq across std threads, recall vs gt.
    /// Thread count overridable via YP_CROWN_THREADS (VIBE protocol = 1 core).
    fn bench_inner(&self, nq: usize, path: impl Fn(&CrownPack, &[f32]) -> [u32; 10] + Sync + Send) -> f64 {
        let nq = nq.min(self.nq);
        let nthreads = std::env::var("YP_CROWN_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|v| v.get())
                    .unwrap_or(4)
            })
            .min(nq)
            .max(1);
        let chunks: Vec<Vec<usize>> = (0..nq)
            .map(|i| i)
            .collect::<Vec<usize>>()
            .chunks((nq + nthreads - 1) / nthreads)
            .map(|c| c.to_vec())
            .collect();
        let mut hits = 0usize;
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for ch in chunks {
                let path = &path;
                handles.push(s.spawn(move || {
                    let mut h = 0usize;
                    for &qi in &ch {
                        let q = &self.queries[qi * self.d..qi * self.d + self.d];
                        let top = path(self, q);
                        for &id in &top {
                            if self.gt[qi * 10..qi * 10 + 10].contains(&(id as i32)) {
                                h += 1;
                            }
                        }
                    }
                    h
                }));
            }
            for h in handles {
                hits += h.join().unwrap_or(0);
            }
        });
        hits as f64 / (nq * 10) as f64
    }
}

// ---- Step-5 FFI surface (same pattern as ffi_flat_pack.rs) ----------------

use std::os::raw::c_char;

/// Composition query path for one query vector (len = pack d).
/// Returns recall-style top-10 ids through out (len 10). Returns -1.0 on bad input.
#[no_mangle]
pub extern "C" fn crown_ffi_query_top10(
    handle: *const CrownPack,
    q: *const f32,
    out: *mut u32,
) -> i32 {
    let pack = unsafe {
        if handle.is_null() {
            return -1;
        }
        &*handle
    };
    let q = unsafe {
        if q.is_null() {
            return -1;
        }
        std::slice::from_raw_parts(q, pack.d)
    };
    let top = pack.query_top10(q, SPEC_M, SPEC_W);
    unsafe {
        if out.is_null() {
            return -1;
        }
        std::ptr::copy_nonoverlapping(top.as_ptr(), out, 10);
    }
    0
}

/// Load a crown pack from a directory path (CString). Returns null on error.
#[no_mangle]
pub extern "C" fn crown_ffi_load(dir: *const c_char) -> *mut CrownPack {
    if dir.is_null() {
        return std::ptr::null_mut();
    }
    let dir = unsafe { std::ffi::CStr::from_ptr(dir) }.to_string_lossy();
    match CrownPack::load(&dir) {
        Ok(p) => Box::into_raw(Box::new(p)),
        Err(_) => std::ptr::null_mut(),
    }
}

/// P11-style guard for app runs: flat full-pool codec recall over nq.
/// Returns the recall, or a negative value on bad input.
#[no_mangle]
pub extern "C" fn crown_ffi_guard_flat(handle: *const CrownPack, nq: usize) -> f64 {
    if handle.is_null() {
        return -1.0;
    }
    let pack = unsafe { &*handle };
    pack.guard_flat(nq.min(pack.nq))
}

/// Full bench in one call (the P11a cell): composition recall@10 for queries
/// 0..nq at the locked spec (M=4, W=30k); wall microseconds via out_wall_us.
#[no_mangle]
pub extern "C" fn crown_ffi_bench(
    handle: *const CrownPack,
    nq: usize,
    out_wall_us: *mut u64,
) -> f64 {
    if handle.is_null() || out_wall_us.is_null() {
        return -1.0;
    }
    let pack = unsafe { &*handle };
    let (recall, wall) = pack.bench(nq.min(pack.nq), SPEC_M, SPEC_W);
    unsafe { *out_wall_us = wall as u64 };
    recall
}

#[no_mangle]
pub extern "C" fn crown_ffi_free(handle: *mut CrownPack) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}
