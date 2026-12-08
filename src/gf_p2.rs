//! GF_P2 (2026-10-24): the PACKED-CODE program — phase 1. Per-vertex code
//! COLOCATION inside the verified LIGHTFOOT fixed-row chassis (council
//! COUNCIL_SEATBC_MATCHRIVALS_20261023 §C2: colocation FIRST as the packed-
//! kernel SUBSTRATE, sold honestly, NOT on its own speed number) + the packed
//! 1-bit estimator kernel (NEON aarch64 + AVX2 x86_64).
//!
//! LEGAL: fresh Rust reimplementation in the campaign's own kernel idiom
//! (rq1_batch32 / adc8_avx2 class); MIT study-reimplement boundaries; no
//! helpa code. All math is the campaign's own.
//!
//! COLOCATION FORMAT (b"GF2C", all LE):
//!   [0..4]   b"GF2C" magic
//!   [4..8]   u32 version (=1)
//!   [8..16]  u64 n
//!   [16..20] u32 k   (edge row stride in u32s; 64)
//!   [20..24] u32 row_bytes (=320 = k*4 edges [256B] + one 64B M4 code line)
//!   [24..32] u64 deg_total (sum of degs)
//!   [32..40] u64 FNV-1a of the concatenated edge stream (canonical node order,
//!            CSR edge order — same builder tripwire class as LFED)
//!   [40..48] u64 FNV-1a of the concatenated code payloads (n x 32B, node order)
//!   [48..64] reserved (zero)
//!   [64..]   n rows x 320B, each row = [k u32 edges][64B M4 code line
//!            (32B 2-bit payload + 32B zero pad)]. The array starts 64B-
//!            aligned; row stride 320 = 5 whole cache lines.
//!
//! The row IS the unit (the 48B-filter discipline): no sidecar code array —
//! each node's walk code lives INLINE in its own edge row. The mechanism is
//! PAGE/TLB consolidation (per-node code line + edge row merge into ONE 320B
//! page region; distinct pages per node 2 -> 1), NOT a byte or cache-line-count
//! reduction (lines per node unchanged: 4 edge + 1 code). See ledger
//! 2026-10-24 ~14:2x pre-reg for the honest prediction.

use crate::rabitq::LfEdges;

/// Offset of the 64B code line within a 320B colocated row (after k*4 edges).
pub const CODE_OFF: usize = 256;
/// The colocated row stride in bytes (5 whole 64B lines).
pub const ROW_BYTES: usize = 320;
/// The walked code line payload bytes (32B 2-bit, d=128).
pub const CODE_PAYLOAD: usize = 32;
/// The full 64B M4 code line (32B payload + 32B zero pad).
pub const CODE_LINE: usize = 64;

pub struct GfP2Coloc {
    map: Vec<u8>,
    pub n: usize,
    pub k: usize,
    deg_total: u64,
    fnv_edges: u64,
    fnv_codes: u64,
}

impl GfP2Coloc {
    pub const HDR: usize = 64;
    pub const MAGIC: &'static [u8; 4] = b"GF2C";

    /// Load + tripwire. The edge tripwire (deg_total + edge FNV) is the LFED
    /// class; the code tripwire (code FNV over the n x 32B payloads + a full
    /// zero-pad scan of the code lines) is new — the pad is the only bytes the
    /// code line adds, so ALL of it is verified, same class as set_gf_flat.
    pub fn load(path: &str) -> std::io::Result<Self> {
        let map = std::fs::read(path)?;
        if map.len() < Self::HDR || &map[0..4] != Self::MAGIC {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                "bad magic (GF2C)"));
        }
        let version = u32::from_le_bytes(map[4..8].try_into().unwrap());
        if version != 1 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("GF2C version {version} != 1")));
        }
        let n = u64::from_le_bytes(map[8..16].try_into().unwrap()) as usize;
        let k = u32::from_le_bytes(map[16..20].try_into().unwrap()) as usize;
        let row_bytes = u32::from_le_bytes(map[20..24].try_into().unwrap()) as usize;
        let deg_total = u64::from_le_bytes(map[24..32].try_into().unwrap());
        let fnv_edges = u64::from_le_bytes(map[32..40].try_into().unwrap());
        let fnv_codes = u64::from_le_bytes(map[40..48].try_into().unwrap());
        if k == 0 || k > 256 || row_bytes != ROW_BYTES || k * 4 != CODE_OFF {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("GF2C bad k/row_bytes: k={k} row_bytes={row_bytes}")));
        }
        let want = Self::HDR + n * ROW_BYTES;
        if map.len() != want {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("GF2C size mismatch: header+array={want} file={}", map.len())));
        }
        // Edge tripwire: FNV over the concatenated non-pad edge stream + deg.
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |b: u8| { h ^= b as u64; h = h.wrapping_mul(0x0000_0100_0000_01b3); };
        let mut dtot = 0u64;
        for i in 0..n {
            let base = Self::HDR + i * ROW_BYTES;
            let row: &[u32] = unsafe {
                std::slice::from_raw_parts(map.as_ptr().add(base) as *const u32, k)
            };
            let d = match row.iter().position(|&e| e == u32::MAX) {
                Some(p) => p,
                None => k,
            };
            if row[d..].iter().any(|&e| e != u32::MAX) {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                    format!("GF2C row {i}: non-contiguous pad (interior u32::MAX gap)")));
            }
            for &e in &row[..d] {
                dtot += 1;
                for b in e.to_le_bytes() { mix(b); }
            }
        }
        if dtot != deg_total || h != fnv_edges {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("GF2C EDGE tripwire FAIL: deg {dtot}!={deg_total} fnv {h:016x}!={fnv_edges:016x}")));
        }
        // Code tripwire: FNV over the concatenated n x 32B payloads + full
        // zero-pad scan of the code lines (bytes [CODE_OFF+32, CODE_OFF+64)).
        let mut hc = 0xcbf2_9ce4_8422_2325u64;
        let mut mixc = |b: u8| { hc ^= b as u64; hc = hc.wrapping_mul(0x0000_0100_0000_01b3); };
        for i in 0..n {
            let base = Self::HDR + i * ROW_BYTES + CODE_OFF;
            for &b in &map[base..base + CODE_PAYLOAD] { mixc(b); }
            if map[base + CODE_PAYLOAD..base + CODE_LINE].iter().any(|&b| b != 0) {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                    format!("GF2C CODE PAD NONZERO at row {i}")));
            }
        }
        if hc != fnv_codes {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("GF2C CODE tripwire FAIL: fnv {hc:016x}!={fnv_codes:016x}")));
        }
        Ok(GfP2Coloc { map, n, k, deg_total, fnv_edges, fnv_codes })
    }

    /// Row i: k u32 edges (the code line follows at byte CODE_OFF).
    #[inline(always)]
    pub fn row(&self, i: usize) -> &[u32] {
        let base = Self::HDR + i * ROW_BYTES;
        unsafe { std::slice::from_raw_parts(self.map.as_ptr().add(base) as *const u32, self.k) }
    }

    /// The node's layer-0 edge slice (deg = first pad index).
    #[inline(always)]
    pub fn edges(&self, i: usize) -> &[u32] {
        let r = self.row(i);
        let d = r.iter().position(|&e| e == u32::MAX).unwrap_or(self.k);
        &r[..d]
    }

    /// The code VIEW for the M4-stride gather: codes_view()[doc*ROW_BYTES + g]
    /// = node doc's code payload byte g (g in 0..32). This reuses rq2_gather8s
    /// UNCHANGED — pass this slice as `codes` with stride ROW_BYTES.
    #[inline(always)]
    pub fn codes_view(&self) -> &[u8] {
        &self.map[Self::HDR + CODE_OFF..Self::HDR + self.n * ROW_BYTES]
    }

    pub fn deg_total(&self) -> u64 { self.deg_total }
}

/// The unified layer-0 edge source for the walk: the Lightfoot flat edge
/// array (F) OR the gf_p2 colocated array (C). Both expose the same fixed-row
/// edge interface (k / row / edges) so the walk addresses edges identically;
/// only the code source differs (gf_flat vs the inline colocated code line).
#[derive(Clone, Copy)]
pub enum LfRef<'a> {
    F(&'a LfEdges),
    C(&'a GfP2Coloc),
}

impl<'a> LfRef<'a> {
    #[inline(always)]
    pub fn k(&self) -> usize {
        match self { LfRef::F(l) => l.k, LfRef::C(c) => c.k }
    }
    #[inline(always)]
    pub fn row(&self, i: usize) -> &'a [u32] {
        match self { LfRef::F(l) => l.row(i), LfRef::C(c) => c.row(i) }
    }
    #[inline(always)]
    pub fn edges(&self, i: usize) -> &'a [u32] {
        match self { LfRef::F(l) => l.edges(i), LfRef::C(c) => c.edges(i) }
    }
}

// ---------------------------------------------------------------------------
// GF_P2 packed 1-bit estimator kernel (phase 1: built + fidelity-gated, NOT
// yet deployed as the walk's scoring path). Popcount-class dot OVER THE 32B
// 2-BIT CODES: the 1-bit sign code is the MSB of each 2-bit symbol (the
// quantization levels [-0.1335,-0.04,+0.04,+0.1335] are sign-symmetric, so
// symbol>=2 <=> positive coord — verified in the fidelity gate), extracted
// IN-KERNEL. Estimator contract (the rq1_batch32 precedent):
//   out[lane] = (2*set_sum - sum_qp)/sqrt(D)
// where set_sum = sum of qp[dim] over dims whose sign bit (2-bit MSB) is set.
// dim 4g+jj sign bit = (byte[g] >> (7-2*jj)) & 1. NEON arm (aarch64) + AVX2
// arm (x86_64, droplet-compile-verified per the cross-arch law) + scalar ref.
// ---------------------------------------------------------------------------

/// Scalar reference (arch-neutral; the x86 fidelity ground truth). 8 docs per
/// call; doc's 32B 2-bit payload read from codes[doc*stride..];
/// sign MSB extracted per dim in-kernel. GF_P2B (2026-10-24, phase-2):
/// `stride` generalizes the row stride so the SAME kernel scores the packed
/// (32), gf_flat (64) and colocated (320) arrays via code_array().
pub fn gf_p2_bit1_dot8_scalar(
    codes: &[u8],
    qp: &[f32],
    sum_qp: f32,
    docs: &[u32; 8],
    out: &mut [f32; 8],
    d: usize,
    stride: usize,
) {
    assert!(qp.len() >= 32 * 4 && codes.len() >= 32 && stride >= 32, "gf_p2_bit1 inputs");
    let inv_sqrt_d = (d as f32).sqrt().recip();
    for j in 0..8 {
        let base = docs[j] as usize * stride;
        let mut set_sum = 0f32;
        for g in 0..32 {
            let byte = codes[base + g];
            for jj in 0..4usize {
                if (byte >> (7 - 2 * jj)) & 1 == 1 {
                    set_sum += qp[g * 4 + jj];
                }
            }
        }
        out[j] = (2.0 * set_sum - sum_qp) * inv_sqrt_d;
    }
}

/// aarch64 NEON arm — per 2-bit byte-group g (32 total), 8 scalar byte loads
/// (NEON has no byte gather — the rq1_gather8_neon trade), then the 4 sign
/// bits (positions 7,5,3,1) widened 0/1 and FMA'd against broadcast qp[4g+jj]
/// into two float32x4 accumulators (docs 0..3 / 4..7).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn gf_p2_bit1_dot8_neon(
    codes: &[u8],
    qp: &[f32],
    sum_qp: f32,
    docs: &[u32; 8],
    out: &mut [f32; 8],
    d: usize,
    stride: usize,
) {
    use std::arch::aarch64::*;
    assert!(qp.len() >= 32 * 4 && codes.len() >= 32 && stride >= 32, "gf_p2_bit1 inputs");
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut rowb = [0usize; 8];
    for j in 0..8 {
        rowb[j] = docs[j] as usize * stride;
    }
    let oneq = vdupq_n_u8(1);
    for g in 0..32 {
        let mut bytes = [0u8; 16];
        for j in 0..8 {
            bytes[j] = *codes.get_unchecked(rowb[j] + g);
        }
        let c = vld1q_u8(bytes.as_ptr());
        // dim 4g+jj sign bit at position (7-2*jj): shifts 7,5,3,1.
        macro_rules! bit_fma {
            ($jj:expr, $sh:expr) => {{
                let val = vdupq_n_f32(*qp.get_unchecked(g * 4 + $jj));
                let m = vandq_u8(vshrq_n_u8::<$sh>(c), oneq);
                let w = vmovl_u8(vget_low_u8(m));
                let lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(w)));
                let hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(w)));
                acc0 = vfmaq_f32(acc0, lo, val);
                acc1 = vfmaq_f32(acc1, hi, val);
            }};
        }
        bit_fma!(0, 7); bit_fma!(1, 5); bit_fma!(2, 3); bit_fma!(3, 1);
    }
    let inv = vdupq_n_f32((d as f32).sqrt().recip());
    let off = vdupq_n_f32(sum_qp * (d as f32).sqrt().recip());
    let v0 = vsubq_f32(vmulq_f32(vaddq_f32(acc0, acc0), inv), off);
    let v1 = vsubq_f32(vmulq_f32(vaddq_f32(acc1, acc1), inv), off);
    vst1q_f32(out.as_mut_ptr(), v0);
    vst1q_f32(out.as_mut_ptr().add(4), v1);
}

/// x86_64 AVX2 arm — the adc8_avx2 two-gather structure on the 1-bit sign dot:
/// per byte-group, ONE i32gather pulls the code byte for all 8 docs, then the
/// 8 bit-tests widen and FMA. CROSS-ARCH LAW: COMPILE-verified on the droplet
/// (x86_64); RUNS on x86 silicon (the droplet leg). Pre-VPOPCNTDQ, so the bit
/// test is shift+AND (popcount-class), not a hardware popcount.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn gf_p2_bit1_dot8_avx2(
    codes: &[u8],
    qp: &[f32],
    sum_qp: f32,
    docs: &[u32; 8],
    out: &mut [f32; 8],
    d: usize,
    stride: usize,
) {
    use std::arch::x86_64::*;
    assert!(qp.len() >= 32 * 4 && codes.len() >= 32 && stride >= 32, "gf_p2_bit1 inputs");
    let cp = codes.as_ptr();
    let mut base = [0i32; 8];
    for j in 0..8 {
        base[j] = (docs[j] as usize * stride) as i32;
    }
    let vbase = _mm256_loadu_si256(base.as_ptr() as *const __m256i);
    let m_one = _mm256_set1_epi32(1);
    let m_ff = _mm256_set1_epi32(0xFF);
    let mut acc = _mm256_setzero_ps();
    for g in 0..32usize {
        // code byte per doc at doc*32+g (32 mult of 4 -> aligned-u32 gather).
        let voff = _mm256_add_epi32(vbase, _mm256_set1_epi32(g as i32));
        let raw = _mm256_i32gather_epi32(cp as *const i32, _mm256_srli_epi32(voff, 2), 4);
        let byte = _mm256_and_si256(_mm256_srlv_epi32(raw,
            _mm256_slli_epi32(_mm256_and_si256(voff, _mm256_set1_epi32(3)), 3)), m_ff);
        // 4 sign bits (positions 7,5,3,1 = dims 4g+0..3): widen and FMA.
        // srlv (variable per-lane shift) — NOT srli (const immediate) — the
        // shift amount 7-2*jj is runtime (the droplet x86 leg caught the srli
        // const-generic violation; cross-arch law).
        for jj in 0..4usize {
            let sh = _mm256_set1_epi32((7 - 2 * jj) as i32);
            let bit = _mm256_and_si256(_mm256_srlv_epi32(byte, sh), m_one);
            let wf = _mm256_cvtepi32_ps(bit);
            let val = _mm256_set1_ps(*qp.get_unchecked(g * 4 + jj));
            acc = _mm256_fmadd_ps(wf, val, acc);
        }
    }
    // out = (2*set_sum - sum_qp)/sqrt(D)
    let inv = (d as f32).sqrt().recip();
    acc = _mm256_fmadd_ps(acc, _mm256_set1_ps(2.0 * inv), _mm256_set1_ps(-sum_qp * inv));
    _mm256_storeu_ps(out.as_mut_ptr(), acc);
}

/// gf_p2 1-bit dot dispatcher (mirrors rq1_gather8's dispatch shape).
/// aarch64: NEON. x86_64: AVX2 when detected (RUNS on the droplet per the
/// cross-arch law), scalar otherwise. Other archs: scalar.
pub unsafe fn gf_p2_bit1_dot8(
    codes: &[u8],
    qp: &[f32],
    sum_qp: f32,
    docs: &[u32; 8],
    out: &mut [f32; 8],
    d: usize,
    stride: usize,
) {
    #[cfg(target_arch = "aarch64")]
    unsafe { gf_p2_bit1_dot8_neon(codes, qp, sum_qp, docs, out, d, stride) }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma") {
            gf_p2_bit1_dot8_avx2(codes, qp, sum_qp, docs, out, d, stride)
        } else {
            gf_p2_bit1_dot8_scalar(codes, qp, sum_qp, docs, out, d, stride)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    gf_p2_bit1_dot8_scalar(codes, qp, sum_qp, docs, out, d, stride)
}
