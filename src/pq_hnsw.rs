// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer

//! pq_hnsw.rs — PQ96 walk engine (SIMD-kernel path, 2026-10-15).
//! 96 groups x 4 dims, 16 levels: one byte per group = one code.
//! Ceiling measured 0.9932 pool containment at 96B/row (ceiling_pq.py),
//! BEATING per-dim 2-bit SQ (0.9889) with the byte-code structure SIMD
//! shuffle kernels need. Same signed walk patterns as adc_hnsw (P29/P30/
//! P32/P34/P36/P39). Distance: per-query LUT lut[g][l] = L2(query slice,
//! centroid[g][l]) — 96 byte-indexed gathers of 64B tables (L1-resident).
//! Rows are 96B = 12 u64, identical layout to adc_hnsw, so ColocBlocks and
//! the adc_coloc builder are reused verbatim.

use std::cell::RefCell;
use std::collections::BinaryHeap;
use std::io::Read;
use std::sync::OnceLock;

pub const PQ_GROUPS: usize = 96;
pub const PQ_LEVELS: usize = 16;
pub const PQ_GROUP_DIMS: usize = 4;
pub const PQ_DIMS: usize = 384;
pub const PQ_WORDS: usize = 12; // 96B rows

#[inline(always)]
unsafe fn prefetch<T>(p: *const T) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{}]", in(reg) p, options(nostack, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch(p as *const i8, core::arch::x86_64::_MM_HINT_T0);
    }
}

thread_local! {
    static VISITED_SCRATCH: RefCell<(Vec<u32>, u32)> = const { RefCell::new((Vec::new(), 0)) };
}

fn with_visited<T>(n: usize, f: impl FnOnce(&mut [u32], u32) -> T) -> T {
    VISITED_SCRATCH.with(|cell| {
        let mut b = cell.borrow_mut();
        if b.0.len() < n {
            b.0.clear();
            b.0.resize(n, 0);
            b.1 = 0;
        }
        b.1 = b.1.wrapping_add(1);
        if b.1 == 0 {
            b.0.fill(0);
            b.1 = 1;
        }
        let gen = b.1;
        f(&mut b.0, gen)
    })
}

static HOPS_ON: OnceLock<bool> = OnceLock::new();

#[inline(always)]
fn hops_enabled() -> bool {
    *HOPS_ON.get_or_init(|| std::env::var("YP_COUNT_HOPS").map(|v| v == "1").unwrap_or(false))
}

/// Code rows + centroids ([group][level][dim] flat, from pack_pq96.py).
pub struct PqCodes {
    rows: Vec<u64>, // n * words
    cents: Vec<f32>, // ng*16*4
    pub n: usize,
    /// NATIVEd (b27, 2026-10-21): runtime group count, inferred from the
    /// centroids table (96 for the 384-dim champion, 32 for SIFT-native 128).
    /// The legacy PQ96 walk engine paths keep using the PQ_* consts (ng=96);
    /// build-side consumers (pq_vamana) use the runtime `ng`/`row_dyn`.
    pub ng: usize,
    words: usize, // ng / 8 u64 words per row (ng % 8 == 0 required)
}

impl PqCodes {
    pub fn load(codes_path: &str, meta_path: &str) -> std::io::Result<Self> {
        let mut rows = vec![0u64; std::fs::metadata(codes_path)?.len() as usize / 8];
        std::fs::File::open(codes_path)?.read_exact(unsafe {
            std::slice::from_raw_parts_mut(rows.as_mut_ptr() as *mut u8, rows.len() * 8)
        })?;
        let mut meta = String::new();
        std::fs::File::open(meta_path)?.read_to_string(&mut meta)?;
        let cents = parse_f32_array(&meta, "\"centroids\":").ok_or_else(bad_meta)?;
        // NATIVEd: ng from the centroids table itself (never hardcoded).
        if cents.len() % (PQ_LEVELS * PQ_GROUP_DIMS) != 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "centroids len"));
        }
        let ng = cents.len() / (PQ_LEVELS * PQ_GROUP_DIMS);
        if ng == 0 || ng % 8 != 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("PQ group count {ng} must be a positive multiple of 8")));
        }
        let words = ng / 8;
        if rows.len() % words != 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("codes file {} u64 not a whole number of {words}-word rows", rows.len())));
        }
        let n = rows.len() / words;
        Ok(PqCodes { rows, cents, n, ng, words })
    }

    #[inline(always)]
    pub fn row(&self, i: usize) -> &[u64; PQ_WORDS] {
        assert!(self.words == PQ_WORDS, "row(): legacy 12-word arm on a {}-group pack", self.ng);
        debug_assert!(i < self.n);
        unsafe { &*(self.rows.as_ptr().add(i * PQ_WORDS) as *const [u64; PQ_WORDS]) }
    }

    /// NATIVEd: runtime-width row view (ng/8 u64 words) for build-side tools.
    #[inline(always)]
    pub fn row_dyn(&self, i: usize) -> &[u64] {
        debug_assert!(i < self.n);
        unsafe { std::slice::from_raw_parts(self.rows.as_ptr().add(i * self.words), self.words) }
    }
}

fn bad_meta() -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, "meta parse failed")
}

fn parse_f32_array(meta: &str, key: &str) -> Option<Vec<f32>> {
    let start = meta.find(key)? + key.len();
    let open = meta[start..].find('[')? + start;
    let close = meta[open..].find(']')? + open;
    Some(meta[open + 1..close].split(',').filter_map(|t| t.trim().parse().ok()).collect())
}

/// Per-query LUT: lut[g * 16 + l] = sum_j (cents[g][l][j] - q[4g+j])^2 (6KB).
pub struct PqLut {
    buf: [f32; PQ_GROUPS * PQ_LEVELS],
    u8buf: [u8; PQ_GROUPS * PQ_LEVELS],
    scales: [f32; PQ_GROUPS],
}

impl PqLut {
    pub fn new(codes: &PqCodes, q: &[f32]) -> Self {
        assert!(q.len() == PQ_DIMS);
        let mut buf = [0f32; PQ_GROUPS * PQ_LEVELS];
        for g in 0..PQ_GROUPS {
            let qb = &q[g * PQ_GROUP_DIMS..(g + 1) * PQ_GROUP_DIMS];
            let cb = &codes.cents[g * PQ_LEVELS * PQ_GROUP_DIMS
                ..(g + 1) * PQ_LEVELS * PQ_GROUP_DIMS];
            for l in 0..PQ_LEVELS {
                let mut s = 0f32;
                for j in 0..PQ_GROUP_DIMS {
                    let d = cb[l * PQ_GROUP_DIMS + j] - qb[j];
                    s += d * d;
                }
                buf[g * PQ_LEVELS + l] = s;
            }
        }
        // Quantized u8 tables + per-group scales for the NEON batch kernel
        // (pq_micro: 5.95 ns/row synthetic). Ranking is preserved up to u8
        // quantization; the exact-verify oath fixes final answers.
        let mut u8buf = [0u8; PQ_GROUPS * PQ_LEVELS];
        let mut scales = [0f32; PQ_GROUPS];
        for g in 0..PQ_GROUPS {
            let mut mx = 0f32;
            for l in 0..PQ_LEVELS {
                mx = mx.max(buf[g * PQ_LEVELS + l]);
            }
            let s = if mx > 0.0 { mx / 255.0 } else { 1.0 };
            scales[g] = s;
            for l in 0..PQ_LEVELS {
                u8buf[g * PQ_LEVELS + l] = (buf[g * PQ_LEVELS + l] / s).round().min(255.0) as u8;
            }
        }
        PqLut { buf, u8buf, scales }
    }

    /// Exact asymmetric distance: 96 byte-indexed gathers of 64B tables,
    /// 4 independent accumulators (council-verified ILP trick).
    #[inline]
    pub fn score(&self, row: &[u64; PQ_WORDS]) -> f32 {
        let mut s0 = 0f32;
        let mut s1 = 0f32;
        let mut s2 = 0f32;
        let mut s3 = 0f32;
        for w in 0..PQ_WORDS {
            let x = row[w];
            unsafe {
                s0 += *self.buf.get_unchecked((w * 8) * 16 + (x as usize & 0xFF));
                s1 += *self.buf.get_unchecked((w * 8 + 1) * 16 + ((x >> 8) as usize & 0xFF));
                s2 += *self.buf.get_unchecked((w * 8 + 2) * 16 + ((x >> 16) as usize & 0xFF));
                s3 += *self.buf.get_unchecked((w * 8 + 3) * 16 + ((x >> 24) as usize & 0xFF));
                s0 += *self.buf.get_unchecked((w * 8 + 4) * 16 + ((x >> 32) as usize & 0xFF));
                s1 += *self.buf.get_unchecked((w * 8 + 5) * 16 + ((x >> 40) as usize & 0xFF));
                s2 += *self.buf.get_unchecked((w * 8 + 6) * 16 + ((x >> 48) as usize & 0xFF));
                s3 += *self.buf.get_unchecked((w * 8 + 7) * 16 + (x >> 56) as usize);
            }
        }
        (s0 + s1) + (s2 + s3)
    }
}

/// Transposed layer-0 coloc blocks for the NEON batch kernel (YPT1):
/// per node, GROUPS x 32 lanes group-major, fixed 3072B; node i at i*3072.
pub struct Tcoloc {
    pub blocks: Vec<u8>, // n * 96*32
    pub n: usize,
}

impl Tcoloc {
    pub fn load(path: &str) -> std::io::Result<Self> {
        use std::io::Read;
        let mut file = std::fs::File::open(path)?;
        let mut magic = [0u8; 4];
        file.read_exact(&mut magic)?;
        if &magic != b"YPT1" {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad magic"));
        }
        let mut buf8 = [0u8; 8];
        file.read_exact(&mut buf8)?;
        let n = u64::from_le_bytes(buf8) as usize;
        let mut blocks = vec![0u8; n * PQ_GROUPS * 32];
        file.read_exact(&mut blocks)?;
        Ok(Tcoloc { blocks, n })
    }
}

/// NEON batch-32 kernel (validated in pq_micro.rs at 5.95 ns/row synthetic,
/// 7.3x scalar). Per group: 16B u8 LUT + vqtbl byte-select + f32 FMA with
/// per-group scale. aarch64 only — x86 port (pshufb class) required before
/// any official-board claim (cross-arch law 2026-10-13).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn batch32_neon(
    u8luts: &[u8; PQ_GROUPS * PQ_LEVELS],
    scales: &[f32; PQ_GROUPS],
    block: &[u8],
    out: &mut [f32; 32],
) {
    use std::arch::aarch64::*;
    let mut acc = [vdupq_n_f32(0.0); 8];
    for g in 0..PQ_GROUPS {
        let lut = vld1q_u8(u8luts.as_ptr().add(g * 16));
        let codes0 = vld1q_u8(block.as_ptr().add(g * 32));
        let codes1 = vld1q_u8(block.as_ptr().add(g * 32 + 16));
        let v0 = vqtbl1q_u8(lut, codes0);
        let v1 = vqtbl1q_u8(lut, codes1);
        let scale = vdupq_n_f32(*scales.get_unchecked(g));
        let w0 = vmovl_u8(vget_low_u8(v0));
        let w1 = vmovl_u8(vget_high_u8(v0));
        let w2 = vmovl_u8(vget_low_u8(v1));
        let w3 = vmovl_u8(vget_high_u8(v1));
        acc[0] = vfmaq_f32(acc[0], vcvtq_f32_u32(vmovl_u16(vget_low_u16(w0))), scale);
        acc[1] = vfmaq_f32(acc[1], vcvtq_f32_u32(vmovl_u16(vget_high_u16(w0))), scale);
        acc[2] = vfmaq_f32(acc[2], vcvtq_f32_u32(vmovl_u16(vget_low_u16(w1))), scale);
        acc[3] = vfmaq_f32(acc[3], vcvtq_f32_u32(vmovl_u16(vget_high_u16(w1))), scale);
        acc[4] = vfmaq_f32(acc[4], vcvtq_f32_u32(vmovl_u16(vget_low_u16(w2))), scale);
        acc[5] = vfmaq_f32(acc[5], vcvtq_f32_u32(vmovl_u16(vget_high_u16(w2))), scale);
        acc[6] = vfmaq_f32(acc[6], vcvtq_f32_u32(vmovl_u16(vget_low_u16(w3))), scale);
        acc[7] = vfmaq_f32(acc[7], vcvtq_f32_u32(vmovl_u16(vget_high_u16(w3))), scale);
    }
    for i in 0..8 {
        vst1q_f32(out.as_mut_ptr().add(i * 4), acc[i]);
    }
}

struct LayerCsr {
    edges: Vec<u32>,
    off: Vec<u32>,
}

pub struct PqNode {
    pub id: u64,
}

/// PQ96 walk engine. Colocation uses the SAME ColocBlocks format/layout as
/// adc_hnsw (96B rows), attached via set_coloc with the same A1 tripwire.
pub struct PqHNSW {
    nodes: Vec<PqNode>,
    codes: PqCodes,
    csr: Vec<LayerCsr>,
    coloc: Option<crate::adc_hnsw::ColocBlocks>,
    tcoloc: Option<Tcoloc>,
    enter_point: Option<usize>,
    ef_search: usize,
}

impl PqHNSW {
    pub fn new(codes: PqCodes) -> Self {
        PqHNSW {
            nodes: Vec::new(),
            codes,
            csr: Vec::new(),
            coloc: None,
            tcoloc: None,
            enter_point: None,
            ef_search: 64,
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn set_ef_search(&mut self, ef: usize) {
        self.ef_search = ef.max(1);
    }

    pub fn layer0_csr(&self) -> (Vec<u32>, Vec<u32>) {
        let l = &self.csr[0];
        (l.edges.clone(), l.off.clone())
    }

    pub fn set_tcoloc(&mut self, t: Tcoloc) {
        assert_eq!(t.n, self.nodes.len(), "tcoloc n != graph n");
        assert_eq!(t.blocks.len(), t.n * PQ_GROUPS * 32);
        // Council A1-style tripwire: sampled nodes, every lane's code must
        // equal its edge target's code (pad lanes duplicate edge[0]).
        let mut rng_state = 0x9E37_79B9_7F4A_7C15u64;
        let sample = t.n.min(256);
        for _ in 0..sample {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            let cidx = (rng_state % t.n as u64) as usize;
            let l = &self.csr[0];
            let cedges = &l.edges[l.off[cidx] as usize..l.off[cidx + 1] as usize];
            let base = cidx * PQ_GROUPS * 32;
            for (lane, &to) in cedges.iter().enumerate() {
                let truth = self.codes.row(to as usize);
                for g in 0..PQ_GROUPS {
                    let b = t.blocks[base + g * 32 + lane];
                    let want = (truth[g / 8] >> ((g % 8) * 8)) as u8;
                    assert_eq!(b, want, "TCOLOC PAIRING BROKEN node {cidx} lane {lane} group {g}");
                }
            }
        }
        self.tcoloc = Some(t);
    }

    pub fn codes_ref(&self) -> &PqCodes {
        &self.codes
    }

    pub fn row_ref(&self, i: usize) -> &[u64; PQ_WORDS] {
        self.codes.row(i)
    }

    /// Same YPFL topology loader as adc_hnsw (v2/v3/v4/v5).
    pub fn load_ypfl(&mut self, path: &str) -> std::io::Result<()> {
        use std::io::{Seek, SeekFrom};
        let mut file = std::fs::File::open(path)?;
        let mut buf8 = [0u8; 8];
        let mut buf4 = [0u8; 4];
        let mut magic = [0u8; 4];
        file.read_exact(&mut magic)?;
        if &magic != b"YPFL" {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad magic"));
        }
        let mut version = [0u8; 1];
        file.read_exact(&mut version)?;
        let v = version[0];
        if v != 2 && v != 3 && v != 4 && v != 5 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("unsupported version {v}")));
        }
        let mut rd8 = |f: &mut std::fs::File, buf: &mut [u8; 8]| -> std::io::Result<usize> {
            f.read_exact(buf).map(|_| u64::from_le_bytes(*buf) as usize)
        };
        let _dim = rd8(&mut file, &mut buf8)?;
        let _m = rd8(&mut file, &mut buf8)?;
        let _efc = rd8(&mut file, &mut buf8)?;
        let _efs = rd8(&mut file, &mut buf8)?;
        let num_layers = rd8(&mut file, &mut buf8)?;
        let ep_raw = rd8(&mut file, &mut buf8)?;
        self.enter_point = if ep_raw == usize::MAX { None } else { Some(ep_raw) };
        let node_count = rd8(&mut file, &mut buf8)?;
        if v == 4 {
            let f16_len = rd8(&mut file, &mut buf8)?;
            file.seek(SeekFrom::Current((f16_len * 2) as i64))?;
        } else {
            let arena_len = rd8(&mut file, &mut buf8)?;
            file.seek(SeekFrom::Current((arena_len * 4) as i64))?;
        }
        let mut nodes = Vec::with_capacity(node_count);
        let mut csr: Vec<LayerCsr> = Vec::with_capacity(num_layers);
        if v == 2 {
            let mut layers: Vec<Vec<Vec<u32>>> = (0..num_layers)
                .map(|_| vec![Vec::new(); node_count])
                .collect();
            for idx in 0..node_count {
                file.read_exact(&mut buf8)?;
                let id = u64::from_le_bytes(buf8);
                let _off = rd8(&mut file, &mut buf8)?;
                nodes.push(PqNode { id });
                for layer in 0..num_layers {
                    file.read_exact(&mut buf4)?;
                    let count = u32::from_le_bytes(buf4) as usize;
                    let mut es = Vec::with_capacity(count);
                    for _ in 0..count {
                        file.read_exact(&mut buf4)?;
                        es.push(u32::from_le_bytes(buf4));
                        file.read_exact(&mut buf4)?; // cached f32 dist — skipped
                    }
                    layers[layer][idx] = es;
                }
            }
            for layer in layers {
                let total: usize = layer.iter().map(|e| e.len()).sum();
                let mut edges = Vec::with_capacity(total);
                let mut off = Vec::with_capacity(node_count + 1);
                off.push(0u32);
                for el in &layer {
                    edges.extend_from_slice(el);
                    off.push(edges.len() as u32);
                }
                csr.push(LayerCsr { edges, off });
            }
        } else {
            for _ in 0..node_count {
                file.read_exact(&mut buf8)?;
                let id = u64::from_le_bytes(buf8);
                let _off = rd8(&mut file, &mut buf8)?;
                nodes.push(PqNode { id });
            }
            for _ in 0..num_layers {
                let edges_len = rd8(&mut file, &mut buf8)?;
                let mut edges = Vec::with_capacity(edges_len);
                for _ in 0..edges_len {
                    file.read_exact(&mut buf4)?;
                    edges.push(u32::from_le_bytes(buf4));
                    file.read_exact(&mut buf4)?;
                }
                let mut off = Vec::with_capacity(node_count + 1);
                for _ in 0..=node_count {
                    file.read_exact(&mut buf4)?;
                    off.push(u32::from_le_bytes(buf4));
                }
                csr.push(LayerCsr { edges, off });
            }
        }
        if node_count != self.codes.n {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("graph n={node_count} != codes n={}", self.codes.n)));
        }
        self.nodes = nodes;
        self.csr = csr;
        Ok(())
    }

    pub fn set_coloc(&mut self, coloc: crate::adc_hnsw::ColocBlocks) {
        assert_eq!(coloc.n, self.nodes.len(), "coloc n != graph n");
        assert_eq!(coloc.off[coloc.n] as usize / PQ_WORDS, self.csr[0].edges.len(),
                   "coloc layer-0 edge count != graph layer-0 edges (stale coloc file?)");
        // Council A1 content tripwire (same as adc_hnsw).
        let mut rng_state = 0x9E37_79B9_7F4A_7C15u64;
        let sample = coloc.n.min(256);
        for _ in 0..sample {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            let cidx = (rng_state % coloc.n as u64) as usize;
            let a = coloc.off[cidx] as usize;
            let l = &self.csr[0];
            let cedges = &l.edges[l.off[cidx] as usize..l.off[cidx + 1] as usize];
            let deg = (coloc.off[cidx + 1] as usize - a) / PQ_WORDS;
            assert_eq!(deg, cedges.len(), "coloc degree mismatch at node {cidx}");
            for i in 0..deg {
                let block_row = unsafe {
                    &*(coloc.blocks.as_ptr().add(a + i * PQ_WORDS) as *const [u64; PQ_WORDS])
                };
                let truth = self.codes.row(cedges[i] as usize);
                assert!(block_row == truth,
                        "COLOC PAIRING BROKEN at node {cidx} edge {i}");
            }
        }
        self.coloc = Some(coloc);
    }

    #[inline(always)]
    fn edges_of(&self, layer: usize, idx: usize) -> &[u32] {
        let l = &self.csr[layer];
        &l.edges[l.off[idx] as usize..l.off[idx + 1] as usize]
    }

    fn greedy_closest(&self, ep: usize, level: usize, lut: &PqLut) -> usize {
        let mut curr = ep;
        let mut dist = lut.score(self.codes.row(curr));
        let mut changed = true;
        while changed {
            changed = false;
            for &to in self.edges_of(level, curr) {
                let d2 = lut.score(self.codes.row(to as usize));
                if d2 < dist {
                    curr = to as usize;
                    dist = d2;
                    changed = true;
                    break;
                }
            }
        }
        curr
    }

    fn search_layer(&self, ep: usize, level: usize, lut: &PqLut, ef: usize) -> Vec<(usize, f32)> {
        let ef = ef.max(1);
        let n = self.nodes.len();
        with_visited(n, |visited, gen| {
            let mut candidates: BinaryHeap<(u32, u32)> = BinaryHeap::new();
            let mut results: BinaryHeap<(u32, u32)> = BinaryHeap::new();
            let k0 = sort_key(lut.score(self.codes.row(ep)));
            candidates.push((!k0, ep as u32));
            results.push((k0, ep as u32));
            visited[ep] = gen;

            while let Some((cinv, cidx)) = candidates.pop() {
                let ckey = !cinv;
                if results.len() >= ef && ckey > results.peek().unwrap().0 {
                    break;
                }
                let cedges = self.edges_of(level, cidx as usize);
                if hops_enabled() {
                    crate::float_hnsw::HOPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    crate::float_hnsw::EDGE_HOPS
                        .fetch_add(cedges.len() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                if !cedges.is_empty() {
                    unsafe { prefetch(cedges.as_ptr()) };
                }
                if level == 0 && self.tcoloc.is_some() {
                    // NEON batch path: score all lanes at once, then admit.
                    let tc = self.tcoloc.as_ref().unwrap();
                    let base = cidx as usize * PQ_GROUPS * 32;
                    let mut scores = [0f32; 32];
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        batch32_neon(&lut.u8buf, &lut.scales,
                                     &tc.blocks[base..base + PQ_GROUPS * 32], &mut scores);
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    panic!("tcoloc requires the aarch64 NEON kernel");
                    for (i, &to) in cedges.iter().enumerate() {
                        let t = to as usize;
                        if visited[t] != gen {
                            visited[t] = gen;
                            let k = sort_key(scores[i]);
                            if results.len() < ef || k < results.peek().unwrap().0 {
                                candidates.push((!k, to));
                                results.push((k, to));
                                if results.len() > ef {
                                    results.pop();
                                }
                            }
                        }
                    }
                } else if level == 0 && self.coloc.is_some() {
                    let cl = self.coloc.as_ref().unwrap();
                    let p = unsafe { cl.blocks.as_ptr().add(cl.off[cidx as usize] as usize) };
                    unsafe { prefetch(p) };
                    let bstart = cl.off[cidx as usize] as usize;
                    for (i, &to) in cedges.iter().enumerate() {
                        let t = to as usize;
                        if visited[t] != gen {
                            visited[t] = gen;
                            let row = unsafe {
                                &*(cl.blocks.as_ptr().add(bstart + i * PQ_WORDS)
                                    as *const [u64; PQ_WORDS])
                            };
                            let k = sort_key(lut.score(row));
                            if results.len() < ef || k < results.peek().unwrap().0 {
                                candidates.push((!k, to));
                                results.push((k, to));
                                if results.len() > ef {
                                    results.pop();
                                }
                            }
                        }
                    }
                } else {
                    for &to in cedges {
                        let t = to as usize;
                        if visited[t] != gen {
                            visited[t] = gen;
                            let k = sort_key(lut.score(self.codes.row(t)));
                            if results.len() < ef || k < results.peek().unwrap().0 {
                                candidates.push((!k, to));
                                results.push((k, to));
                                if results.len() > ef {
                                    results.pop();
                                }
                            }
                        }
                    }
                }
            }

            let mut out: Vec<(usize, f32)> = Vec::with_capacity(results.len());
            while let Some((k, i)) = results.pop() {
                out.push((i as usize, unsort_key(k)));
            }
            out.reverse();
            out
        })
    }

    /// q: raw payload query. Returns (id, pq_adc_score).
    pub fn search(&self, q: &[f32], k: usize) -> Vec<(u64, f32)> {
        if k == 0 || self.nodes.is_empty() {
            return Vec::new();
        }
        let lut = PqLut::new(&self.codes, q);
        let ef = self.ef_search.max(k);
        let ep = match self.enter_point {
            Some(e) => e,
            None => return Vec::new(),
        };
        let mut curr = ep;
        for l in (1..self.csr.len()).rev() {
            curr = self.greedy_closest(curr, l, &lut);
        }
        let mut res = self.search_layer(curr, 0, &lut, ef);
        res.truncate(k);
        res.into_iter().map(|(idx, d)| (self.nodes[idx].id, d)).collect()
    }
}

#[inline(always)]
fn sort_key(d: f32) -> u32 {
    let bits = d.to_bits();
    bits ^ (((bits as i32) >> 31) as u32 | 0x8000_0000)
}

#[inline(always)]
fn unsort_key(k: u32) -> f32 {
    f32::from_bits(k ^ (((!k) as i32) >> 31) as u32 | 0x8000_0000)
}
