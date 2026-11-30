// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer

//! adc_hnsw.rs — 2-bit SQ ADC navigation engine (CEILING-FIRST successor,
//! 2026-10-15). After the council's ceiling probe measured 0.9889 pool
//! containment for 96B/row uniform-SQ-of-payload (vs 0.72 for 64B sign
//! codes), the walk program moves to ADC codes. Same signed walk patterns
//! as bit_hnsw.rs (P29 epoch visited, P30 slim heaps, P32 carried greedy,
//! P34 CSR, P36 prefetch, P39 hop counters) with the distance replaced by
//! an exact asymmetric LUT-ADC: per query, lut[d][l] = (book_d[l] - q_d)^2
//! (books = per-dim lo/span levels, identical math to the ceiling probe),
//! score(row) = sum_d lut[d][code_d]. Codes: 2 bits/dim, dim i at byte
//! i//2, bits 2*(i%2)..+2 (dim even = low 2 bits). 96 B/row = 12 x u64.
//!
//! Graph topology loads from a YPFL file exactly like bit_hnsw (f32 arena
//! and cached edge dists skipped). The f32 engine stays frozen.

use std::cell::RefCell;
use std::collections::BinaryHeap;
use std::io::Read;
use std::sync::OnceLock;

pub const ADC_BITS: usize = 2;
pub const ADC_LEVELS: usize = 1 << ADC_BITS; // 4
/// 96-byte rows = 12 u64 words.
pub const ADC_WORDS: usize = 12;
/// dims per row (fixed by the yahoo pack; asserted at load).
pub const ADC_DIMS: usize = 384;
pub const ADC_ROW_BYTES: usize = ADC_DIMS * ADC_BITS / 8;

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

/// Code rows plus the per-dim SQ books (lo/span), kept with the engine so
/// the LUT is built per query without external state.
pub struct AdcCodes {
    /// n * 12 u64s (96 B rows).
    rows: Vec<u64>,
    lo: Vec<f32>,   // 384
    span: Vec<f32>, // 384
    pub n: usize,
}

impl AdcCodes {
    /// Load packed codes + a meta JSON carrying lo/span arrays (written by
    /// the ceiling-first packer; minimal hand parser — no serde).
    pub fn load(codes_path: &str, meta_path: &str) -> std::io::Result<Self> {
        let mut rows = vec![0u64; std::fs::metadata(codes_path)?.len() as usize / 8];
        std::fs::File::open(codes_path)?.read_exact(bytemuck_u8(&mut rows))?;
        let mut meta = String::new();
        std::fs::File::open(meta_path)?.read_to_string(&mut meta)?;
        let lo = parse_f32_array(&meta, "\"lo\":").ok_or_else(bad_meta)?;
        let span = parse_f32_array(&meta, "\"span\":").ok_or_else(bad_meta)?;
        if lo.len() != ADC_DIMS || span.len() != ADC_DIMS {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "meta dims"));
        }
        let n = rows.len() / ADC_WORDS;
        Ok(AdcCodes { rows, lo, span, n })
    }

    #[inline(always)]
    fn row(&self, i: usize) -> &[u64; ADC_WORDS] {
        debug_assert!(i < self.n);
        unsafe { &*(self.rows.as_ptr().add(i * ADC_WORDS) as *const [u64; ADC_WORDS]) }
    }
}

fn bad_meta() -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, "meta parse failed")
}

/// Extract a `"key": [ ... ]` f32 array from the packer's JSON.
fn parse_f32_array(meta: &str, key: &str) -> Option<Vec<f32>> {
    let start = meta.find(key)? + key.len();
    let open = meta[start..].find('[')? + start;
    let close = meta[open..].find(']')? + open;
    Some(meta[open + 1..close].split(',').filter_map(|t| t.trim().parse().ok()).collect())
}

fn bytemuck_u8(v: &mut [u64]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 8) }
}

/// Per-query LUT: lut[dim * 4 + level] = (lo[d] + span[d]*level/3 - q_d)^2.
pub struct AdcLut {
    buf: [f32; ADC_DIMS * ADC_LEVELS],
}

impl AdcLut {
    pub fn new(codes: &AdcCodes, q: &[f32]) -> Self {
        assert!(q.len() == ADC_DIMS);
        let mut buf = [0f32; ADC_DIMS * ADC_LEVELS];
        for d in 0..ADC_DIMS {
            let step = codes.span[d] / 3.0;
            let base = codes.lo[d] - q[d];
            for l in 0..ADC_LEVELS {
                let off = step * l as f32;
                let v = base + off;
                buf[d * ADC_LEVELS + l] = v * v;
            }
        }
        AdcLut { buf }
    }

    /// Exact asymmetric distance: sum_d lut[d][code_d].
    /// Layout: dim i at byte i//4, bits 2*(i%4)..+2 (dim slot k = bits 2k..2k+1
    /// of the byte). Bytes pack little-endian into each u64 word: word w
    /// holds bytes 8w..=8w+7 = dims 32w..=32w+31.
    #[inline]
    pub fn score(&self, row: &[u64; ADC_WORDS]) -> f32 {
        // 4 independent accumulators: a single chain of 96 adds was ~43% of
        // the per-eval cost (adc_micro (a) 294ns -> (d) 167ns). Verified.
        let mut s0 = 0f32;
        let mut s1 = 0f32;
        let mut s2 = 0f32;
        let mut s3 = 0f32;
        for w in 0..ADC_WORDS {
            let x = row[w];
            let dbase = w * 32;
            for b in 0..8usize {
                let byte = (x >> (8 * b)) as usize & 0xFF;
                unsafe {
                    s0 += *self.buf.get_unchecked((dbase + 4 * b) * ADC_LEVELS + (byte & 3));
                    s1 += *self.buf.get_unchecked((dbase + 4 * b + 1) * ADC_LEVELS + ((byte >> 2) & 3));
                    s2 += *self.buf.get_unchecked((dbase + 4 * b + 2) * ADC_LEVELS + ((byte >> 4) & 3));
                    s3 += *self.buf.get_unchecked((dbase + 4 * b + 3) * ADC_LEVELS + (byte >> 6));
                }
            }
        }
        (s0 + s1) + (s2 + s3)
    }
}

struct LayerCsr {
    edges: Vec<u32>,
    off: Vec<u32>,
}

pub struct AdcNode {
    pub id: u64,
}

/// Layer-0 colocated code blocks (QG-style, 2026-10-15): for every node,
/// its layer-0 neighbors' codes stored inline in EDGE ORDER, so expanding a
/// node streams one sequential block instead of `deg` random 96B reads.
/// This is the leader mechanism (NGT-qg / SymphonyQG duplicated codes).
pub struct ColocBlocks {
    /// deg(cidx) * row_words u64s, concatenated for all nodes.
    pub blocks: Vec<u64>,
    /// n+1 element offsets into `blocks` (node cidx's block is
    /// blocks[off[cidx] .. off[cidx+1]]).
    pub off: Vec<u64>,
    pub n: usize,
}

impl ColocBlocks {
    /// Load a file written by adc_coloc (magic YPC1).
    pub fn load(path: &str) -> std::io::Result<Self> {
        use std::io::Read;
        let mut file = std::fs::File::open(path)?;
        let mut magic = [0u8; 4];
        file.read_exact(&mut magic)?;
        if &magic != b"YPC1" {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad magic"));
        }
        let mut buf8 = [0u8; 8];
        let mut rd8 = |f: &mut std::fs::File| -> std::io::Result<usize> {
            f.read_exact(&mut buf8).map(|_| u64::from_le_bytes(buf8) as usize)
        };
        let n = rd8(&mut file)?;
        let block_words = rd8(&mut file)?;
        if block_words % ADC_WORDS != 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "block words"));
        }
        let mut off = vec![0u64; n + 1];
        file.read_exact(unsafe {
            std::slice::from_raw_parts_mut(off.as_mut_ptr() as *mut u8, (n + 1) * 8)
        })?;
        let mut blocks = vec![0u64; block_words];
        file.read_exact(unsafe {
            std::slice::from_raw_parts_mut(blocks.as_mut_ptr() as *mut u8, block_words * 8)
        })?;
        // Council must-fix (member 2): validate the off table or a malformed
        // file drives OOB reads past `blocks` in the walk (demonstrated).
        if off[0] != 0 || (off[n] as usize) != block_words {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                "coloc off table total mismatch"));
        }
        for i in 0..n {
            let (a, b) = (off[i], off[i + 1]);
            if b < a || a % ADC_WORDS as u64 != 0 || (b - a) % ADC_WORDS as u64 != 0 {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                    "coloc off table malformed"));
            }
        }
        // Content tripwire (council A1) runs in set_coloc, which has graph
        // access; this loader validates STRUCTURE only (off table above).
        Ok(ColocBlocks { blocks, off, n })
    }
}

/// 2-bit ADC walk engine over an f32-built graph topology.
pub struct AdcHNSW {
    nodes: Vec<AdcNode>,
    codes: AdcCodes,
    csr: Vec<LayerCsr>,
    /// Layer-0 colocated blocks (optional; layer 0 walks on them when set).
    coloc: Option<ColocBlocks>,
    enter_point: Option<usize>,
    ef_search: usize,
}

impl AdcHNSW {
    /// Borrow the codes (for external score cross-checks).
    pub fn codes_ref(&self) -> &AdcCodes {
        &self.codes
    }

    /// Borrow one raw code row (for external score cross-checks).
    pub fn row_ref(&self, i: usize) -> &[u64; ADC_WORDS] {
        self.codes.row(i)
    }

    pub fn new(codes: AdcCodes) -> Self {
        AdcHNSW {
            nodes: Vec::new(),
            codes,
            csr: Vec::new(),
            coloc: None,
            enter_point: None,
            ef_search: 64,
        }
    }

    /// Attach layer-0 colocated blocks (built by adc_coloc from the SAME
    /// graph; the gate asserts node-count agreement).
    pub fn set_coloc(&mut self, coloc: ColocBlocks) {
        assert_eq!(coloc.n, self.nodes.len(), "coloc n != graph n");
        // Council must-fix (member 2): bind the coloc file to THIS graph's
        // layer-0 edge count — a stale/rebuilt-elsewhere coloc file attaches
        // silently otherwise.
        assert_eq!(coloc.off[coloc.n] as usize / ADC_WORDS, self.csr[0].edges.len(),
                   "coloc layer-0 edge count != graph layer-0 edges (stale coloc file?)");
        // Council acceptance test A1 (member 1): content tripwire — every
        // sampled block row must be bitwise-equal to the edge target's code.
        let cl = &coloc;
        let mut rng_state = 0x9E37_79B9_7F4A_7C15u64;
        let sample = cl.n.min(256);
        for _ in 0..sample {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            let cidx = (rng_state % cl.n as u64) as usize;
            let a = cl.off[cidx] as usize;
            let deg = (cl.off[cidx + 1] as usize - a) / ADC_WORDS;
            let cedges = self.edges_of(0, cidx);
            assert_eq!(deg, cedges.len(), "coloc degree mismatch at node {cidx}");
            for i in 0..deg {
                let block_row = unsafe {
                    &*(cl.blocks.as_ptr().add(a + i * ADC_WORDS) as *const [u64; ADC_WORDS])
                };
                let truth = self.codes.row(cedges[i] as usize);
                assert!(block_row == truth,
                        "COLOC PAIRING BROKEN at node {cidx} edge {i}: block row != codes.row(edge)");
            }
        }
        self.coloc = Some(coloc);
    }

    /// Export layer-0 CSR (for the colocation builder).
    pub fn layer0_csr(&self) -> (Vec<u32>, Vec<u32>) {
        let l = &self.csr[0];
        (l.edges.clone(), l.off.clone())
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn set_ef_search(&mut self, ef: usize) {
        self.ef_search = ef.max(1);
    }

    /// Same YPFL topology loader as bit_hnsw::load_ypfl (v2/v3/v4/v5).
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
                nodes.push(AdcNode { id });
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
                nodes.push(AdcNode { id });
            }
            for _ in 0..num_layers {
                let edges_len = rd8(&mut file, &mut buf8)?;
                let mut edges = Vec::with_capacity(edges_len);
                for _ in 0..edges_len {
                    file.read_exact(&mut buf4)?;
                    edges.push(u32::from_le_bytes(buf4));
                    file.read_exact(&mut buf4)?; // cached f32 dist — skipped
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

    #[inline(always)]
    fn edges_of(&self, layer: usize, idx: usize) -> &[u32] {
        let l = &self.csr[layer];
        &l.edges[l.off[idx] as usize..l.off[idx + 1] as usize]
    }

    fn greedy_closest(&self, ep: usize, level: usize, lut: &AdcLut) -> usize {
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

    fn search_layer(&self, ep: usize, level: usize, lut: &AdcLut, ef: usize) -> Vec<(usize, f32)> {
        let ef = ef.max(1);
        let n = self.nodes.len();
        with_visited(n, |visited, gen| {
            // Keys are f32 ADC scores: same sort_key transform as float_hnsw
            // (total-order u32) keeps the slim 8-byte heaps and integer compares.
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
                // Prefetch what the expansion will actually read: the
                // colocated block at layer 0, else the arena rows.
                if level == 0 && self.coloc.is_some() {
                    let cl = self.coloc.as_ref().unwrap();
                    let p = unsafe { cl.blocks.as_ptr().add(cl.off[cidx as usize] as usize) };
                    unsafe { prefetch(p) };
                } else {
                    for &to in cedges.iter().take(4) {
                        unsafe { prefetch(self.codes.rows.as_ptr().add(to as usize * ADC_WORDS)) };
                    }
                }
                if level == 0 && self.coloc.is_some() {
                    // Colocated expansion: neighbor codes stream sequentially
                    // from this node's inline block (edge order = block order).
                    let cl = self.coloc.as_ref().unwrap();
                    let bstart = cl.off[cidx as usize] as usize;
                    for (i, &to) in cedges.iter().enumerate() {
                        let t = to as usize;
                        if visited[t] != gen {
                            visited[t] = gen;
                            let row = unsafe {
                                &*(cl.blocks.as_ptr().add(bstart + i * ADC_WORDS)
                                    as *const [u64; ADC_WORDS])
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

    /// q: raw payload-space query (384 f32). Returns (id, adc_score).
    pub fn search(&self, q: &[f32], k: usize) -> Vec<(u64, f32)> {
        if k == 0 || self.nodes.is_empty() {
            return Vec::new();
        }
        let lut = AdcLut::new(&self.codes, q);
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

/// f32 TOTAL order -> u32 (same transform as float_hnsw::sort_key).
#[inline(always)]
fn sort_key(d: f32) -> u32 {
    let bits = d.to_bits();
    bits ^ (((bits as i32) >> 31) as u32 | 0x8000_0000)
}

#[inline(always)]
fn unsort_key(k: u32) -> f32 {
    f32::from_bits(k ^ (((!k) as i32) >> 31) as u32 | 0x8000_0000)
}
