// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer

//! bit_hnsw.rs — 1-bit popcount navigation engine (BUILD PIVOT gate build,
//! 2026-10-15). Council-bound chunk: transcribes float_hnsw.rs's SIGNED walk
//! patterns onto the popcount distance over 512-bit sign codes:
//!   P29 epoch-stamped visited array (thread-local, no per-query HashSet)
//!   P30 slim 8-byte heap elements (u32 key, u32 idx), integer compares
//!   P32 greedy carried distance (no recompute per hop)
//!   P34 immutable CSR edges — 4-byte here (to only; distances are computed
//!      on demand, never cached on edges: Hamming is 10ns, a cache miss isn't)
//!   P36 software prefetch of the edge slice + first neighbor code rows
//!   P39 hop counters (reuses float_hnsw's pub statics — one instrument)
//! The f32 engine stays frozen and untouched. Graph topology loads from a
//! YPFL file (v2/v3/v4/v5 — the f32 arena and cached edge dists are skipped).
//! Construction-on-Hamming is the post-gate step, deliberately not here.

use std::cell::RefCell;
use std::collections::BinaryHeap;
use std::sync::OnceLock;

/// 512-bit sign code row = 8 x u64 (64 B). Bit convention: rotated dim i
/// lives at byte i//8, bit 7-(i%8) (np.packbits MSB-first, pack_bits1.py).
/// Within one u64 word that is bit 63-(i%64), so each word must be assembled
/// BIG-ENDIAN from the file bytes. (Council bugfix 2026-10-15: a raw LE
/// memcpy byte-reverses every 8-byte group, desyncing query vs corpus bits —
/// Hamming ~random, recall exactly 0.0000. Both council fix locations were
/// verified equivalent; the corpus side keeps the standard convention.)
pub const BITS1_WORDS: usize = 8;
pub const BITS1_BITS: usize = 512;

/// P36: software prefetch (same shape as float_hnsw::prefetch).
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

/// 8x u64 Hamming — the hamming_u64x8 kernel class measured in the pivot
/// microbench (bit1_micro.rs): ~10ns single, ~8-24ns batched.
#[inline(always)]
pub fn hamming_u64x8(a: &[u64; 8], b: &[u64; 8]) -> u32 {
    let mut d = 0u32;
    for i in 0..8 {
        d += (a[i] ^ b[i]).count_ones();
    }
    d
}

thread_local! {
    /// P29: epoch-stamped visited scratch (same design as float_hnsw).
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

/// CSR edge store for one layer: flat u32 targets, (n+1) prefix offsets.
struct LayerCsr {
    edges: Vec<u32>,
    off: Vec<u32>,
}

/// A node: user-facing id only. Codes live in the flat `codes` arena.
pub struct BitNode {
    pub id: u64,
}

/// 1-bit navigation engine over a graph built by the f32 engine.
pub struct BitHNSW {
    nodes: Vec<BitNode>,
    /// n * 8 u64s — the packed 512-bit sign codes (row i = codes[i*8..i*8+8]).
    codes: Vec<u64>,
    csr: Vec<LayerCsr>,
    enter_point: Option<usize>,
    ef_search: usize,
}

impl BitHNSW {
    /// n from a loaded codes file; topology is filled by `load_ypfl`.
    pub fn from_codes(codes_bytes: &[u8]) -> Self {
        assert!(codes_bytes.len() % (BITS1_WORDS * 8) == 0, "codes not a multiple of 64B");
        // Corpus rows are np.packbits output: dim i at byte i//8, bit 7-(i%8).
        // The rotator builds query words MSB-first (1 << 63-(i%64)), so each
        // u64 must be assembled BIG-ENDIAN to match. A raw LE memcpy
        // byte-reverses every 8-byte group and silently desyncs query vs
        // corpus bits (Hamming ~random, recall exactly 0.0000) — council
        // bugfix 2026-10-15, verified in a /tmp build (recall 0.0000 -> 0.7193).
        let words = codes_bytes.len() / 8;
        let mut codes = vec![0u64; words];
        for i in 0..words {
            codes[i] = u64::from_be_bytes(
                codes_bytes[i * 8..i * 8 + 8].try_into().unwrap());
        }
        BitHNSW {
            nodes: Vec::new(),
            codes,
            csr: Vec::new(),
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

    /// Load graph TOPOLOGY from a YPFL file (v2/v3/v4/v5). The f32/fp16
    /// arena and cached edge distances are skipped — the bit walk computes
    /// Hamming on demand. Node count must match the codes file.
    pub fn load_ypfl(&mut self, path: &str) -> std::io::Result<()> {
        use std::io::{Read, Seek, SeekFrom};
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

        // skip the arena (f32 for v2/v3/v5, fp16 for v4)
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
            // v2 interleaves: per node, id + off, then that node's per-layer
            // edge lists (count, then count x (to, f32 dist)).
            let mut layers: Vec<Vec<Vec<u32>>> = (0..num_layers)
                .map(|_| vec![Vec::new(); node_count])
                .collect();
            for idx in 0..node_count {
                file.read_exact(&mut buf8)?;
                let id = u64::from_le_bytes(buf8);
                let _off = rd8(&mut file, &mut buf8)?;
                nodes.push(BitNode { id });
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
            return self.finish_load(nodes, csr, node_count);
        }

        // v3/v4/v5: all nodes first, then per-layer CSR (flat edges + offsets)
        for _ in 0..node_count {
            file.read_exact(&mut buf8)?;
            let id = u64::from_le_bytes(buf8);
            let _off = rd8(&mut file, &mut buf8)?;
            nodes.push(BitNode { id });
        }
        if v == 3 || v == 4 || v == 5 {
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
        self.finish_load(nodes, csr, node_count)
    }

    fn finish_load(&mut self, nodes: Vec<BitNode>, csr: Vec<LayerCsr>, node_count: usize)
        -> std::io::Result<()>
    {
        if node_count != self.codes.len() / BITS1_WORDS {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("graph n={node_count} != codes n={}", self.codes.len() / BITS1_WORDS)));
        }
        self.nodes = nodes;
        self.csr = csr;
        Ok(())
    }

    #[inline(always)]
    fn row(&self, i: usize) -> &[u64; 8] {
        debug_assert!(i < self.nodes.len());
        unsafe { &*(self.codes.as_ptr().add(i * BITS1_WORDS) as *const [u64; 8]) }
    }

    #[inline(always)]
    fn edges_of(&self, layer: usize, idx: usize) -> &[u32] {
        let l = &self.csr[layer];
        &l.edges[l.off[idx] as usize..l.off[idx + 1] as usize]
    }

    /// P32: greedy descent with carried distance (identical semantics to
    /// float_hnsw::greedy_closest — Hamming is deterministic, so carrying
    /// the computed distance changes no values).
    fn greedy_closest(&self, ep: usize, level: usize, q: &[u64; 8]) -> usize {
        let mut curr = ep;
        let mut dist = hamming_u64x8(self.row(curr), q);
        let mut changed = true;
        while changed {
            changed = false;
            for &to in self.edges_of(level, curr) {
                let d2 = hamming_u64x8(self.row(to as usize), q);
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

    /// The signed search_layer walk, transcribed: P29 epoch visited, P30
    /// slim heaps (integer keys — Hamming needs no sort_key transform),
    /// P36 prefetch, P39 hop counters.
    fn search_layer(&self, ep: usize, level: usize, q: &[u64; 8], ef: usize) -> Vec<(usize, u32)> {
        let ef = ef.max(1);
        let n = self.nodes.len();
        with_visited(n, |visited, gen| {
            debug_assert!(n <= u32::MAX as usize, "BitHNSW: N > u32::MAX");
            let mut candidates: BinaryHeap<(u32, u32)> = BinaryHeap::new();
            let mut results: BinaryHeap<(u32, u32)> = BinaryHeap::new();
            let d0 = hamming_u64x8(self.row(ep), q);
            candidates.push((!d0, ep as u32));
            results.push((d0, ep as u32));
            visited[ep] = gen;

            while let Some((cinv, cidx)) = candidates.pop() {
                let cd = !cinv;
                if results.len() >= ef && cd > results.peek().unwrap().0 {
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
                for &to in cedges.iter().take(4) {
                    unsafe { prefetch(self.codes.as_ptr().add(to as usize * BITS1_WORDS)) };
                }
                for &to in cedges {
                    let t = to as usize;
                    if visited[t] != gen {
                        visited[t] = gen;
                        let k = hamming_u64x8(self.row(t), q);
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

            let mut out: Vec<(usize, u32)> = Vec::with_capacity(results.len());
            while let Some((k, i)) = results.pop() {
                out.push((i as usize, k));
            }
            out.reverse();
            out
        })
    }

    /// Full search: greedy descent over upper layers, beam search at layer 0.
    pub fn search(&self, q: &[u64; 8], k: usize) -> Vec<(u64, u32)> {
        if k == 0 || self.nodes.is_empty() {
            return Vec::new();
        }
        let ef = self.ef_search.max(k);
        let ep = match self.enter_point {
            Some(e) => e,
            None => return Vec::new(),
        };
        let mut curr = ep;
        for l in (1..self.csr.len()).rev() {
            curr = self.greedy_closest(curr, l, q);
        }
        let mut res = self.search_layer(curr, 0, q, ef);
        res.truncate(k);
        res.into_iter().map(|(idx, d)| (self.nodes[idx].id, d)).collect()
    }
}

/// Query-side rotation: the council-prescribed recipe from pack_bits1.py —
/// L2-normalize, zero-pad d->512, fixed-seed random +/-1 diagonal, normalized
/// WHT (1/sqrt(512)), sign bit. The diagonal signs are precomputed from the
/// rotation seed by pack_bits1.py's convention and loaded from a 512-f32
/// sidecar (numpy PCG64 is not reimplemented in Rust; the sidecar IS the
/// seed materialized — same reproducibility, one source).
pub struct BitRotator {
    signs: Vec<f32>, // 512
}

impl BitRotator {
    pub fn load(path: &str) -> std::io::Result<Self> {
        use std::io::Read;
        let mut file = std::fs::File::open(path)?;
        let mut buf = Vec::new();
        file.read_to_end(&mut buf)?;
        assert!(buf.len() == 512 * 4, "signs sidecar must be 512 f32");
        let signs = buf.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        Ok(BitRotator { signs })
    }

    /// Rotate a query (d <= 512 raw dims) into a 512-bit sign code.
    pub fn rotate_sign(&self, q: &[f32]) -> [u64; 8] {
        let d = q.len().min(BITS1_BITS);
        let mut buf = [0f32; BITS1_BITS];
        let mut norm = 0f32;
        for &v in &q[..d] {
            norm += v * v;
        }
        let norm = norm.sqrt();
        for i in 0..d {
            buf[i] = if norm > 0.0 { q[i] / norm } else { 0.0 };
        }
        for i in 0..BITS1_BITS {
            buf[i] *= self.signs[i];
        }
        fwht512(&mut buf);
        let inv = (BITS1_BITS as f32).sqrt().recip();
        let mut out = [0u64; 8];
        for i in 0..BITS1_BITS {
            if buf[i] * inv > 0.0 {
                out[i >> 6] |= 1u64 << (63 - (i & 63));
            }
        }
        out
    }
}

/// In-place 512-point Walsh-Hadamard transform (same butterfly order as
/// pack_bits1.py's fwht: stride h doubling, x+y / x-y per pair).
fn fwht512(a: &mut [f32; 512]) {
    let mut h = 1usize;
    while h < 512 {
        let mut base = 0usize;
        while base < 512 {
            for i in 0..h {
                let x = a[base + i];
                let y = a[base + h + i];
                a[base + i] = x + y;
                a[base + h + i] = x - y;
            }
            base += 2 * h;
        }
        h *= 2;
    }
}
