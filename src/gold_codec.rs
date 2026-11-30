// SPDX-License-Identifier: AGPL-3.0-or-later
// Yellow Phoenix — Gold codec backend ("Path 1": per-dimension kmeans codes).
//
// The map's verified winner (see yp_ann campaign, 2026-10): per-dim Lloyd
// levels on mean-centered vectors, packed b bits/dim, decoded as books[code]+mu,
// scored by COSINE DOT on unit-normalized reconstructions. At matched bytes this
// family beat Google's published RSLM reference at 12/12 settings (3 datasets,
// council-audited, brute-force reproduced).
//
// Semantics differ from pq.rs (which is L2-ascending): the gold codec ranks by
// DESCENDING cosine dot product. query() mirrors pq.rs's (query, candidates,
// top_k) shape for drop-in ranker-slot use.
//
// Binary layout (.goldbin), little-endian:
//   magic "YPG1" | u32 n | u32 d | u32 k | mu[d] f32 | books[d*k] f32 | codes[n*d] u8

use std::fs::File;
use std::io::{BufReader, Read, Result};

pub struct GoldCodec {
    pub n: usize,
    pub dim: usize,
    pub k: usize,
    books: Vec<f32>, // d*k, row-major per dim (sorted-levels export)
    mu: Vec<f32>,    // d
    codes: Vec<u8>,  // n*d
    norms: Vec<f32>, // n — ||recon_i||_2, precomputed at load
}

impl GoldCodec {
    pub fn load(path: &str) -> Result<Self> {
        let mut r = BufReader::new(File::open(path)?);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        assert_eq!(&magic, b"YPG1", "bad goldbin magic");
        let mut u = [0u8; 4];
        let mut rd_u32 = |r: &mut BufReader<File>| -> Result<u32> {
            r.read_exact(&mut u)?;
            Ok(u32::from_le_bytes(u))
        };
        let n = rd_u32(&mut r)? as usize;
        let d = rd_u32(&mut r)? as usize;
        let k = rd_u32(&mut r)? as usize;
        assert!(k >= 2 && k <= 256, "k out of range");
        let mut mu = vec![0f32; d];
        r.read_exact(bytemuck_cast_mut(&mut mu))?;
        let mut books = vec![0f32; d * k];
        r.read_exact(bytemuck_cast_mut(&mut books))?;
        let mut codes = vec![0u8; n * d];
        r.read_exact(&mut codes)?;
        // Precompute reconstruction norms (cosine protocol: Python reference
        // normalizes reconstructions before scoring — crown check caught this).
        let mut norms = vec![0f32; n];
        for i in 0..n {
            let mut s = 0.0f32;
            for j in 0..d {
                let c = codes[i * d + j] as usize;
                let v = books[j * k + c] + mu[j];
                s += v * v;
            }
            norms[i] = s.sqrt();
        }
        Ok(GoldCodec { n, dim: d, k, books, mu, codes, norms })
    }

    /// Cosine dot of reconstructed vector `id` against (unit) query:
    /// dot(books[code]+mu, q) / ||recon||_2.
    #[inline]
    pub fn score(&self, query: &[f32], id: usize) -> f32 {
        let d = self.dim;
        let k = self.k;
        let row = id * d;
        let mut s = 0.0f32;
        for j in 0..d {
            let c = self.codes[row + j] as usize;
            s += (self.books[j * k + c] + self.mu[j]) * query[j];
        }
        s / self.norms[id]
    }

    /// Top-k by descending score over candidates — mirrors pq.rs interface shape.
    pub fn query(&self, query: &[f32], candidates: &[usize], top_k: usize) -> Vec<(usize, f32)> {
        assert_eq!(query.len(), self.dim);
        let mut results: Vec<(usize, f32)> = Vec::with_capacity(top_k.min(candidates.len()) + 1);
        let mut worst_best = f32::NEG_INFINITY;
        for &idx in candidates {
            let s = self.score(query, idx);
            if s > worst_best || results.len() < top_k {
                results.push((idx, s));
                results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                if results.len() > top_k {
                    results.pop();
                }
                worst_best = results.last().map(|(_, s)| *s).unwrap_or(f32::NEG_INFINITY);
            }
        }
        results
    }


    /// Reconstruction norm (cosine denominator).
    #[inline]
    pub fn norm(&self, id: usize) -> f32 { self.norms[id] }

    /// Per-query LUT for cosine dot: lut[j*k+c] = (book+mu)*q[j].
    /// Score = sum_j lut[...] / norms[id] (identical to score(), faster path).
    pub fn dot_lut(&self, q: &[f32]) -> Vec<f32> {
        let (d, k) = (self.dim, self.k);
        let mut lut = vec![0f32; d * k];
        for j in 0..d {
            for c in 0..k {
                lut[j * k + c] = (self.books[j * k + c] + self.mu[j]) * q[j];
            }
        }
        lut
    }

    /// Per-query LUT for squared L2: lut[j*k+c] = (book+mu-q)^2.
    /// Score = -sum_j lut[...] (negated so higher=closer, same merge logic).
    pub fn l2_lut(&self, q: &[f32]) -> Vec<f32> {
        let (d, k) = (self.dim, self.k);
        let mut lut = vec![0f32; d * k];
        for j in 0..d {
            for c in 0..k {
                let v = self.books[j * k + c] + self.mu[j] - q[j];
                lut[j * k + c] = v * v;
            }
        }
        lut
    }

    /// Gather-sum of a per-query LUT over item `id`'s codes.
    #[inline]
    pub fn score_lut(&self, lut: &[f32], id: usize) -> f32 {
        let (d, k) = (self.dim, self.k);
        let row = id * d;
        let mut s = 0.0f32;
        for j in 0..d {
            s += lut[j * k + self.codes[row + j] as usize];
        }
        s
    }

    pub fn bytes_per_vec(&self) -> usize {
        self.dim * (self.k.trailing_zeros() as usize).max(1) / 8
    }
}

fn bytemuck_cast_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe {
        std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> GoldCodec {
        // d=3, k=2, n=4; books sorted per dim; mu zeroed
        GoldCodec {
            n: 4, dim: 3, k: 2,
            books: vec![0.0, 1.0,  0.0, 1.0,  0.0, 1.0], // dim levels {0,1} each
            mu: vec![0.0; 3],
            codes: vec![
                0, 0, 0, // -> (0,0,0)
                1, 1, 1, // -> (1,1,1)
                1, 0, 1, // -> (1,0,1)
                0, 1, 0, // -> (0,1,0)
            ],
            // gf_mr0: norms field added to GoldCodec after this helper was
            // written (all-ones = unit norms, score() divides by them -> the
            // expectations below are unchanged). Pre-existing compile break
            // of the lib-test target; minimal repair to unblock the mr0
            // heap property tests.
            norms: vec![1.0; 4],
        }
    }

    #[test]
    fn score_picks_expected_order() {
        let g = tiny();
        let q = [1.0f32, 1.0, 1.0];
        assert_eq!(g.score(&q, 1), 3.0); // (1,1,1)
        assert_eq!(g.score(&q, 2), 2.0); // (1,0,1)
        assert_eq!(g.score(&q, 3), 1.0); // (0,1,0)
        assert_eq!(g.score(&q, 0), 0.0); // (0,0,0)
        let top = g.query(&q, &[0, 1, 2, 3], 2);
        assert_eq!(top[0].0, 1);
        assert_eq!(top[1].0, 2);
    }

    #[test]
    fn mu_offsets_decode() {
        let mut g = tiny();
        g.mu = vec![10.0, 0.0, 0.0];
        let q = [1.0f32, 0.0, 0.0];
        assert_eq!(g.score(&q, 0), 10.0); // code0 dim0 = book 0.0 + mu 10
        assert_eq!(g.score(&q, 1), 11.0); // code1 dim0 = book 1.0 + mu 10
    }
}
