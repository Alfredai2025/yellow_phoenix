// Copyright (C) 2026 Marc John Sawyer
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Multi-channel pattern-based holographic vault.
//!
//! 4 channels (Power2, Prime, Fibonacci, Cube).
//! Each channel is an independent hologram.
//! A paper must resonate in ≥2 channels to be a true match.

use alloc::vec::Vec;
use hashbrown::HashMap;
use crate::pattern_keys::PatternBank;

/// Single holographic channel (same math as before, but with pattern keys)
pub struct HologramChannel {
    pub wave_field: Vec<f32>,
    pub paper_ids: Vec<u64>,
    pub contents: Vec<Vec<f32>>,
}

impl HologramChannel {
    pub fn new(dim: usize) -> Self {
        Self { wave_field: vec![0.0f32; dim], paper_ids: Vec::new(), contents: Vec::new() }
    }

    pub fn inject(&mut self, paper_id: u64, key: &[f32], content: &[f32]) {
        let bound: Vec<f32> = key.iter().zip(content.iter()).map(|(k, c)| k * c).collect();
        for (i, &val) in bound.iter().enumerate() { self.wave_field[i] += val; }
        self.paper_ids.push(paper_id);
        self.contents.push(content.to_vec());
    }

    pub fn query(&self, query_key: &[f32], top_k: usize) -> Vec<(u64, f32)> {
        let raw: Vec<f32> = self.wave_field.iter().zip(query_key.iter()).map(|(w, q)| w * q).collect();
        let mut scores: Vec<(u64, f32)> = self.contents.iter().enumerate()
            .map(|(idx, content)| {
                let score: f32 = raw.iter().zip(content.iter()).map(|(r, c)| r * c).sum();
                (self.paper_ids[idx], score)
            })
            .collect();
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));
        scores.truncate(top_k);
        scores
    }
}

/// Multi-channel vault: 4 independent holograms
pub struct PatternVault {
    pub channels: [HologramChannel; 4],
    pub dim: usize,
}

impl PatternVault {
    pub fn new(dim: usize) -> Self {
        Self {
            channels: [
                HologramChannel::new(dim),
                HologramChannel::new(dim),
                HologramChannel::new(dim),
                HologramChannel::new(dim),
            ],
            dim,
        }
    }

    pub fn inject(&mut self, paper_id: u64, keys: &[Vec<f32>; 4], content: &[f32]) {
        for i in 0..4 {
            self.channels[i].inject(paper_id, &keys[i], content);
        }
    }

    /// Query all 4 channels, require ≥2 channel hits for consensus
    pub fn query_consensus(&self, query_keys: &[Vec<f32>; 4], top_k: usize, min_channels: usize) -> Vec<(u64, f32)> {
        let mut channel_hits: HashMap<u64, (usize, f32)> = HashMap::new();
        for i in 0..4 {
            let results = self.channels[i].query(&query_keys[i], top_k);
            for (pid, score) in results {
                let entry = channel_hits.entry(pid).or_insert((0, 0.0f32));
                entry.0 += 1;
                entry.1 += score;
            }
        }
        // Filter: must appear in ≥min_channels
        let mut consensus: Vec<(u64, f32)> = channel_hits.into_iter()
            .filter(|(_, (hits, _))| *hits >= min_channels)
            .map(|(pid, (_, total_score))| (pid, total_score))
            .collect();
        consensus.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));
        consensus.truncate(top_k);
        consensus
    }
}

/// Cascade router: L1/L2/L3 prefix on POWER2 key (fastest channel)
pub struct PatternCascade {
    pub l1_bits: u8,
    pub l2_bits: u8,
    pub l3_bits: u8,
    pub vaults: HashMap<u64, PatternVault>,
    pub dim: usize,
    pub bank: PatternBank,
}

impl PatternCascade {
    pub fn new(l1: u8, l2: u8, l3: u8, dim: usize) -> Self {
        Self { l1_bits: l1, l2_bits: l2, l3_bits: l3, vaults: HashMap::new(), dim, bank: PatternBank::new() }
    }

    /// Route by Power2 key prefix (your cascade math)
    pub fn vault_id(&self, power2_key: &[f32]) -> u64 {
        let total = (self.l1_bits + self.l2_bits + self.l3_bits) as usize;
        let mut id: u64 = 0;
        let mut bits = 0;
        for i in 0..power2_key.len() {
            if bits >= total { break; }
            let bit = if power2_key[i] > 0.0 { 1u64 } else { 0u64 };
            id = (id << 1) | bit;
            bits += 1;
        }
        id
    }

    pub fn insert(&mut self, paper_id: u64, embedding: &[f32]) {
        let keys = self.bank.generate_keys(embedding);
        let content: Vec<f32> = embedding.iter().map(|&x| x).collect();
        let vid = self.vault_id(&keys[0]); // route by Power2 key
        self.vaults.entry(vid)
            .or_insert_with(|| PatternVault::new(self.dim))
            .inject(paper_id, &keys, &content);
    }

    pub fn query(&self, embedding: &[f32], top_k: usize) -> Vec<(u64, f32)> {
        let keys = self.bank.generate_keys(embedding);
        let vid = self.vault_id(&keys[0]);
        self.vaults.get(&vid)
            .map(|v| v.query_consensus(&keys, top_k, 2)) // require ≥2 channels
            .unwrap_or_default()
    }

    pub fn len(&self) -> usize {
        self.vaults.values().map(|v| v.channels[0].paper_ids.len()).sum()
    }

    pub fn vault_count(&self) -> usize {
        self.vaults.len()
    }
}
