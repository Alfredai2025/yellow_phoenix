// Copyright (C) 2026 Marc John Sawyer
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Complex Optical Hologram — Fourier holography with prism color channels.
//!
//! Real complex math: amplitude + phase, wave superposition, interference.
//! 4 color channels = 4 different phase encodings of the same embedding.
//! Prism = frequency band splitting (coarse to fine).
//! Progressive harmonics = query Red→Green→Blue→Violet until strong resonance.
//! Consensus = paper must appear in ≥2 color channels.

use alloc::vec::Vec;
use hashbrown::HashMap;
use num_complex::Complex32;
use core::f32::consts::PI;

/// ---------------------------------------------------------------------------
/// Complex Phasor Encoding — embedding → wave (amplitude=1, phase from emb)
/// ---------------------------------------------------------------------------

/// Encode embedding as complex phasor: e^(i * phase)
#[inline]
pub fn phasor(phase: f32) -> Complex32 {
    Complex32::new(phase.cos(), phase.sin())
}

/// Red channel: direct phase = embedding[i] * π
pub fn encode_red(emb: &[f32]) -> Vec<Complex32> {
    (0..512).map(|i| {
        let phase = emb[i % emb.len()] * PI;
        phasor(phase)
    }).collect()
}

/// Green channel: shifted sampling = embedding[i*2] * π
pub fn encode_green(emb: &[f32]) -> Vec<Complex32> {
    (0..512).map(|i| {
        let phase = emb[(i * 2) % emb.len()] * PI;
        phasor(phase)
    }).collect()
}

/// Blue channel: triple sampling = embedding[i*3] * π
pub fn encode_blue(emb: &[f32]) -> Vec<Complex32> {
    (0..512).map(|i| {
        let phase = emb[(i * 3) % emb.len()] * PI;
        phasor(phase)
    }).collect()
}

/// Violet channel: mixed pair = (emb[i] + emb[i+1])/2 * π
pub fn encode_violet(emb: &[f32]) -> Vec<Complex32> {
    (0..512).map(|i| {
        let a = emb[i % emb.len()];
        let b = emb[(i + 1) % emb.len()];
        let phase = (a + b) * 0.5 * PI;
        phasor(phase)
    }).collect()
}

/// All 4 color encodings
pub fn encode_all_colors(emb: &[f32]) -> [Vec<Complex32>; 4] {
    [
        encode_red(emb),
        encode_green(emb),
        encode_blue(emb),
        encode_violet(emb),
    ]
}

/// ---------------------------------------------------------------------------
/// Color Channel — one complex wave-field (like one color of light)
/// ---------------------------------------------------------------------------

pub struct ColorChannel {
    /// Wave-field: W = Σᵢ paper_waveᵢ (complex superposition)
    pub wave_field: Vec<Complex32>,
    /// Paper IDs
    pub paper_ids: Vec<u64>,
    /// Clean paper waves for exact cleanup
    pub paper_waves: Vec<Vec<Complex32>>,
}

impl ColorChannel {
    pub fn new() -> Self {
        Self {
            wave_field: vec![Complex32::new(0.0, 0.0); 512],
            paper_ids: Vec::new(),
            paper_waves: Vec::new(),
        }
    }

    /// Inject: superpose paper wave into field
    pub fn inject(&mut self, paper_id: u64, wave: &[Complex32]) {
        for (i, &w) in wave.iter().enumerate() {
            self.wave_field[i] += w;
        }
        self.paper_ids.push(paper_id);
        self.paper_waves.push(wave.to_vec());
    }

    /// Query band: unbind with query wave, measure coherence in frequency band
    /// band_start..band_end = which frequencies to check (the "prism" split)
    pub fn query_band(&self, query_wave: &[Complex32], band_start: usize, band_end: usize, top_k: usize) -> Vec<(u64, f32)> {
        let start = band_start.min(512);
        let end = band_end.min(512);
        
        // Unbind: multiply wave_field by conjugate of query (inverse rotation)
        let mut raw = vec![Complex32::new(0.0, 0.0); 512];
        for i in start..end {
            raw[i] = self.wave_field[i] * query_wave[i].conj();
        }
        
        // Cleanup: measure coherence (magnitude of correlation) for each paper
        let mut scores: Vec<(u64, f32)> = self.paper_waves.iter().enumerate()
            .map(|(idx, paper_wave)| {
                // Dot product in complex space: sum of raw * paper_wave
                let coherence: Complex32 = (start..end)
                    .map(|i| raw[i] * paper_wave[i])
                    .sum();
                // Score = magnitude of coherence vector
                (self.paper_ids[idx], coherence.norm())
            })
            .collect();
        
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));
        scores.truncate(top_k);
        scores
    }

    pub fn len(&self) -> usize { self.paper_ids.len() }
}

/// ---------------------------------------------------------------------------
/// Optical Vault — 4 color channels + prism bands + progressive harmonics
/// ---------------------------------------------------------------------------

pub struct OpticalVault {
    pub channels: [ColorChannel; 4],
    /// Resonance threshold for progressive harmonic early-stop
    pub resonance_threshold: f32,
}

impl OpticalVault {
    pub fn new() -> Self {
        Self {
            channels: [ColorChannel::new(), ColorChannel::new(), ColorChannel::new(), ColorChannel::new()],
            resonance_threshold: 200.0,
        }
    }

    pub fn insert(&mut self, paper_id: u64, colors: &[Vec<Complex32>; 4]) {
        for i in 0..4 {
            self.channels[i].inject(paper_id, &colors[i]);
        }
    }

    /// Progressive harmonic query:
    /// Harmonic 1: Red band only (low freq, coarse, fast)
    /// Harmonic 2: Red+Green (mid-low)
    /// Harmonic 3: Red+Green+Blue (mid-high)
    /// Harmonic 4: Full spectrum (all frequencies, fine)
    /// Stop early when resonance exceeds threshold
    pub fn query_progressive(&self, query_colors: &[Vec<Complex32>; 4], top_k: usize) -> Vec<(u64, f32)> {
        let mut all_hits: HashMap<u64, (usize, f32)> = HashMap::new();
        
        // Harmonic bands (prism splits)
        let bands = [
            (0, 128,   "red"),      // coarse, long wavelength
            (0, 256,   "orange"),   // mid-low
            (0, 384,   "yellow"),   // mid-high
            (0, 512,   "white"),    // full spectrum
        ];
        
        for (start, end, _name) in bands {
            let mut band_hits: HashMap<u64, f32> = HashMap::new();
            
            // Query all 4 color channels at this band
            for c in 0..4 {
                let results = self.channels[c].query_band(&query_colors[c], start, end, top_k * 2);
                for (pid, score) in results {
                    *band_hits.entry(pid).or_insert(0.0) += score;
                }
            }
            
            // Add to consensus tracker
            for (pid, score) in band_hits {
                let entry = all_hits.entry(pid).or_insert((0, 0.0));
                entry.0 += 1;
                entry.1 += score;
            }
            
            // Check if top result has strong consensus (≥2 colors + high score)
            let mut candidates: Vec<(u64, usize, f32)> = all_hits.iter()
                .map(|(&pid, (hits, score))| (pid, *hits, *score))
                .filter(|(_, hits, _)| *hits >= 2)
                .collect();
            candidates.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(core::cmp::Ordering::Equal));
            
            if !candidates.is_empty() && candidates[0].2 > self.resonance_threshold {
                // Arrow hit target — strong resonance across multiple colors
                let mut out: Vec<(u64, f32)> = candidates.into_iter()
                    .map(|(pid, _, score)| (pid, score))
                    .collect();
                out.truncate(top_k);
                return out;
            }
        }
        
        // Full spectrum done — return best consensus hits
        let mut final_candidates: Vec<(u64, f32)> = all_hits.into_iter()
            .filter(|(_, (hits, _))| *hits >= 2)
            .map(|(pid, (_, score))| (pid, score))
            .collect();
        final_candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));
        final_candidates.truncate(top_k);
        final_candidates
    }

    /// Query full spectrum immediately (no progressive stop)
    pub fn query_full(&self, query_colors: &[Vec<Complex32>; 4], top_k: usize) -> Vec<(u64, f32)> {
        let mut all_hits: HashMap<u64, f32> = HashMap::new();
        for c in 0..4 {
            let results = self.channels[c].query_band(&query_colors[c], 0, 512, top_k * 2);
            for (pid, score) in results {
                *all_hits.entry(pid).or_insert(0.0) += score;
            }
        }
        let mut out: Vec<(u64, f32)> = all_hits.into_iter().collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));
        out.truncate(top_k);
        out
    }

    pub fn len(&self) -> usize { self.channels[0].len() }
}

/// ---------------------------------------------------------------------------
/// Optical Cascade — L1/L2/L3 router + optical vaults
/// ---------------------------------------------------------------------------

pub struct OpticalCascade {
    pub l1_bits: u8,
    pub l2_bits: u8,
    pub l3_bits: u8,
    pub vaults: HashMap<u64, OpticalVault>,
}

impl OpticalCascade {
    pub fn new(l1: u8, l2: u8, l3: u8) -> Self {
        Self { l1_bits: l1, l2_bits: l2, l3_bits: l3, vaults: HashMap::new() }
    }

    /// Route by Red channel prefix (fundamental frequency)
    pub fn vault_id(&self, red_key: &[Complex32]) -> u64 {
        let total = (self.l1_bits + self.l2_bits + self.l3_bits) as usize;
        let mut id: u64 = 0;
        let mut bits = 0;
        for i in 0..red_key.len() {
            if bits >= total { break; }
            // Bit = sign of real part (phase quadrant)
            let bit = if red_key[i].re >= 0.0 { 1u64 } else { 0u64 };
            id = (id << 1) | bit;
            bits += 1;
        }
        id
    }

    pub fn insert(&mut self, paper_id: u64, embedding: &[f32]) {
        let colors = encode_all_colors(embedding);
        let vid = self.vault_id(&colors[0]); // route by Red channel
        self.vaults.entry(vid)
            .or_insert_with(OpticalVault::new)
            .insert(paper_id, &colors);
    }

    pub fn query_progressive(&self, embedding: &[f32], top_k: usize) -> Vec<(u64, f32)> {
        let colors = encode_all_colors(embedding);
        let vid = self.vault_id(&colors[0]);
        self.vaults.get(&vid)
            .map(|v| v.query_progressive(&colors, top_k))
            .unwrap_or_default()
    }

    pub fn query_full(&self, embedding: &[f32], top_k: usize) -> Vec<(u64, f32)> {
        let colors = encode_all_colors(embedding);
        let vid = self.vault_id(&colors[0]);
        self.vaults.get(&vid)
            .map(|v| v.query_full(&colors, top_k))
            .unwrap_or_default()
    }

    pub fn len(&self) -> usize {
        self.vaults.values().map(|v| v.len()).sum()
    }

    pub fn vault_count(&self) -> usize {
        self.vaults.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_emb(seed: u8) -> Vec<f32> {
        (0..384).map(|i| ((seed as f32 + i as f32) / 384.0) * 2.0 - 1.0).collect()
    }

    #[test]
    fn test_encode_colors() {
        let emb = fake_emb(42);
        let colors = encode_all_colors(&emb);
        assert_eq!(colors[0].len(), 512);
        assert_eq!(colors[1].len(), 512);
        assert_eq!(colors[2].len(), 512);
        assert_eq!(colors[3].len(), 512);
        // All phasors have magnitude ≈ 1
        assert!((colors[0][0].norm() - 1.0).abs() < 0.001);
    }

    #[test]
    fn test_color_channel_inject_query() {
        let mut ch = ColorChannel::new();
        let emb = fake_emb(1);
        let wave = encode_red(&emb);
        ch.inject(1, &wave);
        ch.inject(2, &encode_red(&fake_emb(2)));
        
        let results = ch.query_band(&wave, 0, 512, 2);
        assert_eq!(results[0].0, 1);
        assert!(results[0].1 > results[1].1);
    }

    #[test]
    fn test_optical_vault_consensus() {
        let mut vault = OpticalVault::new();
        let emb1 = fake_emb(1);
        let emb2 = fake_emb(2);
        vault.insert(1, &encode_all_colors(&emb1));
        vault.insert(2, &encode_all_colors(&emb2));
        
        let q = encode_all_colors(&emb1);
        let r = vault.query_progressive(&q, 2);
        assert_eq!(r[0].0, 1);
    }

    #[test]
    fn test_progressive_harmonics() {
        let mut vault = OpticalVault::new();
        for i in 0..50 {
            vault.insert(i as u64, &encode_all_colors(&fake_emb(i as u8)));
        }
        let q = encode_all_colors(&fake_emb(25));
        let r = vault.query_progressive(&q, 5);
        assert!(!r.is_empty());
    }

    #[test]
    fn test_cascade_routing() {
        let mut c = OpticalCascade::new(8, 4, 4);
        for i in 0..100 {
            c.insert(i as u64, &fake_emb(i as u8));
        }
        assert_eq!(c.len(), 100);
        let r = c.query_progressive(&fake_emb(50), 5);
        assert!(!r.is_empty());
    }
}
