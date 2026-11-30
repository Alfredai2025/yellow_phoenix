// Copyright (C) 2026 Marc John Sawyer
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Cymatics Harmonic Hologram — Metadata-enriched composite frequencies.
//!
//! Each paper derives its "pitch" from:
//!   1. Embedding angle: θ_emb = atan2(e₁, e₀)
//!   2. Title first letter: θ_title = (first_letter % 26) * 2π/26
//!   3. Word count: θ_words = (word_count % 20) * 2π/20
//!   4. Char count: θ_chars = (char_count % 50) * 2π/50
//!   5. Year: θ_year = (year % 50) * 2π/50
//!
//! Composite frequency = weighted sum (like a chord):
//!   θ = θ_emb + θ_title/2 + θ_words/4 + θ_chars/8 + θ_year/16  (mod 2π)
//!
//! This creates a deterministic "cheat sheet" in frequency space.
//! Papers with same metadata cluster on the circle.
//! Semantic neighbors with similar metadata resonate strongly.

use alloc::vec::Vec;
use hashbrown::HashMap;
use core::f32::consts::PI;

const N_BINS: usize = 512;
const HARMONICS: [usize; 9] = [1, 2, 4, 8, 16, 32, 64, 128, 256];

/// Metadata for one paper
#[derive(Clone, Copy, Debug)]
pub struct PaperMeta {
    pub first_letter: u8,   // 'A'-'Z' or 'a'-'z'
    pub word_count: u8,     // 1-255
    pub char_count: u16,    // total chars in title
    pub year: u16,          // publication year
}

impl PaperMeta {
    pub fn from_parts(first: u8, words: u8, chars: u16, year: u16) -> Self {
        Self { first_letter: first, word_count: words, char_count: chars, year }
    }
}

/// Compute composite frequency from embedding + metadata
pub fn composite_frequency(emb: &[f32], meta: &PaperMeta) -> f32 {
    let emb_angle = if emb.len() >= 2 {
        let mut a = emb[1].atan2(emb[0]);
        if a < 0.0 { a += 2.0 * PI; }
        a
    } else {
        0.0
    };

    let title_freq = ((meta.first_letter.to_ascii_uppercase() as f32 - b'A' as f32) / 26.0) * 2.0 * PI;
    let word_freq = ((meta.word_count as f32 % 20.0) / 20.0) * 2.0 * PI;
    let char_freq = ((meta.char_count as f32 % 50.0) / 50.0) * 2.0 * PI;
    let year_freq = ((meta.year as f32 % 50.0) / 50.0) * 2.0 * PI;

    // Weighted chord: embedding is dominant, metadata adds harmonics
    let composite = emb_angle
        + title_freq * 0.5
        + word_freq * 0.25
        + char_freq * 0.125
        + year_freq * 0.0625;

    composite % (2.0 * PI)
}

/// ---------------------------------------------------------------------------
/// Harmonic Field — one vault = vibrating plate
/// ---------------------------------------------------------------------------

pub struct HarmonicField {
    pub cos_fields: Vec<Vec<f32>>,
    pub paper_ids: Vec<u64>,
    pub paper_angles: Vec<f32>,
    pub paper_metas: Vec<PaperMeta>,
}

impl HarmonicField {
    pub fn new() -> Self {
        Self {
            cos_fields: vec![vec![0.0f32; N_BINS]; HARMONICS.len()],
            paper_ids: Vec::new(),
            paper_angles: Vec::new(),
            paper_metas: Vec::new(),
        }
    }

    pub fn inject(&mut self, paper_id: u64, angle: f32, meta: PaperMeta) {
        for (h_idx, &n) in HARMONICS.iter().enumerate() {
            let n_f = n as f32;
            for b in 0..N_BINS {
                let bin_angle = (b as f32 / N_BINS as f32) * 2.0 * PI;
                let diff = n_f * (bin_angle - angle);
                self.cos_fields[h_idx][b] += diff.cos();
            }
        }
        self.paper_ids.push(paper_id);
        self.paper_angles.push(angle);
        self.paper_metas.push(meta);
    }

    pub fn query(&self, query_angle: f32, query_meta: &PaperMeta, top_k: usize) -> Vec<(u64, f32)> {
        let mut scores: Vec<(u64, f32)> = self.paper_ids.iter().enumerate()
            .map(|(idx, &pid)| {
                let paper_angle = self.paper_angles[idx];
                let paper_meta = &self.paper_metas[idx];
                let mut resonance = 0.0f32;
                for (h_idx, &n) in HARMONICS.iter().enumerate() {
                    let n_f = n as f32;
                    let diff = n_f * (query_angle - paper_angle);
                    let q_bin = ((query_angle / (2.0 * PI)) * (N_BINS as f32)) as usize % N_BINS;
                    let field_strength = self.cos_fields[h_idx][q_bin];
                    resonance += diff.cos() * field_strength.abs();
                }
                // Metadata bonus: exact match boosts score
                let mut meta_bonus = 0.0f32;
                if paper_meta.first_letter == query_meta.first_letter { meta_bonus += 50.0; }
                if paper_meta.word_count == query_meta.word_count { meta_bonus += 30.0; }
                if (paper_meta.year / 5) == (query_meta.year / 5) { meta_bonus += 20.0; } // same 5-year block
                (pid, resonance + meta_bonus)
            })
            .collect();
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));
        scores.truncate(top_k);
        scores
    }

    pub fn len(&self) -> usize { self.paper_ids.len() }
}

/// ---------------------------------------------------------------------------
/// Cymatics Cascade
/// ---------------------------------------------------------------------------

pub struct CymaticsCascade {
    pub l1_bits: u8,
    pub l2_bits: u8,
    pub l3_bits: u8,
    pub fields: HashMap<u64, HarmonicField>,
}

impl CymaticsCascade {
    pub fn new(l1: u8, l2: u8, l3: u8) -> Self {
        Self { l1_bits: l1, l2_bits: l2, l3_bits: l3, fields: HashMap::new() }
    }

    pub fn field_id(&self, angle: f32) -> u64 {
        let total = (self.l1_bits + self.l2_bits + self.l3_bits) as usize;
        let normalized = angle / (2.0 * PI);
        let mut id: u64 = 0;
        for i in 0..total {
            let bit_pos = (normalized * (1u64 << (i + 1)) as f32) as u64 % 2;
            id = (id << 1) | bit_pos;
        }
        id
    }

    pub fn insert(&mut self, paper_id: u64, embedding: &[f32], meta: PaperMeta) {
        let angle = composite_frequency(embedding, &meta);
        let fid = self.field_id(angle);
        self.fields.entry(fid)
            .or_insert_with(HarmonicField::new)
            .inject(paper_id, angle, meta);
    }

    pub fn query(&self, embedding: &[f32], meta: PaperMeta, top_k: usize) -> Vec<(u64, f32)> {
        let angle = composite_frequency(embedding, &meta);
        let fid = self.field_id(angle);
        self.fields.get(&fid)
            .map(|f| f.query(angle, &meta, top_k))
            .unwrap_or_default()
    }

    pub fn len(&self) -> usize { self.fields.values().map(|f| f.len()).sum() }
    pub fn field_count(&self) -> usize { self.fields.len() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_emb(seed: u8) -> Vec<f32> {
        let angle = (seed as f32 / 256.0) * 2.0 * PI;
        vec![angle.cos(), angle.sin()]
    }

    fn fake_meta(seed: u8) -> PaperMeta {
        PaperMeta::from_parts(
            b'A' + (seed % 26),
            (seed % 15) + 1,
            (seed as u16 % 100) + 10,
            2000 + (seed as u16 % 26),
        )
    }

    #[test]
    fn test_composite_frequency() {
        let emb = vec![1.0f32, 0.0];
        let meta = PaperMeta::from_parts(b'T', 5, 20, 2023);
        let f = composite_frequency(&emb, &meta);
        assert!(f >= 0.0 && f < 2.0 * PI);
    }

    #[test]
    fn test_metadata_bonus() {
        let mut field = HarmonicField::new();
        let emb = fake_emb(1);
        let meta1 = PaperMeta::from_parts(b'T', 5, 20, 2023);
        let meta2 = PaperMeta::from_parts(b'G', 3, 15, 2019);
        field.inject(1, composite_frequency(&emb, &meta1), meta1);
        field.inject(2, composite_frequency(&emb, &meta2), meta2);

        // Query with same meta as paper 1
        let r = field.query(composite_frequency(&emb, &meta1), &meta1, 2);
        assert_eq!(r[0].0, 1); // exact metadata match wins
    }

    #[test]
    fn test_cascade_insert_query() {
        let mut c = CymaticsCascade::new(8, 4, 4);
        for i in 0..200 {
            let emb = fake_emb(i as u8);
            let meta = fake_meta(i as u8);
            c.insert(i as u64, &emb, meta);
        }
        let q_emb = fake_emb(100);
        let q_meta = fake_meta(100);
        let r = c.query(&q_emb, q_meta, 5);
        assert!(!r.is_empty());
    }
}
