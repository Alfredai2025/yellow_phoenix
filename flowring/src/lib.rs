//! Flow Ring — a verified-success learning organ.
//!
//! PARKED design (council verdicts 2026-11-12, RULING Q / R / R-2): the ring
//! learns from verified outcomes only and advises at most ONE entry vertex.
//! It never touches the timed path, the walk, the graph, or any exam set.
//!
//! THE FIVE LAWS (each measured, not chosen — see README.md):
//!   1. Compass, not map — store where to start, not what the answer is.
//!   2. B→A asymmetry — record success, NEVER punish failure.
//!   3. The moat — recognition similarity is bimodal; θ has no room to move.
//!   4. The stop-rule tax — entry advice can only touch the descent.
//!   5. Zero harm — silence is a legal answer.
//!
//! This crate is a standalone packaging of the frozen constitution. The
//! production θ is the const below; it is deliberately NOT a config option.
//! Do not add dials, heuristics, eviction policies, or engine hooks — the
//! design is a measured local peak and the job here is fidelity.

mod learner;
mod memory;
mod persist;
mod recognizer;

pub use crate::memory::CAPACITY;

use std::io;
use std::path::Path;

/// The recognition gate. Fixed by the moat law (Law 3): measured recognition
/// similarity is bimodal (92.2% of repeats ≥ 0.70, 7.1% < 0.30, 0.8% in the
/// dial's whole range), so θ ∈ [0.40, 0.70] is identical in practice, and the
/// only θ change ever measured to do anything (0.30) bought +0.1pp at the
/// cost of the first harm ever measured. Any proposal to move this value
/// inherits the burden of explaining what changed about the bimodality.
pub const THETA: f64 = 0.5;

/// The Flow Ring. See crate docs.
pub struct Ring {
    pub(crate) dim: usize,
    /// LRU order: index 0 = oldest (eviction candidate), last = MRU.
    pub(crate) pairs: Vec<(Vec<f32>, u32)>,
    /// Test-only theta override (`None` = production `THETA`). Only
    /// `with_theta_for_tests` can set it; it exists solely for the Law 3
    /// (moat) test and is compiled out of the public surface's reach.
    #[cfg(test)]
    pub(crate) theta_override: Option<f64>,
}

impl Ring {
    /// Create an empty ring over `d`-dimensional query vectors.
    pub fn new(d: usize) -> Ring {
        Ring {
            dim: d,
            pairs: Vec::new(),
            #[cfg(test)]
            theta_override: None,
        }
    }

    /// The theta this instance recognizes at. Production instances always
    /// use `THETA`; test instances may override (crate-internal only).
    #[inline]
    pub(crate) fn theta(&self) -> f64 {
        #[cfg(test)]
        {
            self.theta_override.unwrap_or(THETA)
        }
        #[cfg(not(test))]
        {
            THETA
        }
    }

    /// A→B: recognize the query; on a hit (cosine ≥ θ, first-index tie-break)
    /// move the firing pair to the MRU end and return its stored answer
    /// vertex. On a miss — or for any invalid input (zero vector, NaN/Inf,
    /// wrong dimension) — return None. Silence is a legal answer.
    pub fn advise(&mut self, query: &[f32]) -> Option<u32> {
        let q = match valid_query(query, self.dim) {
            Some(q) => q,
            None => return None,
        };
        let theta = self.theta();
        let idx = recognizer::best_match(&self.pairs, q, theta)?;
        let pair = self.pairs.remove(idx);
        let ans = pair.1;
        self.pairs.push(pair); // hit moves to MRU
        Some(ans)
    }

    /// B→A, verified success: if the query is recognized, OVERWRITE the stored
    /// answer of the firing pair (key untouched, position untouched — the
    /// constitution names no move on the B→A leg); if not recognized, APPEND
    /// (query, answer) at the MRU end. Invalid queries are ignored.
    pub fn report_success(&mut self, query: &[f32], answer: u32) {
        let q = match valid_query(query, self.dim) {
            Some(q) => q,
            None => return,
        };
        let theta = self.theta();
        match recognizer::best_match(&self.pairs, q, theta) {
            Some(idx) => {
                self.pairs[idx].1 = answer;
            }
            None => {
                self.pairs.push((q.to_vec(), answer));
                if self.pairs.len() > CAPACITY {
                    self.pairs.remove(0); // evict oldest (LRU)
                }
            }
        }
    }

    /// B→A, failure: DO NOTHING. Literally nothing. This is Law 2 — the most
    /// load-bearing clause in the constitution. Failure reports are polluted
    /// by the walk's stop-rule tax (a "failed" answer may have been relocated,
    /// not wrong), so any failure-reactive behavior converts the tax into
    /// actively wrong learning (measured: failure-eviction LOST −8.7pp under
    /// 30% drift). This function exists so callers cannot "forget" to report
    /// failure and so no future contributor can add punishment logic.
    #[allow(unused_variables)]
    pub fn report_failure(&mut self, query: &[f32]) {
        // Law 2: never punish failure. No-op by constitution.
    }

    /// Number of pairs currently in memory (≤ CAPACITY).
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    /// Save a versioned snapshot (magic FLSNAP01). Round-trip is
    /// byte-identical: save → load → save produces the same file.
    pub fn save<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        persist::save(self, path.as_ref())
    }

    /// Load a snapshot written by `save`. Fails on bad magic, dimension
    /// mismatch, or malformed lengths; never trusts the file's byte count.
    pub fn load<P: AsRef<Path>>(path: P) -> io::Result<Ring> {
        persist::load(path.as_ref())
    }

    /// TEST-ONLY accessor (RULING S closing step, item 4). Not part of the
    /// supported public surface: returns (keys, answers) in LRU order
    /// (index 0 = oldest) for fixture assertions. Gated on `debug_assertions`
    /// (the standard Rust idiom for test-only-but-integration-test-visible:
    /// present in `cargo test` debug builds, absent from release builds).
    /// The ruling's literal `#[cfg(test)]` cannot work here — `#[cfg(test)]`
    /// items are invisible to integration tests, which link the lib compiled
    /// without cfg(test); disclosed as the one authorized adaptation.
    #[cfg(debug_assertions)]
    #[doc(hidden)]
    pub fn debug_dump_lru(&self) -> (Vec<Vec<f32>>, Vec<u32>) {
        (
            self.pairs.iter().map(|(k, _)| k.clone()).collect(),
            self.pairs.iter().map(|(_, a)| *a).collect(),
        )
    }

    /// Test-only constructor with an explicit theta. NOT part of the public
    /// contract: it exists solely for the Law 3 (moat) test inside this
    /// crate, which must run the identical traffic at theta ∈ {0.4, 0.5,
    /// 0.6, 0.7}. Production code paths always use `THETA`. This is
    /// deliberately `pub(crate)` — integration tests cannot widen the dial.
    #[cfg(test)]
    pub(crate) fn with_theta_for_tests(d: usize, theta: f64) -> Ring {
        let mut r = Ring::new(d);
        r.theta_override = Some(theta);
        r
    }
}

/// Validate a query: right dimension, every component finite, non-zero norm.
/// Returns the query slice if valid. Never panics.
fn valid_query<'a>(query: &'a [f32], dim: usize) -> Option<&'a [f32]> {
    if query.len() != dim || dim == 0 {
        return None;
    }
    let mut ssq = 0f64;
    for &c in query {
        let c = c as f64;
        if !c.is_finite() {
            return None;
        }
        ssq += c * c;
    }
    if ssq <= 0.0 {
        return None; // zero vector
    }
    Some(query)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Law 3 (the moat): on bimodal traffic — the measured real-world shape —
    /// advice streams are IDENTICAL for every theta in [0.40, 0.70]. The
    /// recognizer's errors never live near the threshold.
    #[test]
    fn moat_identical_streams_in_bimodal_regime() {
        let d = 8;
        // Bimodal traffic: strong keys (sim ~0.95 with their twin) and weak
        // probes (sim ~0.10), nothing in the theta gap.
        let strong: Vec<f32> = (0..d).map(|i| if i == 0 { 1.0 } else { 0.05 * (i as f32) }).collect();
        let weak: Vec<f32> = (0..d).map(|i| if i == 1 { 1.0 } else { 0.02 * (i as f32) }).collect();
        let twin: Vec<f32> = strong.iter().map(|&x| x * 1.01).collect();

        let mut streams = Vec::new();
        for theta in [0.4f64, 0.5, 0.6, 0.7] {
            let mut r = Ring::with_theta_for_tests(d, theta);
            let mut stream = Vec::new();
            // seed
            r.report_success(&strong, 7);
            r.report_success(&weak, 9);
            // advice on both modes + an unknown
            stream.push(r.advise(&twin));     // strong hit
            stream.push(r.advise(&weak));     // exact-key hit
            stream.push(r.advise(&vec![0.0f32; d].iter().enumerate().map(|(i, _)| if i == 7 { 1.0 } else { 0.0 }).collect::<Vec<_>>()));
            // a success overwrite on the strong key + an append
            r.report_success(&twin, 42);
            r.report_success(&vec![0.0f32; d].iter().enumerate().map(|(i, _)| if i == 3 { 1.0 } else { 0.0 }).collect::<Vec<_>>(), 11);
            stream.push(r.advise(&strong));
            stream.push(r.advise(&twin));
            streams.push(stream);
        }
        for s in &streams[1..] {
            assert_eq!(&streams[0], s, "moat violated: advice streams differ across theta");
        }
    }
}
