//! Recognizer: cosine scan with the moat-gated threshold.
//!
//! Arithmetic contract (binding for the golden fixture):
//!   - both sides promoted f32 → f64;
//!   - sequential accumulation, i = 0..d-1, in a plain for loop
//!     (no SIMD, no chunks, no rayon, no reordering — same order = same
//!     IEEE-754 bits on every conforming platform);
//!   - the query is normalized first (sequential f64 sum of squares, f64
//!     sqrt, divide); keys are used AS STORED, never renormalized;
//!   - hit rule: best_sim >= theta; strictly-greater comparison during the
//!     scan so the FIRST index wins ties.

/// Return the index of the best-matching pair (cosine >= theta), or None.
/// Ties resolve to the earliest index (strictly-greater scan). A stored
/// zero-norm key is impossible (the write path validates queries) but is
/// skipped defensively rather than dividing by zero.
pub(crate) fn best_match(pairs: &[(Vec<f32>, u32)], query: &[f32], theta: f64) -> Option<usize> {
    if pairs.is_empty() {
        return None;
    }
    // query norm: sequential f64 sum of squares
    let mut qssq = 0f64;
    for &c in query {
        let c = c as f64;
        qssq += c * c;
    }
    if qssq <= 0.0 || !qssq.is_finite() {
        return None;
    }
    let qnorm = qssq.sqrt();
    let mut best_sim = f64::NEG_INFINITY;
    let mut best_idx = None;
    for (idx, (key, _ans)) in pairs.iter().enumerate() {
        if key.len() != query.len() {
            continue; // defensive: write path guarantees dim equality
        }
        let mut dot = 0f64;
        let mut kssq = 0f64;
        for i in 0..query.len() {
            let q = query[i] as f64 / qnorm;
            let k = key[i] as f64;
            dot += q * k;       // normalized query · raw key, sequential
            kssq += k * k;
        }
        if kssq <= 0.0 || !kssq.is_finite() {
            continue; // zero/invalid key: cannot form a cosine
        }
        let sim = dot / kssq.sqrt();
        if sim.is_finite() && sim > best_sim {
            best_sim = sim;
            best_idx = Some(idx);
        }
    }
    match best_idx {
        Some(i) if best_sim >= theta => Some(i),
        _ => None,
    }
}
