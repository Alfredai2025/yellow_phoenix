Create src/algebra/wedge.rs. Implement:

- wedge_product(a: &BinaryMultivector, b: &BinaryMultivector) -> f32:
  Compute ((hamming_distance(a,b) - overlap_count(a,b)) / max_popcount(a,b)) clamped to [-1.0, 1.0].
  Positive means novel (more different than overlapping), negative means redundant (more overlapping than different).
  Return 0.0 if both vectors are empty.
  Use BinaryMultivector::hamming_distance for Hamming distance and bitwise AND popcount for overlap.

- novelty_score(base: &BinaryMultivector, candidate: &BinaryMultivector) -> f32:
  max(0.0, wedge_product(base, candidate))

- most_novel(base: &BinaryMultivector, candidates: &[BinaryMultivector]) -> Option<(usize, f32)>:
  Return index and score of candidate with highest novelty_score.

Add tests:
- identical vectors return 0.0
- disjoint equal-size vectors return 1.0
- subset returns negative
- most_novel picks the right candidate from a list

Use crate::types::multivector::BinaryMultivector. The crate is no_std outside tests; avoid std.
