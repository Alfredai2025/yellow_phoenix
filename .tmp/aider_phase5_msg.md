Create src/algebra/dual.rs. Implement:

- hodge_dual(a: &BinaryMultivector) -> BinaryMultivector:
  Bitwise complement (!a.0[0], !a.0[1]).

- gap_score(query: &BinaryMultivector, candidate: &BinaryMultivector) -> f32:
  d_PAP(query, candidate) * max(0.0, 1.0 - d_PAP(hodge_dual(query), candidate)).
  This finds papers far from query but NOT matching the complement too closely (i.e., valid papers in a different field, not noise).

- find_gap(query: &BinaryMultivector, candidates: &[BinaryMultivector]) -> Option<(usize, f32)>:
  Return index and score of candidate with highest gap_score.

Add tests:
- query identical to candidate should score 0
- candidate that is the exact complement should also score low (noise)
- candidate in a different but valid region should score high

Use crate::types::multivector::BinaryMultivector and crate::distance::pap_distance. The crate is no_std outside tests; avoid std.
