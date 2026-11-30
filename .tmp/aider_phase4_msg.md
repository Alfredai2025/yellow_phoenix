Create src/algebra/rotor.rs. Implement:

- geodesic_distance(a: &BinaryMultivector, b: &BinaryMultivector) -> u32:
  Hamming distance (XOR popcount across both chunks).

- bridge_score(a: &BinaryMultivector, b: &BinaryMultivector, c: &BinaryMultivector, lambda: f32) -> f32:
  min(d_PAP(a,c), d_PAP(c,b)) - lambda * abs(d_PAP(a,c) - d_PAP(c,b)).
  Lower is better (C is close to both A and B AND equidistant).

- find_bridge(a: &BinaryMultivector, b: &BinaryMultivector, candidates: &[BinaryMultivector]) -> Option<(usize, f32)>:
  Return index and score of best bridge candidate (lowest bridge_score).

Add tests:
- identical A and B should return candidate with lowest distance
- 3 candidates where middle one is clearly the bridge

Use crate::types::multivector::BinaryMultivector and crate::distance::pap_distance. The crate is no_std outside tests; avoid std.
