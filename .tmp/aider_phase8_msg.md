Create src/algebra/flow.rs. Implement:

- velocity_binary(a: &BinaryMultivector, b: &BinaryMultivector) -> BinaryMultivector:
  XOR of a and b (bits that changed).

- predict_binary(a: &BinaryMultivector, b: &BinaryMultivector, t: f32) -> BinaryMultivector:
  Start from a, flip t fraction of the velocity bits.
  Round threshold = (t.clamp(0.0, 1.0) * 128.0).round() as usize bits.
  Flip bits in order from chunk 0 to chunk 1, low bits first.
  t=0 returns a, t=1 returns b.

- velocity_ternary(a: &TernaryMultivector, b: &TernaryMultivector) -> TernaryMultivector:
  Compute signed difference.
  neg bits = bits that went +1 -> -1 or 0 -> -1.
  pos bits = bits that went -1 -> +1 or 0 -> +1.

Add tests:
- predict_binary with t=0 returns a, t=1 returns b
- predict_binary with t=0.5 flips approximately half the differing bits
- velocity_ternary with known +1/-1 transitions

Use crate::types::multivector::BinaryMultivector and crate::types::ternary::TernaryMultivector. The crate is no_std outside tests; avoid std.
