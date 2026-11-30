Implement Part 0 scaffolding and Phase 1 Ternary Multivector for the Mirror Mesh geometric kernel.

Part 0 — scaffolding:
- Cargo.toml: ensure `[lib] crate-type = ["cdylib", "rlib"]` and `[dependencies] libc = "0.2"` are present (they should already be).
- src/lib.rs: add `pub mod algebra;` and `pub mod ffi_kernel;` after the existing module declarations. Keep existing `pub mod core;` and others.
- src/core/mod.rs: add `pub mod geometric_autopoiesis;`.
- src/types/mod.rs: add `pub mod graded;` and `pub mod ternary;` alongside the existing `pub mod multivector;`.
- Create src/algebra/mod.rs with:
```rust
pub mod conformal;
pub mod dual;
pub mod flow;
pub mod meet_join;
pub mod rotor;
pub mod wedge;
```

Part 1 — Ternary Multivector:
- Create src/types/ternary.rs with a `TernaryMultivector` struct storing two `[u64; 2]` arrays: `pos` for +1 bits and `neg` for -1 bits.
- Implement:
  - `new() -> Self` empty
  - `from_binary(b: &BinaryMultivector) -> Self` where every set bit in `b` becomes +1
  - `superpose(&self, other: &Self) -> Self` adding two ternary vectors with clamping to {-1, 0, +1}. Handle conflict cancellation (pos + neg = 0), reinforcement (pos + pos = pos, neg + neg = neg), and zero reinforcement.
  - `signed_overlap(&self, other: &Self) -> i32`: sum over both chunks of `pos_pos + neg_neg - pos_neg - neg_pos`
  - `magnitude(&self) -> u32`: total count of pos and neg bits
  - `to_binary(&self) -> BinaryMultivector`: `pos | neg`, discarding sign
- Add `#[cfg(test)]` tests for each method.
- The crate is `no_std` outside tests; use `extern crate alloc` and `alloc::vec::Vec` where needed. Import `BinaryMultivector` from `crate::types::multivector::BinaryMultivector`.

- Modify src/distance.rs:
  - Add `use crate::types::ternary::TernaryMultivector;`.
  - Add `ternary_pap_distance(a: &TernaryMultivector, b: &TernaryMultivector) -> f32`: compute signed overlap, take absolute value, divide by `sqrt(mag_a * mag_b)`, return `1.0 - similarity`. Return `0.0` if both vectors are empty, `1.0` if exactly one is empty.
  - Add tests for `ternary_pap_distance`.

Make sure everything compiles with `cargo test --lib`. Do not change existing logic in src/distance.rs except to add the ternary function and tests.
