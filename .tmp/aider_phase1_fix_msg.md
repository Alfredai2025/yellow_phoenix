Phase 1 ternary multivector is implemented, but Part 0 declared several modules whose files do not exist yet, so `cargo test --lib` fails. Create empty placeholder source files for the modules declared in Part 0 so the crate compiles after Phase 1. Each placeholder should contain only a `// TODO: Phase N` comment at the top.

Create these files:
- src/types/graded.rs — `// TODO: Phase 2`
- src/algebra/conformal.rs — `// TODO: Phase 7`
- src/algebra/dual.rs — `// TODO: Phase 5`
- src/algebra/flow.rs — `// TODO: Phase 8`
- src/algebra/meet_join.rs — `// TODO: Phase 6`
- src/algebra/rotor.rs — `// TODO: Phase 4`
- src/algebra/wedge.rs — `// TODO: Phase 3`
- src/core/geometric_autopoiesis.rs — `// TODO: Part 2`
- src/ffi_kernel.rs — `// TODO: Part 2`

Also fix the compiler warning in src/types/ternary.rs: remove the unnecessary `mut` from `let mut pos = TernaryMultivector::from_binary(&b);` in `test_signed_overlap_opposite`.

Do not change any other logic. Ensure `cargo test --lib` compiles and the ternary tests pass.
