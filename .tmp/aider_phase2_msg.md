Create src/types/graded.rs with a GradedMultivector struct wrapping BinaryMultivector. Define three grade masks as constants:
- GRADE0_MASK: [0x000000000000FFFF, 0] — bits 0..15 (scalar/magnitude)
- GRADE1_MASK: [0xFFFFFFFFFFFF0000, 0x00000000000FFFFF] — bits 16..95 (vectors/topics)
- GRADE2_MASK: [0, 0xFFFFFFFFFFF00000] — bits 96..127 (bivectors/relationships)

Implement:
- grade_project(&self, grade: u8) -> BinaryMultivector: mask raw bits by grade mask
- grade_popcount(&self, grade: u8) -> u32: popcount of projected grade
- grade_weighted_distance(&self, other: &Self) -> f32: average of d_PAP for grade0, grade1, and 2x grade2, divided by 4.0

Add tests verifying grade projection isolates the correct bits and grade_weighted_distance penalizes relationship differences more heavily.

Use crate::types::multivector::BinaryMultivector and crate::distance::pap_distance. The crate is no_std outside tests; use alloc where needed.
