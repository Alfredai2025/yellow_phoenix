Create src/algebra/meet_join.rs. Implement:

- meet(papers: &[BinaryMultivector]) -> BinaryMultivector:
  Bitwise AND across all papers (shared bits). Return empty if input empty.

- join(papers: &[BinaryMultivector]) -> BinaryMultivector:
  Bitwise OR across all papers (combined bits). Return empty if input empty.

- consensus_strength(papers: &[BinaryMultivector]) -> f32:
  meet_popcount / min_popcount. Ratio of shared bits to smallest paper. 1.0 = perfect agreement, 0.0 = no overlap.

- coverage_breadth(papers: &[BinaryMultivector]) -> f32:
  join_popcount / max_popcount. Ratio of combined bits to largest paper. 1.0 = no new info, >1.0 = breadth increases.

Add tests:
- 3 identical papers -> consensus 1.0, coverage 1.0
- 3 disjoint papers -> consensus 0.0, coverage = 3.0 (if same size)
- 2 overlapping papers -> consensus between 0 and 1

Use crate::types::multivector::BinaryMultivector. The crate is no_std outside tests; avoid std.
