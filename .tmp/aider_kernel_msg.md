Create src/core/geometric_autopoiesis.rs — the Geometric Autopoiesis Kernel that wires all 8 algebraic phases into Yellow's loop.

Implement these structs and methods:

GeometricState { scalar: BinaryMultivector, vector: BinaryMultivector, bivector: BinaryMultivector, history: Vec<BinaryMultivector> }
- to_binary() -> BinaryMultivector: flatten the three grades into a single 128-bit multivector. Use grade masks: scalar = bits 0..15, vector = bits 16..95, bivector = bits 96..127. Use constants GRADE0_MASK, GRADE1_MASK, GRADE2_MASK from crate::types::graded.
- snapshot(): push to_binary() onto history, cap at 64 entries (drop oldest if exceeded).

Diagnosis { stuck: bool, novelty_score: f32, blind_spot: f32, exploration_radius: i16 }
Proposal { bridge_idx: usize, bridge_score: f32, superposition: TernaryMultivector, conformal_distance: f32 }
Evaluation { consensus: f32, coverage: f32, novelty: f32, approved: bool }

GeometricAutopoiesis { state: GeometricState, novelty_threshold: f32, bridge_lambda: f32, safety_radius: f32 }
- new(state: GeometricState) -> Self with defaults novelty_threshold=0.25, bridge_lambda=0.5, safety_radius=10.0
- observe(health_bits: &BinaryMultivector, alarm_bits: &BinaryMultivector) -> TernaryMultivector: pos = healthy & !alarmed, neg = alarmed. Convert inputs to ternary, superpose.
- diagnose() -> Diagnosis: current = state.to_binary(). Compare current to last history entry using novelty_score(current, last). If no history, novelty_score=1.0. blind_spot = pap_distance(&hodge_dual(current), &current). stuck = novelty_score < novelty_threshold. exploration_radius = safety_radius as i16.
- propose(desired: &BinaryMultivector, candidates: &[BinaryMultivector]) -> Option<Proposal>: current = state.to_binary(). Use find_bridge(current, desired, candidates) to get (bridge_idx, bridge_score). superposition = TernaryMultivector::from_binary(current).superpose(&TernaryMultivector::from_binary(desired)). conformal_distance = conformal_distance between ConformalPoint from current LSH popcounts and ConformalPoint from desired LSH popcounts (use total popcount as cx, 0 as cy/cz). Return Proposal { bridge_idx, bridge_score, superposition, conformal_distance }.
- evaluate(test_results: &[BinaryMultivector]) -> Evaluation: consensus = consensus_strength(test_results), coverage = coverage_breadth(test_results), novelty = max novelty_score(current, r) over test_results (0.0 if empty). approved = consensus > 0.7 && coverage > 0.9.
- predict(proposed: &BinaryMultivector, t: f32) -> BinaryMultivector: predict_binary(state.to_binary(), proposed, t.clamp(0.0, 1.0))
- consolidate(hbs: &[BinaryMultivector]) -> Vec<usize>: keep indices where novelty_score(hbs[i], hbs[j]) >= 0.1 for every already-kept j. Discard redundant ones. Return kept indices in original order.
- safety_check(before: &BinaryMultivector, after: &BinaryMultivector) -> bool: ConformalPoint::from_lsh(total_popcount(before) as u16, 0, 0) and from_lsh(total_popcount(after) as u16, 0, 0). conformal_distance < safety_radius.
- update(diagnosis: &Diagnosis, evaluation: &Evaluation, feedback: f32): if diagnosis.stuck && feedback < 0.5 { novelty_threshold *= 0.9 }. else if !diagnosis.stuck && feedback > 0.8 { novelty_threshold *= 1.05 }. If evaluation.coverage > 1.2 && feedback > 0.8 { safety_radius *= 1.02 }. If evaluation.coverage < 0.8 || feedback < 0.3 { safety_radius *= 0.95 }.

Add #[cfg(test)] tests:
- observe: healthy bits become pos, alarmed bits become neg
- diagnose_first_run: empty history -> novelty=1.0, not stuck
- diagnose_detects_stuck: identical history -> novelty=0.0, stuck=true
- propose_finds_bridge: 3 candidates [identical to current, middle bridge, identical to desired], expect bridge_idx=1
- evaluate_approved: 3 identical results -> consensus=1.0, coverage=1.0, approved=true
- predict_interpolates: t=0 returns current, t=1 returns proposed
- consolidate_keeps_novel: 3 HBs [a, a, b] -> keep indices [0, 2]
- safety_check_rejects_large_warp: safety_radius=1.0, before empty, after all-ones -> false
- meta_update_lowers_threshold_when_stuck: stuck diagnosis, feedback 0.0 -> threshold decreases

Use crate::algebra::*, crate::types::*, crate::distance::pap_distance. Use alloc::vec::Vec. The crate is no_std outside tests.
