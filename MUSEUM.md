
## OPQ+PQ Three-Tier Hybrid — 2026-08-03
Status: MUSEUM (preserved, not active)

Files:
- src/opq_pq_index.rs
- src/ffi_opq_pq.rs
- src/lib.rs (module declarations)
- yp_bridge.py (hybrid_search appended)

Why archived:
- 940µs Tier 1 vs 160µs BinaryHNSW (6x slower)
- 5µs cascade hits still king
- Memory compression is real (8x) but not needed at 13K-1M scale

When to revive:
- 10M+ papers where RAM pressure forces quantization
- Edge deployment with <1GB memory
- After wiring OPQ+PQ as a BinaryHNSW pre-filter (Option B)

Production engine: BinaryHNSW (src/binary_hnsw.rs)
