# Proof of Life — Entry 14
## Yellow Phoenix Phase 2 Complete: Adaptive Retrieval Engine
**Date:** 2026-08-10
**Git commit:** dc488c536d0c2bbb5e908c7b803e560b0ea0d8d6
**Author:** Kimi Code CLI (YP Agent)

### What Was Built
1. **Category-sharded BinaryHNSW** — 161 per-category indexes from 1.27M arXiv papers.
2. **Inline-node layout** — Flat arena replaces Vec<Vec<u32>> heap allocation. Zero pointer chasing.
3. **Query embedding cache** — LRU cache for MiniLM outputs. Repeat queries: 10 ms → 0.1 ms.
4. **Adaptive routing** — Centroid margin classifier routes confident queries to category shards (fast), uncertain queries to global 1M HNSW (complete).
5. **Global HNSW index** — 1,266,270 papers, tested at m=16/ef=200, m=32/ef=400, and m=24/ef=300.

### Measured Results (m=32/ef=400 configuration)
- Global recall@500 mean: **91.6%** vs Hamming brute-force
- Global recall@500 median: **94.4%**
- Final top-5 overlap with brute-force ground truth: **97.8%**
- Median end-to-end latency: **6.5 ms** (first query), **~4 ms** (cached)
- Index size: **434 MB**
- Build time: **14m 24s**

### What Was Learned
- Category sharding alone gives 62% recall — too low for production.
- Global HNSW at m=16 gives 86.6% recall at 4.0 ms — the sweet spot for speed.
- Global HNSW at m=32 gives 91.6% recall at 6.5 ms — the sweet spot for quality.
- Adaptive routing with threshold=0.10 sends 86% of queries to global HNSW, meaning the centroid classifier is conservative.
- The fast encoder tiers (Tabulated ITQ, PRTS, PLLH masks) were museum'd — they do not produce hashes compatible with MiniLM+ITQ.

### What Was Rejected
- Lucas/Fibonacci/Pell masks as distance functions — 50% overlap, not quasi-orthogonal.
- Bigram cheat-sheet candidate generation — 0% recall@100.
- Static ITQ as Tier 1 encoder — 18% R@1 vs MiniLM's 54.5%.
- Tabulated ITQ claiming bit-for-bit identity — 249-bit Hamming divergence proved false.

### Next Phase
Phase 3: [TO BE FILLED WHEN DECLARED]

### Verification
- `cargo test --release --lib binary_hnsw` → 13 passed
- `python scripts/benchmark_sharded_search.py` → N=100, no panics
- `python scripts/tune_adaptive_threshold.py` → threshold sweep validated

---
**This entry is immutable.** If numbers need clarification, add an errata note — never edit this hash-committed text.
