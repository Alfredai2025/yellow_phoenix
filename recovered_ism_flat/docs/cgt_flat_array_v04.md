# CGT Flat Array v0.4 Analysis Spec

**Component:** `flat_array_v04`  
**Date:** 2026-07-21  
**Approved operator:** 033 (8×64 counting)  
**Rejected operators:** 014 (Hamming scorers), 030 (proxy operators)

## Design Invariants (Immutable)

1. **Sequential IDs:** Cell IDs are exactly `0..N-1`. The ID is the array index.
2. **Fixed hash length:** Every hash is exactly 32 bytes (`FLAT_HASH_LEN = 32`).
3. **O(1) query guarantee:** Query must remain constant-time regardless of `N`.
4. **No hash map:** No `HashMap`, `BTreeMap`, or any structure with `>O(1)` lookup.
5. **Checksum integrity:** Every load must verify CRC32 against the stored checksum.

## Current Baseline

Measured on 19 GB Mac, release build, 200M sequential PAPs:

```json
{
  "build_s": 11.84,
  "p50_us": 1.58,
  "p99_us": 3.75,
  "memory_gb": 6.4,
  "n_papers": 200000000
}
```

## Optimization Targets

| # | Conjecture | Expected Gain | Risk | Validation |
|---|------------|---------------|------|------------|
| 1 | Cache prefetch (`_mm_prefetch` / `__builtin_prefetch`) | Better P99 | Platform-specific unsafe | `perf stat -e cache-misses` |
| 2 | SIMD batch query (AVX2 256-bit loads) | Faster batch path | Unsafe, needs miri | Beat baseline P50 |
| 3 | ID elimination / hash-only file | 20% file-size reduction | Breaks non-sequential input | New `from_hash_only_file()` |
| 4 | Hash reordering by access frequency | Better cache hit rate | Breaks ID=index assumption | Permutation remap table |
| 5 | Checksum upgrade (geometric parity) | Single-bit correction | Memory/compute overhead | Stay <7GB, no query slowdown |
| 6 | Poisson-derived circuit-breaker threshold | Fewer false positives | Model assumptions | Monte Carlo + failure injection |
| 7 | Zero-copy mmap query | Eliminate 6.4GB RAM copy | Page-fault latency | P50 < 2µs |

## Operator Rules

- **Operator 033 (8×64 counting):** Approved for analyzing hash distribution uniformity.
- **Operator 014 (Hamming scorers):** REJECTED per AGENTS.md rule #5.
- **Operator 030 (proxy operators):** REJECTED per AGENTS.md. No invented math.

## Validation Protocol

1. Propose conjecture → write to `logs/cgt/conjectures/flat_array_YYYYMMDD_N.json`.
2. Obtain human approval (yes/no).
3. Implement variant in `src/flat_array_cgt.rs` behind feature flag `cgt-flat-array`.
4. Run benchmark: `python yp_flat.py --benchmark 200M`.
5. Compare against `logs/cgt/flat_array_baseline.json`.
6. Accept if P50 improves by >5%, build < 15s, memory < 7GB.
7. Reject if fails; log reason and move to `logs/cgt/museum/`.

## Forbidden (Auto-Reject)

- Any structure breaking O(1) query (trees, hash maps, skip lists).
- Any lossy compression risking checksum mismatch.
- Any design requiring re-embedding or re-hashing.
- Any operator outside the approved list (033).
