# Yellow Phoenix — Engine Audit

Date: 2026-08-01

## Detailed engine audit with completion, build times, and speeds

Numbers come from actual logs where available; missing cells are marked —.

| # | Engine | Completion | Build Time | Query P50 | Query P99 | Recall | Status |
|---|--------|------------|------------|-----------|-----------|--------|--------|
| 1 | BinaryHNSW 512-bit (M=16) | 90% | 1M: ~445s, 10M: ~4294s | 1M: 0.16 ms, 10M: 0.09 ms | 1M: 2.38 ms, 10M: 0.29 ms | R@1 ~99% at 1M | Production |
| 2 | BinaryHNSW 384-bit (M=16) | 85% | 100K: 13.7s | 100K: 55 µs | — | R@1 60.5%, R@50 98.6% | Production-ready |
| 3 | HybridMesh384 | 90% | 1M: 692s, 100K: ~? | 1M: 0.20 ms, 100K: 0.18 ms | 1M: 1.40 ms | R@1 99.6% | Production fallback |
| 4 | HybridMesh 512-bit | 50% | — | — | — | — | Experimental |
| 5 | ShardedMesh | 40% | — | — | — | — | Experimental |
| 6 | Direct Hash Dict | 95% | Instant | 0.01 ms | 0.01 ms | 100% exact | Production exact cache |
| 7 | ISM v0.3 | 40% | 10M: ~10s (claimed) | 10M: 49 µs (claimed) | — | 100% exact | Source incomplete, not compiled |
| 8 | Flat Array v0.4 | 40% | 10M: ~6s (claimed) | 10M: 1.6 µs (claimed) | — | 100% exact | Source restored, not compiled |
| 9 | MmapShard | 35% | — | — | — | — | Not wired |
| 10 | HolographicCascade | 30% | 100K: 0.38s | 100K: 4.78 ms | 100K: 10.56 ms | R@1 95.5%, R@10 11.7% | Museum |
| 11 | PatternHologram | 25% | 100K: 0.66s | 100K: 33.76 ms | 100K: 72.57 ms | R@1 1.5%, R@10 0.55% | Museum |
| 12 | OpticalHologram | 30% | 100K: 1.09s | 100K: 244 ms (full) | 100K: 272 ms | R@1 61%, R@10 29.4% | Museum |
| 13 | CymaticsHologram | 30% | 100K: 1.51s | 100K: 16 µs | 100K: 23 µs | R@1 100%, R@10 10.2% | Museum |
| 14 | SpectralHologram | 60% | 100K: 1.11s | 100K: 4.05 ms | 100K: 4.16 ms | R@1 100%, R@10 100% | Worked, slower than HNSW |
| 15 | TensorSpectral | 35% | — | — | — | — | Audit-only |
| 16 | SpectralCoords | 35% | — | — | — | — | Compiled, not queried |
| 17 | CheatSheetCascade | 50% | — | — | — | — | Built, fallback only |
| 18 | AutoShardIndex | 30% | 100K: 12.4s, 1M: 662s | 100K: 0.31 ms, 1M: 33.4 ms | — | — | Import broken, not used |
| 19 | hnswlib Python | 25% | — | — | — | — | Import optional, not used |
| 20 | GeometricRerank | 20% | — | — | — | — | Not wired |
| 21 | MultiBaseCrystal | 30% | — | — | — | — | Experimental |
| 22 | DynamicMesh | 30% | — | — | — | — | Experimental |
| 23 | CollaborativeEngine | 25% | — | — | — | — | Experimental |
| 24 | LearnedRouter | 25% | — | — | — | — | Experimental |
| 25 | IntentClassifier | 25% | — | — | — | — | Experimental |
| 26 | DriftDetector | 25% | — | — | — | — | Monitoring only |

## What the numbers say

| What you need | Best engine | Numbers |
|---------------|-------------|---------|
| Fastest exact lookup | Direct Hash | 0.01 ms |
| Fastest claimed exact lookup | Flat Array | 1.6 µs (not wired) |
| Fast ANN at 10M | BinaryHNSW M=16 | 0.09 ms P50 |
| Best recall ANN | SpectralHologram | 100% R@10 at 100K, but 4 ms |
| Best recall + speed balance | HybridMesh384 | 99.6% R@1 at 1M, 0.20 ms |
| Fastest failed engine | CymaticsHologram | 16 µs, but only 10.2% R@10 |

## Bottom line

Only 4 engines have validated numbers worth trusting:

1. BinaryHNSW 512 M=16 — speed king at scale
2. HybridMesh384 — recall king
3. BinaryHNSW 384 — fast but lower R@1
4. Direct Hash — exact cache

The other 22 are either unbenchmarked, museum-archived, or broken.
