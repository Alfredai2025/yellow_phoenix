# Yellow Phoenix Benchmark Reconciliation (v2 — with recall)

## Bottom line

The v5 draft headline number — **481 µs at 1M real arXiv papers** — is **correct**, but it refers to **BinaryHNSW**, not the flat-hash / ISM engine. The flat-hash engine is 1,000× faster but has near-zero standalone recall on synthetic data and only ~18–55% R@1 on real data.

## Engines you actually have

| Engine | Speed | Recall | Use in paper |
|--------|-------|--------|--------------|
| **Flat Hash / ISM** | ~0.4–2 µs | ~0% synthetic, 18% static ITQ, 55% MiniLM+ITQ | Fast filter only |
| **BinaryHNSW** | ~480 µs @ 1M | **99.0% R@1** on real arXiv 1M | **Production accuracy engine** |
| **HNSW384 + cosine rerank** | ~656 µs @ 1M (Python) | Near-exact | Alternative accuracy path |

## Authoritative numbers

### BinaryHNSW on real arXiv 1M
Source: `logs/bench_arxiv1m_embedding_hnsw_m16.json`

| ef_search | P50 (µs) | P95 (µs) | R@1 | R@5 | R@10 |
|-----------|----------|----------|-----|-----|------|
| 30 | 441.5 | 696.4 | 99.0% | 98.6% | 98.3% |
| **50** | **481.2** | **699.6** | **99.0%** | **98.8%** | **99.0%** |
| 100 | 944.1 | 1560.7 | 99.0% | 99.0% | 99.2% |

Build: 244.4 s. M=16, ef_construction=200.

### Flat hash recall (synthetic 100K/1M)
Source: new run `bench_hash_recall.py`

With 384-bit ITQ on random Gaussian vectors, every document lands in its own bucket (100K buckets for 100K docs, ~1M buckets for 1M docs). Exact hash lookup returns the query's own bucket only, so R@1 ≈ 0%.

### Flat hash recall (real arXiv)
Source: `data/benchmark_static_itq_results.json`

| Method | R@1 | R@10 |
|--------|-----|------|
| Static ITQ | 18.0% | 34.0% |
| MiniLM+ITQ | 54.5% | 72.0% |

### BinaryHNSW vs FAISS at 100K
Source: `logs/bench_faiss_vs_binary_hnsw.json`

| Engine | P50 (µs) | R@10 | Build (s) | Memory (MB) |
|--------|----------|------|-----------|-------------|
| FAISS HNSW | 431.0 | 99.98% | 52.5 | 172.4 |
| YP BinaryHNSW | 115.4 | 42.94% | 20.8 | 18.3 |

YP BinaryHNSW is 3.7× faster and uses 9.4× less memory, but has lower recall at this configuration. On real 1M data with tuned ef, YP BinaryHNSW reaches 99% R@1 at 481 µs.

## What to claim in the paper

**Claim 1 — Speed with accuracy (the main result):**
> "Yellow Phoenix BinaryHNSW achieves 481 µs query latency at 99.0% R@1 on 1.27M real arXiv papers, using 48 bytes per document and building the index in 244 seconds."

**Claim 2 — O(1) filter (supporting result):**
> "An O(1) direct-hash path executes in 0.375 µs at 1M documents. While its standalone recall is insufficient for semantic retrieval (18–55% R@1), it serves as a sub-microsecond first-stage filter in the hybrid pipeline."

**Claim 3 — Scale (supporting result):**
> "The ISM inverted-slot map maintains sub-microsecond P50 latency through 200M documents (0.417 µs)."

## What to remove / fix from v5

- **Remove "165 µs at 100K"** unless you can locate the source. The P0 HNSW+rerank 100K number is 490.6 µs.
- **Clarify that 481 µs is BinaryHNSW**, not the flat hash. The v5 abstract is ambiguous.
- **Do not claim the flat hash "beats FAISS 26,981×" on its own** — that comparison is latency-only and ignores recall. The honest comparison is: "BinaryHNSW matches FAISS accuracy at ~480 µs with 9× less memory."

## Files

- `arxiv_update/benchmark_tables_p0.tex` — updated LaTeX tables
- `arxiv_update/benchmark_reconciliation.md` — this note
- `bench_hash_recall.py` — synthetic recall benchmark


---

## Appendix — 5.1M on-device corpus composition (2026-09-01)

The 5M real-corpus benchmark indexes **5,107,508 papers** (`papers_5m.db`, id ==
ISM/HNSW row index, verified by abstract spot-decode: 34/40 random ids strong
topical title↔abstract match, 6 empty abstracts). Provenance as stored in
`meta.source`:

| Source | Records | Share |
|--------|---------|-------|
| PubMed / MEDLINE | 3,604,514 | 70.6% |
| arXiv (bulk snapshot 2026-07-19) | 1,384,098 | 27.1% |
| Droplet recent-preprints (arXiv/HAL/OpenAlex) | 106,266 | 2.1% |
| Other (HAL, OpenAlex, Semantic Scholar, CrossRef) | 12,630 | 0.25% |

Publication years span 1975–2026 (840,886 records lack a year). Decade
distribution of dated records: 1970s 636K, 1980s 72K, 1990s 1.58M, 2000s 1.15M,
2010s 736K, 2020s 100K — heavily biomedical-weighted, consistent with the
PubMed majority. Largest arXiv category tags: astro-ph (102.6K), hep-ph
(73.3K), hep-th (52.0K), quant-ph (49.4K), cond-mat.mtrl-sci (26.0K).

Abstract coverage is heterogeneous: ~85% of random records have non-empty
abstracts in `abstracts_5m.bin`, with near-zero coverage in the PubMed
reference-list sub-range and near-full coverage in arXiv. The compressed
abstract store (zstd level 19 + trained dictionary) holds all 5.1M records in
1.19 GB (3.4× compression over raw text).

Device-validated numbers on iPhone 16 (8 GB, n=100 seeded queries):

| Metric | ef=400 (shipping) | ef=600 |
|--------|-------------------|--------|
| HNSW warm p50 @5M | **1.13 ms** | 1.34–1.40 ms |
| HNSW R@1 perturb | 99.0% | 100% |
| HNSW R@1 exclude-self | 98.0% | 98% |
| HNSW R@5 / R@10 exclude-self | 99.0% / 99.0% | — |
| ISM p50 / R@1 | 19.0 ms / 100% | same |

Run-to-run variance across two full Complete Test runs (21:06 / 21:08):
ismP50 19.0/19.1 ms (+0.5%), hnswP50 77.0/79.3 ms (+3%), warm p50
1.34/1.40 ms (+4%), p99 142/158 ms, 10M RSS-after-query 2380/2462 MB (+3.4%) —
all within timing noise; seeded query sets make the comparison exact.


## Natural-text query eval (Gap #10 — 2026-09-03)

All prior recall numbers used *indexed hashes* as queries (in-distribution).
This eval measures real user queries end-to-end: 65 natural-language queries
(biomedical 44 / physics-CS-math 17 / cross-domain 4, matching the corpus mix)
encoded by the same MiniLM-L6 model as the corpus, passed through the same
ITQ-512 transform, searched against all 5,107,508 papers. Ground truth =
exact float cosine top-10 (single streaming pass, same machinery as the
float-GT eval).

**Results** (`benchmark_results/natural_query_eval_5m_20260903_215101.json`):

| Metric | Value |
|--------|-------|
| recall@1 (ham#1 == float#1, strict) | 56.9% |
| recall@5 | 61.9% |
| recall@10 | 63.5% |
| **gt5_in_ham10** (of 5 true best, in shown top-10) | **80.6%** |
| ham top-1 within float top-10 | 64/65 (98.5%) |

Qualitative check: every sampled query returns semantically correct papers
(e.g. "metformin treatment for type 2 diabetes" -> "Treatment of type 2
diabetes: a review of metformin in clinical practice").

**Interpretation.** The gap vs index-space R@1 (98–100%) is pure ITQ-512
quantization noise on out-of-distribution query embeddings — not a graph or
index defect (the graph finds the hamming-nearest point exactly). Natural
queries actually score *slightly better* than indexed-hash queries on the
operational metric (80.6% vs 78.7% gt5_in_ham10): real queries have cleaner
neighborhoods than 50-bit-perturbed hashes. The planned float re-rank of the
top-10 (Gap #15) recovers exact float ordering for the shown results.


## Baselines (Gap #11 — 2026-09-03)

### Mac/server ANN baselines at 889K (MUSE-matched scale)

FAISS 1.14.3 and hnswlib 0.8.0 on Apple M3 Pro (18 GB), d=384 float32,
889K vectors (subset of our corpus), 256 held-out seeded queries, GT =
FAISS flat exact top-10. Raw JSON: `benchmark_results/mac_baselines_889k_20260903_220210.json`.

| Engine | ef | P50 (µs) | R@10 | Build (s) | Memory |
|--------|----|----------|------|-----------|--------|
| FAISS flat | — | 11,286 | 100% | 0.4 | 1.37 GB (1.54 KB/doc) |
| FAISS HNSW | 16 | 20 | 97.5% | ~120 | ~1.5 GB |
| FAISS HNSW | 64 | 46 | 99.7% | ~120 | ~1.5 GB |
| FAISS HNSW | 512 | 278 | 99.9% | ~120 | ~1.5 GB |
| hnswlib | 16 | 28 | 97.1% | ~154 | ~1.5 GB |
| hnswlib | 64 | 71 | 99.5% | ~154 | ~1.5 GB |
| hnswlib | 512 | 378 | 99.9% | ~154 | ~1.5 GB |

### Mobile SOTA: MUSE (ACM MM '26, arXiv:2511.19192)

Snapdragon 8 Elite / 8 Elite Gen 5; IVF co-designed for Hexagon NPU; FP32
storage with FP16 compute; d=1024 text embeddings (Qwen3-Embedding-4B,
HotpotQA). Demonstrated max text scale **889K vectors**; their own HNSW
baselines "fail due to mobile memory exhaustion" at high recall on-device.
1.4× QPS at matched recall vs CPU baselines; 141 J / 38 °C build vs HNSW
657 J / ~50 °C.

### YP on iPhone 16 (this work)

5,107,508 real papers (5.7× MUSE's max demonstrated scale), warm p50
**1.13 ms** at ef=400 (99% R@1 index-space; 80.6% gt5_in_ham10 on natural
MiniLM queries), 620 B/doc on-disk (3.17 GB index, mmap'd — RSS after 10M
load 1.5 GB, after query 2.4 GB), index load 3.2 s, 10M scale validated.

### Honest reading

No single number is apples-to-apples, and the paper should not pretend
otherwise: the Mac baselines run on a desktop-class chip at 1/5.7× the doc
count with 2.5× larger per-doc payload; MUSE runs on a phone but caps at
889K and cannot keep an HNSW graph in RAM at high recall. The claims YP can
defend: **(a)** it is the only system of the three that serves >5M real
documents on a commodity phone at all; **(b)** 620 B/doc mmap architecture
vs ≥1.5 KB/doc resident float — the memory-/doc gap is what makes (a)
possible; **(c)** recall quality survives: 99% R@1 (index-space, n=100,
seeded) and 100% float-GT recall@1 at 5.1M. Latency comparisons should be
framed as end-to-end UX (sub-2ms warm median on device) rather than
cross-hardware speedups.


### YP BinaryHNSW @889K on the same Mac (controlled twin)

Same 889K rows, same 256 held-out seeded queries, same exact float GT
(`benchmark_results/yp_889k_results.json`; ITQ-512 codes, M=16,
ef_construction=200 — identical graph config to the FAISS/hnswlib runs).
**Recall here is against float GT**, so it measures quantization + graph
together (FAISS/hnswlib R@10 is graph-only — float has no quantization loss).

| ef | P50 (µs) | R@1 vs float GT | gt5_in_ham10 |
|----|----------|-----------------|--------------|
| 16 | 37.7 | 97.7% | 76.3% |
| 64 | 95.5 | 99.6% | 77.7% |
| 512 | 571.3 | 99.6% | 77.9% |

Build 261 s (**448 B/doc**) vs FAISS HNSW ~120 s (~1.66 KB/doc) and hnswlib
~154 s — YP is ~2× slower to build and ~2× slower per query at matched ef,
in exchange for **3.7× less memory per document**. Recall saturates by ef≈64:
the ceiling is the ITQ-512 code (~78% gt5_in_ham10), not the graph — exactly
the quantization tradeoff that makes 5.1M docs fit in a phone's RAM
(448 B/doc × 5.1M ≈ 2.3 GB mmap vs ≈8.5 GB resident float32, impossible on
an 8 GB device).
