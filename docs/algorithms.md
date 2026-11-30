# Duplicate-Cluster Algorithms — Formal Spec (2026-10-01)

Two algorithms for duplicate-cluster construction and maintenance, designed
for the tie-aware retrieval system (see `tie_aware_scoring.md`).

- **Algorithm 1 — BDC** (Batch Duplicate-Cluster Construction): exists,
  implemented (`scripts/twin_graph.py`), validated 2026-10-01.
- **Algorithm 2 — IPCM** (Incremental Purity-preserving Cluster Maintenance):
  designed 2026-10-01, implemented + proven same day (`scripts/incremental_clusters.py`).

---

## Algorithm 1 — BDC: Batch Duplicate-Cluster Construction

**Input.** A corpus D of n records; per record two independent keys:
- `base_id(r)` — external identity with provenance stripped (e.g. arXiv `1501.12345v3 → 1501.12345`)
- `texthash(r)` — hash of normalized exact text (whitespace/case-folded)

**Output.** Cluster label `c(r) ∈ [0, k)` such that records are clustered
iff connected via shared keys (transitive closure of equality on either key).

**Procedure.**
```
1. for each key type t ∈ {base_id, texthash}:
     sort records by key_t (stable)
     for each maximal run of equal keys with members m1..mj, j ≥ 2:
         UNION(m1, m2), UNION(m1, m3), ..., UNION(m1, mj)
2. c(r) ← FIND(r) for all r; relabel to compact integers
3. emit cluster labels (+ audit: sizes, key-type that formed each union)
```
Union-find with path halving; union by size. **Complexity:** O(n log n)
(sort-dominated) + O(n α(n)) union-find. **One full pass, no index needed.**

**Correctness property.** Clustering = connected components of the graph
G = (D, E) where E = {(r,s): base_id(r)=base_id(s) ∨ texthash(r)=texthash(s)}.
The sort-run construction materializes exactly E's components.

**Validation status (2026-10-01).** Run on 5,646,335 records: 4,887,857
clusters; purity audit clean (311/311 sampled within-cluster text pairs
identical); adjudication of 139 retrieval misses → 0 foreign.

---

## Algorithm 2 — IPCM: Incremental Purity-preserving Cluster Maintenance

**Setting.** Existing clusters C over D (from BDC). Batches B arrive
streaming. Must absorb each batch without rebuilding C, keeping an
invariant, and emitting a reversible audit trail.

**Invariant (purity preservation).**
No merge may fuse two clusters both exceeding size threshold σ unless the
merging record's evidence to each cluster is *redundant* (same key implies
same cluster already). Rationale: large clusters are the risky bridges —
two genuinely different papers can sit one fuzzy step apart, and a careless
merge fuses them forever (a false accept in the metric). Small clusters are
safe: ≤ σ members can be re-verified cheaply.

**Procedure.**
```
on batch B:
1. KEY: for each d ∈ B compute base_id(d), texthash(d)
2. LOOKUP (sorted-array search over existing keys):
     matches_id(d)   = { cluster of any record sharing base_id(d) }
     matches_text(d) = { cluster of any record sharing texthash(d) }
3. DECIDE for each d:
     M = matches_id(d) ∪ matches_text(d)
     |M| = 0 → d opens a NEW cluster
     |M| = 1 → d ATTACHES to the sole cluster
     |M| ≥ 2 → MERGE CANDIDATE:
         let sizes = sorted cluster sizes
         if min(sizes) ≤ σ:
             fuse all clusters in M (union-find) + audit("merge", evidence)
         else:
             DEFER: attach d to the cluster with strongest evidence
             audit("deferred-merge", d, M)   ← never silently fuse big clusters
4. in-batch: repeat 2–3 among B's own members first (batch self-clustering)
5. UPDATES: a record d' replacing d (same rowid, changed text) is handled as
   remove(d) + absorb(d') — but with a follow rule: records that keyed on d
   (shared base_id, or whose texthash chain passed through d) are re-evaluated
   against d's old cluster before attachment (they follow d only if their own
   keys still bind them there). If d' lands in a different cluster than d, d's
   former cluster is flagged for a purity spot-check (audit "update-move").
   Update-case semantics adopted from Zhu et al., WWW 2012 Companion
   ("Clustering and Load Balancing Optimization for Redundant Content
   Removal") — who first laid out moved-document group-transfer rules for
   incremental duplicate clusters; IPCM adds the purity-preservation and
   audit guarantees their transitive scheme did not have.
6. COMMIT: append-only sidecar DELTA (new record → cluster, merges applied)
7. REPORT: |B| processed, attaches, new clusters, merges, deferred, update-moves
```

**Complexity.** O(|B| · (log n + α(n)) + |B| log |B|) — no dependence on
full-corpus rescans. **Audit log makes every merge reversible** and lets a
later verifier re-check purity: `verify(C): min within-cluster key-evidence ≥ τ`.

**Validation status (2026-10-01).** First run on the pending DB ingest (13,998
records — the batch grew from 10,019 as auto-ingest ran during the test,
itself a live demonstration of the freshness problem). Outcome: **13,998/13,998
exact cluster agreement with the full BDC rebuild; 0 deviations.**
Absorb profile: 13,808 new clusters, 168 attaches (new versions of known
base-ids — the update path exercised in vivo), 22 merges, 0 deferred.
(Exact agreement here covers the insert/update distribution of that ingest;
the deferred-merge path remains deliberately conservative and is exercised
by adversarial ingest patterns in the test suite.)
The validation loop caught and fixed three real
implementation bugs before this result: (1) missing in-batch self-clustering
step; (2) seeding from the hash-derived twin-graph partition instead of the
independent base+text partition (a spec violation — clusters must never come
from the hash); (3) new-cluster case omitting the intra-component union.

---

## Positioning against FOLD (Bore, Mishra, Adam, de Lara, Balmau — 2026)

FOLD is the closest published neighbor and must be cited. Read in full
2026-10-01 (arXiv:2606.03001).

| dimension | FOLD | ours |
|---|---|---|
| problem | **using** ANN to *detect* duplicates (dedup for LLM training corpora) | fixing retrieval *because of* duplicates (dedup-aware retrieval) |
| direction | retrieval serves dedup | dedup serves retrieval — **inverse problems** |
| tie pathology | score ties break HNSW *graph navigation*; fix = bitmap signatures (a representation) | code ties cap *exact-scan recall@1*; fix = accept-side metric + sidecar (an evaluation + data structure) |
| cluster structure | **none** — keep/discard per document; duplicates are discarded | clusters preserved; canonical member returned; nothing deleted |
| merge/purity | not applicable (no clusters, no merges) | **purity-preservation invariant + bridge guard is ours** |
| scale target | 30M docs, cloud VM | 5.65M docs, Apple Watch (358MB) |
| their evidence we cite | independent corroboration: "in dense near-duplicate regions, identical scores flatten the ranking signal" — the same tie pathology, observed in a different context | — |

**Claims we do NOT make** (FOLD and prior art own these): near-duplicate
detection itself (SimHash/MinHash/LSH — Manku et al. 2007 and successors),
bitmap tie-breaking (FOLD), corpus dedup rates (Common Crawl 40.66% — FOLD
Table 2).

**Claims that remain ours:** the recall-ceiling-is-bookkeeping result; the
duplicate-aware metric with the validation stack; the non-destructive
cluster sidecar at 8B/doc; the purity-preserving incremental maintenance
algorithm (FOLD has no merges to guard); the wrist-scale deployment.

*Possible future borrowing: FOLD's bitmap signatures could power the fuzzy
(near-text) cluster channel, replacing exact-texthash with Jaccard ≥ τ
matching. Orthogonal, credit cited.*
