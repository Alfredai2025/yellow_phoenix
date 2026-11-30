# Crown -> VIBE entry (packaging lane, Step 2 GO 2026-11-27)
ONE dataset: yahoo-minilm-384-normalized (677,305 x 384 — crown's native corpus;
D and N are compile-time constants in the engine by design).

## The known-good lineage (NO rewrites — wrap as-is)
1. prep:  probes/crown_t/t1_prep.py  — raw embeddings -> rot_P, payload, 2-bit codes
   (codes2bit.u8), dec_norm2, est_meta, pq_codes, rotated queries. Receipt: logs_t1_prep.txt
2. build: src/bin/pq_vamana.rs — argv: <codes.u8> <meta.json> <payload.f32> <out.ypfl>
   Champion config (from logs_t1_build.txt): R=32 L=400 alpha=1.05 passes=2 seed 0x5deece
   -> graph_crown_t.ypfl, 4,287.5s on M3, edge_fnv 232f16ac03727ae1
3. query: crown binary (time kernel arm lineage) — X1/X2 prefetch walk over 2-bit codes.

## Session map
- S1 (this): recon + drafts (this dir). GAP FOUND: crown has no id-emitting query mode
  (modes print metrics only) -> S2 adds a minimal `query` mode (reads queries, writes
  top-k ids; walk untouched; control-arm check: reproduce recall vs gt100_1k exactly).
- S2: crown query mode + query-side rotation plumbing (exact transform from t1_prep.py)
  + fit.py end-to-end on the droplet.
- S3: dry-run under VIBE's run.py on the droplet (yahoo-minilm only, swap-backed).
- S4: PR (Marc's word; source goes public at that moment).

## config.yml plan (ONE build, query-only ef grid)
build: champion recipe, one config (R32/L400/a1.05/p2). query grid: ef {128,160,192,256}
-> recall/QPS curve with the two banked tracks (160, 256) inside it.

## S2 results (2026-11-27) — the basis discovery + the re-rank configuration
- DISCOVERY: engine "recall@100" is POOL-basis (|ef-pool ∩ gt100|/100; res bounded at ef).
  True ranked top-100 saturates ~0.81 (ef128..512 sweep: 0.795/0.801/0.804/0.808/0.811/0.812).
- ENTRY CONFIG = RERANK=1 query mode: exact f32 L2 re-rank of the ef-pool in RAW space
  (payload is unrotated; codes are rotated+standardized — metric-mixing bug caught by the
  pre-registered prediction, fixed). Re-ranked top-100 recall == pool containment EXACTLY:
  ef160 0.9160 / ef256 0.9689 (pre-registered, confirmed internal + external + x86).
- Gates: pops/evals bit-identical in all new modes, M3 AND droplet. Rerank QPS cost ~25-30%
  (scout, non-quiet). Droplet runs query mode (no rerank: payload+graph > 2GB RAM).

## Lineage correction (S4, caught by the fit e2e gate): the champion prep is TWO stages —
t1_prep.py THEN pq_fix.py (PQ pack rebuilt at ng=96/gd=4/lv=16, 96B rows = 12 u64 words;
fresh rng stream). t1_prep's own 32-group pack was superseded in place. fit_prep.py now
reproduces both stages. Receipt: logs_t1_build.txt "ng=96" + logs_pqfix.txt.

## Champion build invocation (recovered from source + logs_t1_build.txt config line, S4):
  YP_PRUNE_MODE=f32 YP_L=400 YP_ALPHA_MILLI=1050 YP_NBUILD=677305 YP_GF_NNDK=0 \
  pq_vamana <pq_codes.u8> <pq_meta.json> <payload.f32> <out.ypfl>
(defaults cover R=32 / passes=2 / seed 0x5DEECE / buildq=off / select=off.)
v2 arm ran on DEFAULTS (L=50/a1.2/d2/100k) — wrong-recipe build, caught by the
config-line check; its edge_fnv 33fe323d... is a different graph, discarded.
