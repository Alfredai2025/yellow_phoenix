# B27 JOINT CALIBRATION — results sidecar (2026-10-20)

Registry: REGISTRY_CALIB_20261020.md (method/axes/guards/pre-registered verdicts).
Chain: ~/yp_ann/b27_calib_chain.sh (protocol b27-calib-v1) — log ~/yp_ann/logs/b27_calib_chain.log
Analysis: ~/yp_ann/b27_calib_analysis.py (JSON: logs/b27_calib_stage{1,2}.json)

## Stack under calibration (champion, v2 records)
96B 2-bit codes + v2 fused records (YP_YPT3=rq2_ypt5_dense_m_gorder.bin) + YP_BAND=1
(bound-adaptive band, YP_BAND_ANCHOR=110) + vskip on + YP_COUNT_HOPS=1, graph
yahoo_dense_m_r64_a105_gorder.ypfl, nq1000 reps2, gate rabitq_gate built fresh
prof-capable (feature `prof`, YP_PROF unset = zero-cost scaffolding) in
/tmp/yp_calib_target from the current tree (b27_replica_r1 commit 95604149,
YP_REPLICA default OFF — calibration ran the standard path).

## GUARD (engine-drift tripwire) — PASSED
Fresh binary, default path: pops=133173 edge_evals=3097184 pruned=0 vskip_blocks=5075,
recall reps [0.93656, 0.93656] — banked champion guard reproduced EXACTLY. No drift.
(banded guard: band_size p50=239 p95=312 p99=335, anchor line printed band_m=0.22.)

## Stage 1 — coordinate sweep (2 interleaved pairs per cell vs incumbent)
paired% = median(inc walk_p50 / cell walk_p50 − 1); + = cell faster. Floor 0.9316.

| cell (delta vs ef2048/bm0.22/cand500/vskip1) | recall | walk_p50 (us) | QPS M3 | verify p50 | band p50 | pops | evals | paired% | verdict |
|---|---|---|---|---|---|---|---|---|---|
| ef1024  | 0.8097 | 1198 | 835 | 52 | 205 | 57654  | 1376017 | +14.89 | FLOOR (recall) |
| ef1536  | 0.8975 | 1298 | 770 | 72 | 226 | 94002  | 2205843 |  +8.58 | FLOOR (recall) |
| ef3072  | 0.9669 | 1716 | 592 | 62 | 254 | 216090 | 4987628 | −18.28 | KILL-boring |
| bm015   | 0.9350 | 1412 | 708 | 60 | 189 | 133173 | 3097184 |  +1.63 | KILL-boring |
| bm030   | 0.9367 | 1621 | 630 | 75 | 309 | 133173 | 3097184 | −11.79 | KILL-boring |
| cand300 | 0.9365 | 1348 | 742 | 54 | 239 | 133173 | 3097184 |  +6.44 | PASS (2-pair) |
| cand700 | 0.9366 | 1361 | 735 | 62 | 239 | 133173 | 3097184 |  +2.55 | MARGINAL (2-pair) |
| vskip off | 0.9366 | 1356 | 738 | 50 | 239 | 133173 | 3097184 |  −3.54 | KILL-boring (vskip ON vindicated) |

band_m env verified live: anchor line + band p50 move with YP_BAND_M
(0.15→189, 0.22→239, 0.30→309). cand moves only the verify input size
(walk pops/evals bit-identical to champion). vskip off pays ~3.5% — vskip stays ON.

## Stage 2 — joint top-2 per axis (8 cells, 3 pairs each, sweeper ON)
ef {2048,3072} × band_m {0.22,0.15} × cand {300,700}. Sweeper volume check: sweep
row counts == pops counters (266,346 rows/run at ef2048; 498k-class at ef3072); no
cell wins on walk while paying evals — all ef2048 cells keep evals=3097184 exactly.

| cell | recall | walk_p50 (us) | QPS M3 | verify p50 | band p50 | pops | evals | paired% | verdict |
|---|---|---|---|---|---|---|---|---|---|
| cand300 | 0.9365 | 1414 | 707 | 53 | 239 | 133173 | 3097184 | +1.63 | KILL-boring |
| cand700 | 0.9366 | 1517 | 659 | 60 | 239 | 133173 | 3097184 | −5.67 | KILL-boring |
| bm015 | 0.9350 | 1420 | 704 | 39 | 189 | 133173 | 3097184 | +0.14 | KILL-boring |
| cand300+bm015 | 0.9350 | 1412 | 708 | 42 | 189 | 133173 | 3097184 | +0.71 | KILL-boring |
| cand700+bm015 | 0.9350 | 1437 | 696 | 44 | 189 | 133173 | 3097184 | +0.00 | KILL-boring |
| ef3072+cand300 | 0.9668 | 1602 | 624 | 73 | 254 | 216090 | 4987628 | −10.78 | KILL-boring |
| ef3072+cand700 | 0.9669 | 1598 | 626 | 57 | 254 | 216090 | 4987628 | −11.89 | KILL-boring |
| ef3072+cand300+bm015 | 0.9647 | 1633 | 612 | 67 | 197 | 216090 | 4987628 | −10.71 | KILL-boring |

NO joint interaction reaches +2%. The stage-1 cand300 "PASS" (+6.44% on 2 pairs)
DID NOT REPLICATE at the registry-required 3 pairs (+1.63%) — a machine-noise
excursion (per-pair deltas +3.7/+9.2%; session drift visible: champion paired-
reference walk_p50 spread 1303–1537us, ±16.5% around the 1422us median, n=42).

## Optimum vs incumbent
Found optimum = the incumbent itself: ef2048 / band_m 0.22 / cand 500 / vskip ON.
Cells beating the incumbent at stage-1 (2-pair) rigor: 2 (cand300, cand700).
Cells beating the incumbent at stage-2 (3-pair, sweeper-on) rigor: 0.
Confirmed optimum recall 0.93656, pops 133173, evals 3097184 — the banked champion.

## Pre-registered verdict: KILL-boring — the champion config was ALREADY OPTIMAL
Consistent with the pre-registered expectation ("joint optimum within ~5% of the
incumbent"). Calibration CLOSES: it certifies the incumbent; no retune shipped.
Loud honest statement: on the current stack, within the registry axes, there is no
statistically defensible speed left in the walk-parameter neighborhood — every
apparently-positive 2-pair cell flipped to ≤+1.7% or negative under 3-pair
confirmation.

## Silicon asterisk (MANDATORY)
All numbers M3 Pro single-core, SCOUT grade. Ambient machine was NOT quiet:
champion walk_p50 1422us median this session vs banked quiet baseline 751/772us
(~1.8x ambient inflation; counters/recall bit-identical, so this is machine state,
not engine change — prof scaffolding is zero-cost when YP_PROF unset, verified in
source). Absolute QPS ~700 M3 ≈ ~290 Xeon-equiv (M3/2.4) — NOT the official-board
number. Verdicts rest on paired deltas within cell blocks, valid under the noise.
