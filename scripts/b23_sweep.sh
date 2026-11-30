#!/bin/bash
# B23 D2 — SWEEP (per-pop BYTES): prof-build per-pop CSV for D2 (YPT1 1536B
# blocks) vs MID_GORDER (YPT2 3072B), nq1000 ef2048 cand500 band=1 tcoloc on,
# same-session adjacent. fetched_bytes per pop = the pre-registered volume
# metric (3KB -> 1.5KB per single-block pop = the halving thesis).
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
L=~/yp_ann/logs
S=$L/b23_sweep.log
D=~/yp_ann/data/step4
V=~/yp_ann/data/vibe
PBIN=/tmp/yp_b23_prof/release/rabitq_gate

D2_ARGS="$D/rabitq_codes_m1.u8 $D/rabitq_sv_m1.f32 $D/rabitq_norm_m1.f32 $D/rabitq_P_m1.f32 $V/yahoo_dense_m_r64_a105_rabitq1.ypfl $V/yahoo-minilm_payload256.f32 $V/yahoo-minilm_gt100.npy 1000"
MID_ARGS="$D/rq2_codes_gorder_dense_m.u8 $D/rabitq2_sv_gorder_dense_m.f32 $D/rabitq_norm_gorder_dense_m.f32 $D/rabitq_P_m1.f32 $V/yahoo_dense_m_r64_a105_gorder.ypfl $V/yahoo-minilm_payload256.f32 $V/yahoo-minilm_gt100.npy 1000 $D/rabitq2_levels.f32 $D/rabitq2_rv_gorder_dense_m.f32"
BASE="YP_BAND=1 YP_EFS=2048 YP_CAND=500 YP_REPS=1 YP_COUNT_HOPS=1 YP_PROF=1"

echo "=== B23 D2 SWEEP START $(date) ===" > "$S"
rm -f $L/b23_sweep_{d2,mid}.csv
echo "--- D2_1BIT sweep $(date) ---" >> "$S"
env YP_TCOLOC=$D/rabitq1_ypt1_dense_m.bin YP_SWEEP_LOG=$L/b23_sweep_d2.csv $BASE $PBIN $D2_ARGS >> "$S" 2>&1 || { echo "=== D2 SWEEP HARD FAIL ===" >> "$S"; exit 1; }
echo "--- MID_GORDER sweep $(date) ---" >> "$S"
env YP_TCOLOC=$D/rabitq2_ypt2_dense_m_gorder.bin YP_SWEEP_LOG=$L/b23_sweep_mid.csv $BASE $PBIN $MID_ARGS >> "$S" 2>&1 || { echo "=== MID SWEEP HARD FAIL ===" >> "$S"; exit 1; }
echo "=== B23 D2 SWEEP COMPLETE $(date) ===" >> "$S"
touch $L/b23_sweep_complete.marker
