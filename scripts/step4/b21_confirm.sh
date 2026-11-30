#!/bin/bash
# B21 DENSE-A confirmations: nq1000 gate (prod bin) + nq1000 sweeper CSV (prof bin).
# Machine NOISY (fileproviderd) — timings SCOUT; counters deterministic; volume law
# from within-run sweeper strata (b13 design).
set -u
D=~/yp_ann/data/step4
V=~/yp_ann/data/vibe
L=~/yp_ann/logs
GRAPH=$V/yahoo_dense_a_r64_a10.ypfl
TCOLOC=$D/rabitq2_ypt2_dense_a.bin
ARGS="$D/rabitq2_codes_m1.u8 $D/rabitq2_sv_m1.f32 $D/rabitq_norm_m1.f32 $D/rabitq_P_m1.f32 $GRAPH $V/yahoo-minilm_payload256.f32 $V/yahoo-minilm_gt100.npy"
BASE="YP_TCOLOC=$TCOLOC YP_BAND=1 YP_CAND=500 YP_COUNT_HOPS=1"

echo "=== B21 CONFIRM START $(date) ===" > $L/b21_confirm.log
echo "--- warmup nq200 ef2048 $(date) ---" >> $L/b21_confirm.log
env $BASE YP_EFS=2048 /tmp/yp_b17_target/release/rabitq_gate $ARGS 200 $D/rabitq2_levels.f32 $D/rabitq2_rv_m1.f32 >> $L/b21_confirm.log 2>&1
echo "--- nq1000 ef2048 rep1 $(date) ---" >> $L/b21_confirm.log
env $BASE YP_EFS=2048 /tmp/yp_b17_target/release/rabitq_gate $ARGS 1000 $D/rabitq2_levels.f32 $D/rabitq2_rv_m1.f32 >> $L/b21_confirm.log 2>&1 \
  && echo "=== B21 CONFIRM GATE1 OK $(date) ===" >> $L/b21_confirm.log || { echo "=== B21 CONFIRM GATE1 HARD FAIL ===" >> $L/b21_confirm.log; exit 1; }
echo "--- nq1000 ef2048 rep2 $(date) ---" >> $L/b21_confirm.log
env $BASE YP_EFS=2048 /tmp/yp_b17_target/release/rabitq_gate $ARGS 1000 $D/rabitq2_levels.f32 $D/rabitq2_rv_m1.f32 >> $L/b21_confirm.log 2>&1 \
  && echo "=== B21 CONFIRM GATE2 OK $(date) ===" >> $L/b21_confirm.log || { echo "=== B21 CONFIRM GATE2 HARD FAIL ===" >> $L/b21_confirm.log; exit 1; }
echo "--- sweeper nq1000 ef2048 $(date) ---" >> $L/b21_confirm.log
rm -f $L/b21_sweep_dense_a.csv
env $BASE YP_EFS=2048 YP_REPS=1 YP_PROF=1 YP_SWEEP_LOG=$L/b21_sweep_dense_a.csv \
  /tmp/yp_prof_target/release/rabitq_gate $ARGS 1000 $D/rabitq2_levels.f32 $D/rabitq2_rv_m1.f32 >> $L/b21_confirm.log 2>&1 \
  && echo "=== B21 CONFIRM SWEEP OK rows=$(wc -l < $L/b21_sweep_dense_a.csv 2>/dev/null) $(date) ===" >> $L/b21_confirm.log \
  || { echo "=== B21 CONFIRM SWEEP HARD FAIL ===" >> $L/b21_confirm.log; exit 1; }
echo "=== B21 CONFIRM COMPLETE $(date) ===" >> $L/b21_confirm.log
