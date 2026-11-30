#!/bin/bash
# B21-MID confirmations: nq1000 ef2048 x2 (prod bin) + nq1000 sweeper CSV (prof bin).
set -u
D=~/yp_ann/data/step4
V=~/yp_ann/data/vibe
L=~/yp_ann/logs
GRAPH=$V/yahoo_dense_m_r64_a105.ypfl
TCOLOC=$D/rabitq2_ypt2_dense_m.bin
ARGS="$D/rabitq2_codes_m1.u8 $D/rabitq2_sv_m1.f32 $D/rabitq_norm_m1.f32 $D/rabitq_P_m1.f32 $GRAPH $V/yahoo-minilm_payload256.f32 $V/yahoo-minilm_gt100.npy"
BASE="YP_TCOLOC=$TCOLOC YP_BAND=1 YP_CAND=500 YP_COUNT_HOPS=1"

echo "=== B21-MID CONFIRM START $(date) ===" > $L/b21_mid_confirm.log
for rep in 1 2; do
  echo "--- mid nq1000 ef2048 rep$rep $(date) ---" >> $L/b21_mid_confirm.log
  env $BASE YP_EFS=2048 /tmp/yp_b17_target/release/rabitq_gate $ARGS 1000 $D/rabitq2_levels.f32 $D/rabitq2_rv_m1.f32 >> $L/b21_mid_confirm.log 2>&1 \
    && echo "=== MID CONFIRM GATE$rep OK $(date) ===" >> $L/b21_mid_confirm.log \
    || { echo "=== MID CONFIRM GATE$rep HARD FAIL ===" >> $L/b21_mid_confirm.log; exit 1; }
done
rm -f $L/b21_sweep_dense_m.csv
echo "--- mid sweeper nq1000 ef2048 $(date) ---" >> $L/b21_mid_confirm.log
env $BASE YP_EFS=2048 YP_REPS=1 YP_PROF=1 YP_SWEEP_LOG=$L/b21_sweep_dense_m.csv \
  /tmp/yp_prof_target/release/rabitq_gate $ARGS 1000 $D/rabitq2_levels.f32 $D/rabitq2_rv_m1.f32 >> $L/b21_mid_confirm.log 2>&1 \
  && echo "=== MID CONFIRM SWEEP OK rows=$(wc -l < $L/b21_sweep_dense_m.csv 2>/dev/null) $(date) ===" >> $L/b21_mid_confirm.log \
  || { echo "=== MID CONFIRM SWEEP HARD FAIL ===" >> $L/b21_mid_confirm.log; exit 1; }
echo "=== B21-MID CONFIRM COMPLETE $(date) ===" >> $L/b21_mid_confirm.log
