#!/bin/bash
# B22 TASK 2 — PAIRED GATES: ORIGINAL (f32build + ypt2) vs MID_GORDER (relabeled
# dense_m + dense_m_gorder tcoloc), ef2048/cand500/nq200/reps2/YP_BAND=1,
# 3 same-session pairs (ORIG pass immediately followed by MID pass).
# Precedent: B3 GOrder +~5% garnish; B21 pairing amendment. Machine noisy ->
# verdicts on paired deltas + deterministic counters (pops/recall), walk = scout.
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
L=~/yp_ann/logs
G=$L/b22_gates.log
D=~/yp_ann/data/step4
V=~/yp_ann/data/vibe
TGT=/tmp/yp_b17_target
BIN=$TGT/release/rabitq_gate

ORIG_ARGS="$D/rabitq2_codes_m1.u8 $D/rabitq2_sv_m1.f32 $D/rabitq_norm_m1.f32 $D/rabitq_P_m1.f32 $V/yahoo_pq96_vamana_r64l200_f32build.ypfl $V/yahoo-minilm_payload256.f32 $V/yahoo-minilm_gt100.npy 200 $D/rabitq2_levels.f32 $D/rabitq2_rv_m1.f32"
ORIG_ENV="YP_TCOLOC=$D/rabitq2_ypt2.bin"
MID_ARGS="$D/rq2_codes_gorder_dense_m.u8 $D/rabitq2_sv_gorder_dense_m.f32 $D/rabitq_norm_gorder_dense_m.f32 $D/rabitq_P_m1.f32 $V/yahoo_dense_m_r64_a105_gorder.ypfl $V/yahoo-minilm_payload256.f32 $V/yahoo-minilm_gt100.npy 200 $D/rabitq2_levels.f32 $D/rabitq2_rv_gorder_dense_m.f32"
MID_ENV="YP_TCOLOC=$D/rabitq2_ypt2_dense_m_gorder.bin"
BASE="YP_BAND=1 YP_EFS=2048 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1"

echo "=== B22 PAIRED GATES START $(date) ===" > "$G"
df -h / >> "$G"
for f in $V/yahoo_pq96_vamana_r64l200_f32build.ypfl $D/rabitq2_ypt2.bin \
         $V/yahoo_dense_m_r64_a105_gorder.ypfl $D/rabitq2_ypt2_dense_m_gorder.bin \
         $D/rq2_codes_gorder_dense_m.u8 $BIN; do
  [ -s "$f" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing $f ===" >> "$G"; exit 1; }
done
echo "=== PRE-FLIGHT OK $(date) ===" >> "$G"

for pair in 1 2 3; do
  FP=$(ps -A -o %cpu,comm | grep fileproviderd | awk '{print $1}' | sort -rn | head -1); FP=${FP:-0}
  echo "--- B22 pair$pair ORIG $(date) fp=${FP}% ---" >> "$G"
  env $ORIG_ENV $BASE $BIN $ORIG_ARGS >> "$G" 2>&1 || { echo "=== PAIR$pair ORIG HARD FAIL ===" >> "$G"; exit 1; }
  FP=$(ps -A -o %cpu,comm | grep fileproviderd | awk '{print $1}' | sort -rn | head -1); FP=${FP:-0}
  echo "--- B22 pair$pair MID_GORDER $(date) fp=${FP}% ---" >> "$G"
  env $MID_ENV $BASE $BIN $MID_ARGS >> "$G" 2>&1 || { echo "=== PAIR$pair MID HARD FAIL ===" >> "$G"; exit 1; }
done

echo "=== B22 PAIRED GATES COMPLETE $(date) ===" >> "$G"
grep '\[gate\]' "$G" >> "$G.summary" 2>&1
touch $L/b22_gates_complete.marker
