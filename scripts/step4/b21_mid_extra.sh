#!/bin/bash
# B21-MID supplementary: ef2560 on mid graph + SAME-SESSION original-graph (non-gorder
# f32build, ypt2 tcoloc) ef2048 pairing reference. Machine noise: timings SCOUT,
# readout on within-session pairing + deterministic counters.
set -u
D=~/yp_ann/data/step4
V=~/yp_ann/data/vibe
L=~/yp_ann/logs
MIDGRAPH=$V/yahoo_dense_m_r64_a105.ypfl
ORIGGRAPH=$V/yahoo_pq96_vamana_r64l200_f32build.ypfl
ARGS_TAIL="$V/yahoo-minilm_payload256.f32 $V/yahoo-minilm_gt100.npy 200 $D/rabitq2_levels.f32 $D/rabitq2_rv_m1.f32"
CODES="$D/rabitq2_codes_m1.u8 $D/rabitq2_sv_m1.f32 $D/rabitq_norm_m1.f32 $D/rabitq_P_m1.f32"
BIN=/tmp/yp_b17_target/release/rabitq_gate
LOG=$L/b21_mid_extra.log

echo "=== B21-MID EXTRA START $(date) ===" > "$LOG"
# warmup both graphs (page-in)
env YP_TCOLOC=$D/rabitq2_ypt2_dense_m.bin YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_EFS=2048 \
  $BIN $CODES $MIDGRAPH $ARGS_TAIL >> "$LOG" 2>&1
env YP_TCOLOC=$D/rabitq2_ypt2.bin YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_EFS=2048 \
  $BIN $CODES $ORIGGRAPH $ARGS_TAIL >> "$LOG" 2>&1

for pass in 1 2; do
  echo "--- extra pass$pass ORIG ef2048 $(date) ---" >> "$LOG"
  env YP_TCOLOC=$D/rabitq2_ypt2.bin YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_EFS=2048 \
    $BIN $CODES $ORIGGRAPH $ARGS_TAIL >> "$LOG" 2>&1 || { echo "=== EXTRA HARD FAIL orig pass$pass ===" >> "$LOG"; exit 1; }
  echo "--- extra pass$pass MID ef2048 $(date) ---" >> "$LOG"
  env YP_TCOLOC=$D/rabitq2_ypt2_dense_m.bin YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_EFS=2048 \
    $BIN $CODES $MIDGRAPH $ARGS_TAIL >> "$LOG" 2>&1 || { echo "=== EXTRA HARD FAIL mid2048 pass$pass ===" >> "$LOG"; exit 1; }
  echo "--- extra pass$pass MID ef2560 $(date) ---" >> "$LOG"
  env YP_TCOLOC=$D/rabitq2_ypt2_dense_m.bin YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_EFS=2560 \
    $BIN $CODES $MIDGRAPH $ARGS_TAIL >> "$LOG" 2>&1 || { echo "=== EXTRA HARD FAIL mid2560 pass$pass ===" >> "$LOG"; exit 1; }
done
echo "=== B21-MID EXTRA COMPLETE $(date) ===" >> "$LOG"
