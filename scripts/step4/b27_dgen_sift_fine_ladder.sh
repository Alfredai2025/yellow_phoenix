#!/bin/bash
# SIFT bar-edge fine-ladder: ef 2048..3072 at 128 steps, 2 passes, nq10000
set -u
L=/Users/mac/yellow_phoenix/logs
M=$L/b27_dgen_sift_fine.log
DS=/Users/mac/yellow_phoenix/data/step4_sift
GGRAPH=/Users/mac/yellow_phoenix/data/vibe/sift1m_dense_r64_a105_gorder.ypfl
LF=/Users/mac/yellow_phoenix/data/vibe/sift1m_lightfoot_k64.lfed
PAY=/Users/mac/yellow_phoenix/data/vibe/sift1m_payload384.f32
GT=/Users/mac/yellow_phoenix/data/vibe/sift1m_gt100.npy
BIN=/tmp/yp_dgen_target/release/rabitq_gate
GATE_ARGS="$DS/rq2_codes_gorder_sift.u8 $DS/rabitq2_sv_gorder_sift.f32 $DS/rabitq_norm_gorder_sift.f32 $DS/rabitq_P_m1.f32 $GGRAPH $PAY $GT 10000 $DS/rabitq2_levels.f32 $DS/rabitq2_rv_gorder_sift.f32"
BASE_ENV="YP_LIGHTFOOT=$LF YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1"
echo "=== SIFT FINE LADDER START $(date) ===" >> "$M"
echo "GATE argv: $BIN $GATE_ARGS" >> "$M"
for pass in 1 2; do
  for ef in 2176 2304 2432 2560 2688 2816; do
    echo "--- FINE pass$pass ef$ef $(date) ---" >> "$M"
    env $BASE_ENV YP_EFS=$ef $BIN $GATE_ARGS >> "$M" 2>&1 || { echo "=== FINE HARD FAIL pass$pass ef$ef ===" >> "$M"; exit 1; }
  done
done
echo "=== SIFT FINE LADDER COMPLETE $(date) ===" >> "$M"
touch "$L/b27_dgen_sift_fine.done"
