#!/bin/bash
# B23 D2 — PAIRED GATES: D2 (rabitq1 graph + YPT1 48B tcoloc) vs the D1 champion
# (MID_GORDER: dense_m relabeled + 96B tcoloc), ef{1536,2048} cand500 nq200 reps2
# YP_BAND=1 tcoloc on, 3 same-session pairs. Machine noisy -> verdicts on paired
# deltas + deterministic counters (pops/recall/evals); walk_p50 = scout.
# Guards: recall >= 0.9343 vs gt; per-pop bytes reported from block counts.
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
L=~/yp_ann/logs
G=$L/b23_gates.log
D=~/yp_ann/data/step4
V=~/yp_ann/data/vibe
TGT=/tmp/yp_b23_target
BIN=$TGT/release/rabitq_gate

D2_ARGS="$D/rabitq_codes_m1.u8 $D/rabitq_sv_m1.f32 $D/rabitq_norm_m1.f32 $D/rabitq_P_m1.f32 $V/yahoo_dense_m_r64_a105_rabitq1.ypfl $V/yahoo-minilm_payload256.f32 $V/yahoo-minilm_gt100.npy 200"
D2_ENV="YP_TCOLOC=$D/rabitq1_ypt1_dense_m.bin"
MID_ARGS="$D/rq2_codes_gorder_dense_m.u8 $D/rabitq2_sv_gorder_dense_m.f32 $D/rabitq_norm_gorder_dense_m.f32 $D/rabitq_P_m1.f32 $V/yahoo_dense_m_r64_a105_gorder.ypfl $V/yahoo-minilm_payload256.f32 $V/yahoo-minilm_gt100.npy 200 $D/rabitq2_levels.f32 $D/rabitq2_rv_gorder_dense_m.f32"
MID_ENV="YP_TCOLOC=$D/rabitq2_ypt2_dense_m_gorder.bin"
BASE="YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1"

echo "=== B23 D2 PAIRED GATES START $(date) ===" > "$G"
df -h / >> "$G"
for f in $V/yahoo_dense_m_r64_a105_rabitq1.ypfl $D/rabitq1_ypt1_dense_m.bin \
         $V/yahoo_dense_m_r64_a105_gorder.ypfl $D/rabitq2_ypt2_dense_m_gorder.bin \
         $D/rq2_codes_gorder_dense_m.u8 $D/rabitq_codes_m1.u8 $BIN; do
  [ -s "$f" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing $f ===" >> "$G"; exit 1; }
done
echo "=== PRE-FLIGHT OK $(date) ===" >> "$G"
echo "--- note: D2 1-bit band uses THEORY rv=sqrt(1-sv^2), eps0=1.9 theory (loud) ---" >> "$G"

for pair in 1 2 3; do
  for ef in 2048 1536; do
    FP=$(ps -A -o %cpu,comm | grep fileproviderd | awk '{print $1}' | sort -rn | head -1); FP=${FP:-0}
    echo "--- B23 pair$pair ef$ef D2_1BIT $(date) fp=${FP}% ---" >> "$G"
    env $D2_ENV $BASE YP_EFS=$ef $BIN $D2_ARGS >> "$G" 2>&1 || { echo "=== PAIR$pair D2 HARD FAIL ===" >> "$G"; exit 1; }
    FP=$(ps -A -o %cpu,comm | grep fileproviderd | awk '{print $1}' | sort -rn | head -1); FP=${FP:-0}
    echo "--- B23 pair$pair ef$ef MID_GORDER $(date) fp=${FP}% ---" >> "$G"
    env $MID_ENV $BASE YP_EFS=$ef $BIN $MID_ARGS >> "$G" 2>&1 || { echo "=== PAIR$pair MID HARD FAIL ===" >> "$G"; exit 1; }
  done
done

echo "=== B23 D2 PAIRED GATES COMPLETE $(date) ===" >> "$G"
grep '\[gate\]' "$G" >> "$G.summary" 2>&1
touch $L/b23_gates_complete.marker
