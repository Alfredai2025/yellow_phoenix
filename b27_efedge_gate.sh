#!/bin/bash
# B27 EFEDGE (part 1, REGISTRY_EFEDGE_20261020) — the bar-edge free speed.
# Finds exact ef where recall just clears the 0.90 board bar; adopt iff paired
# >= +5% vs same-session ef2048 AND recall >= 0.9000 in EVERY rep.
# Stage 1: ef {1560,1600,1664,1728,1792,1856,1920} x 2 interleaved pairs vs
#          same-session ef2048 incumbent arms (interleaved).
# Stage 2: top-2 eligible cells (recall>=0.9000) by paired QPS x 3 pairs.
# All runs: champion manifest argv, nq1000 reps2, YP_DUMP_RES=1, sweeper on,
# counters every run, per-query RESDUMP FNV bit-identity guard per ef.
# P27 kit: pre-flight ls of REAL files, per-run retries (3x, 5s), loud
# banners, argv+protocol logged, nohup detachment, log per stage.
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
L=~/yp_ann/logs
G1=$L/b27_efedge_s1.log
G2=$L/b27_efedge_s2.log
D=~/yp_ann/data/step4
V=~/yp_ann/data/vibe
BIN=/tmp/yp_efedge_target/release/rabitq_gate
V2=$D/rq2_ypt5_dense_m_gorder.bin

ARGS="$D/rq2_codes_gorder_dense_m.u8 $D/rabitq2_sv_gorder_dense_m.f32 $D/rabitq2_norm_gorder_dense_m.f32 $D/rabitq_P_m1.f32 $V/yahoo_dense_m_r64_a105_gorder.ypfl $V/yahoo-minilm_payload256.f32 $V/yahoo-minilm_gt100.npy 1000 $D/rabitq2_levels.f32 $D/rabitq2_rv_gorder_dense_m.f32"
BASEENV="YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1 YP_DUMP_RES=1 YP_YPT3=$V2"
source /Users/mac/yp_ann/b27_moat_default_env.sh  # canonical base env; YP_EFS overridden per arm
EFS1="1560 1600 1664 1728 1792 1856 1920"

echo "=== B27 EFEDGE STAGE 1 START $(date) ===" > "$G1"
echo "=== protocol: efedge-s1-v1 (7 ef cells x 2 interleaved pairs vs ef2048 incumbent) ===" >> "$G1"
echo "=== argv: $BIN $ARGS ===" >> "$G1"
echo "=== base env: $BASEENV (YP_EFS per arm) ===" >> "$G1"
echo "=== pre-registered prediction: bar-edge ef ~1728-1856, recall 0.900-0.915, paired +8..18% ===" >> "$G1"
df -h / >> "$G1"
for f in $BIN \
         $D/rq2_codes_gorder_dense_m.u8 $D/rabitq2_sv_gorder_dense_m.f32 \
         $D/rabitq2_norm_gorder_dense_m.f32 $D/rabitq_P_m1.f32 \
         $V/yahoo_dense_m_r64_a105_gorder.ypfl $V/yahoo-minilm_payload256.f32 \
         $V/yahoo-minilm_gt100.npy $D/rabitq2_levels.f32 \
         $D/rabitq2_rv_gorder_dense_m.f32 $V2; do
  [ -s "$f" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing $f ===" >> "$G1"; exit 1; }
done
echo "=== PRE-FLIGHT OK $(date) ===" >> "$G1"

run_arm() { # stage cell pair tag ef
  local stage=$1 cell=$2 pair=$3 tag=$4 ef=$5
  local G=$G1; [ "$stage" = "s2" ] && G=$G2
  local alog=/tmp/b27_efedge_arm_${stage}_${cell}_${tag}_${pair}.log
  local sweep=/tmp/b27_efedge_sweep_${stage}_${cell}_${tag}_${pair}.csv
  rm -f "$alog" "$sweep"
  local i
  for i in 1 2 3; do
    echo "--- EFEDGE $stage cell=$cell pair$pair $tag ef=$ef attempt$i $(date) ---" >> "$G"
    if env $BASEENV YP_EFS=$ef YP_SWEEP_LOG=$sweep $BIN $ARGS > "$alog" 2>&1; then
      local nf
      nf=$(grep -c "RESDUMP" "$alog")
      if [ "$nf" = "2000" ] && [ -s "$sweep" ]; then
        grep "RESDUMP" "$alog" | awk '{print $3,$4,$5}' > /tmp/b27_efedge_fnv_${stage}_${cell}_${tag}_${pair}.txt
        echo "counters ef=$ef pair=$pair $tag: $(grep 'counters:' "$alog" | tail -1)" >> "$G"
        echo "result ef=$ef pair=$pair $tag: $(grep 'recall=' "$alog" | tail -1 | sed 's/ verify.*//')" >> "$G"
        echo "=== STAGE $stage $cell $tag $pair OK $(date) ===" >> "$G"
        return 0
      fi
      echo "=== STAGE $stage $cell $tag $pair FAILED attempt $i: RESDUMP=$nf sweep=$([ -s "$sweep" ] && echo ok || echo MISSING) ===" >> "$G"
      sleep 5; continue
    fi
    echo "=== STAGE $stage $cell $tag $pair FAILED attempt $i $(date) ===" >> "$G"; sleep 5
  done
  echo "=== STAGE $stage $cell $tag $pair HARD FAIL $(date) ===" >> "$G"
  return 1
}

# ---- Stage 1 ----
for cell in $EFS1; do
  for pair in 1 2; do
    run_arm s1 $cell $pair tgt $cell || exit 1
    run_arm s1 $cell $pair ref 2048  || exit 1
  done
done

# ---- Stage 1 guard: per-ef FNV bit-identity across pairs ----
echo "--- S1 FNV bit-identity guard ---" >> "$G1"
for cell in $EFS1 2048; do
  f1=/tmp/b27_efedge_fnv_s1_${cell}_tgt_1.txt
  [ "$cell" = "2048" ] && f1=/tmp/b27_efedge_fnv_s1_1560_ref_1.txt
  ok=1
  case $cell in
    2048) for c in 1560 1600 1664 1728 1792 1856 1920; do
            cmp -s "$f1" /tmp/b27_efedge_fnv_s1_${c}_ref_1.txt || { echo "GUARD S1 FNV 2048 arm cell=$c pair1 MISMATCH vs cell=1560 pair1" >> "$G1"; ok=0; }
            cmp -s "$f1" /tmp/b27_efedge_fnv_s1_${c}_ref_2.txt || { echo "GUARD S1 FNV 2048 arm cell=$c pair2 MISMATCH vs cell=1560 pair1" >> "$G1"; ok=0; }
          done;;
    *)    cmp -s /tmp/b27_efedge_fnv_s1_${cell}_tgt_1.txt /tmp/b27_efedge_fnv_s1_${cell}_tgt_2.txt \
            || { echo "GUARD S1 FNV ef=$cell pair1!=pair2 MISMATCH" >> "$G1"; ok=0; };;
  esac
  [ "$ok" = "1" ] && echo "GUARD S1 FNV ef=$cell BIT-IDENTICAL across pairs" >> "$G1"
done
echo "=== B27 EFEDGE STAGE 1 COMPLETE $(date) ===" >> "$G1"

# ---- Analysis: pick stage-2 top-2 ----
S2CELLS=$(python3 /Users/mac/yp_ann/b27_efedge_analysis.py s1 | tee -a "$G1" | tail -1)
case "$S2CELLS" in
  "S2 "*) S2CELLS=${S2CELLS#S2 };;
  *) echo "=== S1 ANALYSIS HARD FAIL: $S2CELLS ===" | tee -a "$G1"; exit 1;;
esac
[ -z "$S2CELLS" ] && { echo "=== NO ELIGIBLE CELLS (all recall < 0.9000) — ef2048 stands ===" | tee -a "$G1"; exit 0; }

echo "=== B27 EFEDGE STAGE 2 START $(date) ===" > "$G2"
echo "=== protocol: efedge-s2-v1 (top-2 eligible cells x 3 interleaved pairs vs ef2048) ===" >> "$G2"
echo "=== argv: $BIN $ARGS ===" >> "$G2"
echo "=== cells: $S2CELLS ===" >> "$G2"
echo "=== PRE-FLIGHT OK (same inputs verified in S1) $(date) ===" >> "$G2"
for cell in $S2CELLS; do
  for pair in 1 2 3; do
    run_arm s2 $cell $pair tgt $cell || exit 1
    run_arm s2 $cell $pair ref 2048  || exit 1
  done
done
echo "--- S2 FNV bit-identity guard ---" >> "$G2"
for cell in $S2CELLS; do
  ok=1
  for pair in 2 3; do
    cmp -s /tmp/b27_efedge_fnv_s2_${cell}_tgt_1.txt /tmp/b27_efedge_fnv_s2_${cell}_tgt_${pair}.txt \
      || { echo "GUARD S2 FNV ef=$cell pair1!=pair$pair MISMATCH" >> "$G2"; ok=0; }
  done
  r1=/tmp/b27_efedge_fnv_s2_${cell}_ref_1.txt
  for pair in 1 2 3; do
    cmp -s "$r1" /tmp/b27_efedge_fnv_s2_${cell}_ref_${pair}.txt \
      || { echo "GUARD S2 FNV ref cell=$cell pair mismatch at $pair" >> "$G2"; ok=0; }
  done
  [ "$ok" = "1" ] && echo "GUARD S2 FNV cell=$cell BIT-IDENTICAL across pairs" >> "$G2"
done
echo "=== B27 EFEDGE STAGE 2 COMPLETE $(date) ===" >> "$G2"

# ---- Final verdict + results file ----
python3 /Users/mac/yp_ann/b27_efedge_analysis.py final | tee -a "$G2" || { echo "=== FINAL ANALYSIS HARD FAIL ===" >> "$G2"; exit 1; }
VERDICT=$(python3 /Users/mac/yp_ann/b27_efedge_analysis.py verdict | tail -1)
case "$VERDICT" in
  ADOPT*) EF=$(echo "$VERDICT" | awk '{print $2}')
          sed -i '' "s/^export YP_EFS=2048 /export YP_EFS=$EF /" /Users/mac/yp_ann/b27_moat_default_env.sh
          sed -i '' "s/^# Common gate env.*/# Common gate env (champion manifest, from b26\/b27 gates):\n# EFEDGE 2026-10-20: ef=$EF ADOPTED (verdict in b27_efedge_results.md)/" /Users/mac/yp_ann/b27_moat_default_env.sh
          echo "=== ENV UPDATED: YP_EFS=$EF ===" >> "$G2";;
  NOADOPT*) echo "=== ENV UNCHANGED: ef2048 stands ===" >> "$G2";;
  *) echo "=== VERDICT PARSE FAIL: $VERDICT ===" >> "$G2"; exit 1;;
esac
touch $L/b27_efedge.done
echo "=== B27 EFEDGE ALL COMPLETE $(date) ===" >> "$G2"
