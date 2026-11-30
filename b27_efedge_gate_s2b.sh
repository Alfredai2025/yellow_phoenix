#!/bin/bash
# B27 EFEDGE STAGE 2b — CORRECTED top-2 after ranking-bug fix.
# v1 gate's stage-2 pick sorted ref/tgt ascending = picked the SLOWEST cells
# (1920, 1856). Corrected stage-1 ranking (tgt/ref, highest = fastest):
#   1560 x1.089 (+8.9%), 1600 x1.089 (+8.9%) — the true bar-edge cells.
# This stage: 3 interleaved pairs each vs ef2048, identical protocol to s2.
# Pre-registered before launch; NOT a new exploration branch.
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
L=~/yp_ann/logs
G=$L/b27_efedge_s2b.log
D=~/yp_ann/data/step4
V=~/yp_ann/data/vibe
BIN=/tmp/yp_efedge_target/release/rabitq_gate
V2=$D/rq2_ypt5_dense_m_gorder.bin

ARGS="$D/rq2_codes_gorder_dense_m.u8 $D/rabitq2_sv_gorder_dense_m.f32 $D/rabitq2_norm_gorder_dense_m.f32 $D/rabitq_P_m1.f32 $V/yahoo_dense_m_r64_a105_gorder.ypfl $V/yahoo-minilm_payload256.f32 $V/yahoo-minilm_gt100.npy 1000 $D/rabitq2_levels.f32 $D/rabitq2_rv_gorder_dense_m.f32"
BASEENV="YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1 YP_DUMP_RES=1 YP_YPT3=$V2"
CELLS="1600 1560"

echo "=== B27 EFEDGE STAGE 2b START $(date) ===" > "$G"
echo "=== protocol: efedge-s2b-v1 (CORRECTED top-2 x 3 interleaved pairs vs ef2048) ===" >> "$G"
echo "=== argv: $BIN $ARGS ===" >> "$G"
echo "=== cells: $CELLS ===" >> "$G"
echo "=== reason: s1 ranking bug (ref/tgt sort) picked slowest cells in s2; this is the registry-correct top-2 ===" >> "$G"
for f in $BIN \
         $D/rq2_codes_gorder_dense_m.u8 $D/rabitq2_sv_gorder_dense_m.f32 \
         $D/rabitq2_norm_gorder_dense_m.f32 $D/rabitq_P_m1.f32 \
         $V/yahoo_dense_m_r64_a105_gorder.ypfl $V/yahoo-minilm_payload256.f32 \
         $V/yahoo-minilm_gt100.npy $D/rabitq2_levels.f32 \
         $D/rabitq2_rv_gorder_dense_m.f32 $V2; do
  [ -s "$f" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing $f ===" >> "$G"; exit 1; }
done
echo "=== PRE-FLIGHT OK $(date) ===" >> "$G"

run_arm() { # cell pair tag ef
  local cell=$1 pair=$2 tag=$3 ef=$4
  local alog=/tmp/b27_efedge_arm_s2b_${cell}_${tag}_${pair}.log
  local sweep=/tmp/b27_efedge_sweep_s2b_${cell}_${tag}_${pair}.csv
  rm -f "$alog" "$sweep"
  local i
  for i in 1 2 3; do
    echo "--- EFEDGE s2b cell=$cell pair$pair $tag ef=$ef attempt$i $(date) ---" >> "$G"
    if env $BASEENV YP_EFS=$ef YP_SWEEP_LOG=$sweep $BIN $ARGS > "$alog" 2>&1; then
      local nf
      nf=$(grep -c "RESDUMP" "$alog")
      if [ "$nf" = "2000" ] && [ -s "$sweep" ]; then
        grep "RESDUMP" "$alog" | awk '{print $3,$4,$5}' > /tmp/b27_efedge_fnv_s2b_${cell}_${tag}_${pair}.txt
        echo "counters ef=$ef pair=$pair $tag: $(grep 'counters:' "$alog" | tail -1)" >> "$G"
        echo "result ef=$ef pair=$pair $tag: $(grep 'recall=' "$alog" | tail -1 | sed 's/ verify.*//')" >> "$G"
        echo "=== STAGE s2b $cell $tag $pair OK $(date) ===" >> "$G"
        return 0
      fi
      echo "=== STAGE s2b $cell $tag $pair FAILED attempt $i: RESDUMP=$nf sweep=$([ -s "$sweep" ] && echo ok || echo MISSING) ===" >> "$G"
      sleep 5; continue
    fi
    echo "=== STAGE s2b $cell $tag $pair FAILED attempt $i $(date) ===" >> "$G"; sleep 5
  done
  echo "=== STAGE s2b $cell $tag $pair HARD FAIL $(date) ===" >> "$G"
  return 1
}

for cell in $CELLS; do
  for pair in 1 2 3; do
    run_arm $cell $pair tgt $cell || exit 1
    run_arm $cell $pair ref 2048  || exit 1
  done
done
echo "--- S2B FNV bit-identity guard ---" >> "$G"
for cell in $CELLS; do
  ok=1
  for pair in 2 3; do
    cmp -s /tmp/b27_efedge_fnv_s2b_${cell}_tgt_1.txt /tmp/b27_efedge_fnv_s2b_${cell}_tgt_${pair}.txt \
      || { echo "GUARD S2B FNV ef=$cell pair1!=pair$pair MISMATCH" >> "$G"; ok=0; }
    cmp -s /tmp/b27_efedge_fnv_s2b_${cell}_ref_1.txt /tmp/b27_efedge_fnv_s2b_${cell}_ref_${pair}.txt \
      || { echo "GUARD S2B FNV ref cell=$cell pair mismatch at $pair" >> "$G"; ok=0; }
  done
  [ "$ok" = "1" ] && echo "GUARD S2B FNV cell=$cell BIT-IDENTICAL across pairs" >> "$G"
done
echo "=== B27 EFEDGE STAGE 2b COMPLETE $(date) ===" >> "$G"
python3 /Users/mac/yp_ann/b27_efedge_analysis.py final | tee -a "$G"
VERDICT=$(python3 /Users/mac/yp_ann/b27_efedge_analysis.py verdict | tail -1)
case "$VERDICT" in
  ADOPT*) EF=$(echo "$VERDICT" | awk '{print $2}')
          sed -i '' "s/^export YP_EFS=2048 /export YP_EFS=$EF /" /Users/mac/yp_ann/b27_moat_default_env.sh
          sed -i '' "s/^# Common gate env.*/# Common gate env (champion manifest, from b26\/b27 gates):\n# EFEDGE 2026-10-20: ef=$EF ADOPTED (verdict in b27_efedge_results.md)/" /Users/mac/yp_ann/b27_moat_default_env.sh
          echo "=== ENV UPDATED: YP_EFS=$EF ===" >> "$G";;
  NOADOPT*) echo "=== ENV UNCHANGED: ef2048 stands ===" >> "$G";;
  *) echo "=== VERDICT PARSE FAIL: $VERDICT ===" >> "$G"; exit 1;;
esac
echo "=== B27 EFEDGE S2B ALL COMPLETE $(date) ===" >> "$G"
