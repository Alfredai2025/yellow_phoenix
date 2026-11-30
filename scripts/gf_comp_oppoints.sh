#!/bin/bash
# gf_comp_oppoints.sh — direct operating-point gates at the interpolated min-ef cells.
# Predictions: c@1450 >=0.92 (interp 0.9202) ; s@1484 >=0.92 (interp 0.9200) ; s@1320 >=0.90 (interp 0.9000)
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
REPO=/Users/mac/yellow_phoenix
G=/Users/mac/yp_ann/logs
M=$G/gf_comp_oppoints.log
RUNS=$G/gf_comp_runs
DS=$REPO/data/step4_sift
GF=$REPO/data/step4/gf
V=$REPO/data/vibe
BIN=/tmp/yp_gf_target/release/rabitq_gate
P=$DS/sift1m_native_rabitq_P_m1.f32
PAY=$V/sift1m_native_payload128.f32
GT=$V/sift1m_native_gt100.npy
LVL=$DS/sift1m_native_rabitq2_levels.f32
C_LFED=$GF/gf_sift_bq8_r32_l400_h2_k64.lfed
C_COD=$GF/gf_sift_bq8_r32_l400_h2_codes.u8
C_SV=$GF/gf_sift_bq8_r32_l400_h2_sv.f32
C_NR=$GF/gf_sift_bq8_r32_l400_h2_norm.f32
C_GR=$GF/gf_sift_bq8_r32_l400_h2_gorder.ypfl
C_RV=$GF/gf_sift_bq8_r32_l400_h2_rv.f32
S_LFED=$GF/gf_sift_bq8_r32_l400_h2ssg_k64.lfed
S_COD=$GF/gf_sift_bq8_r32_l400_h2ssg_codes.u8
S_SV=$GF/gf_sift_bq8_r32_l400_h2ssg_sv.f32
S_NR=$GF/gf_sift_bq8_r32_l400_h2ssg_norm.f32
S_GR=$GF/gf_sift_bq8_r32_l400_h2ssg_gorder.ypfl
S_RV=$GF/gf_sift_bq8_r32_l400_h2ssg_rv.f32

gate_once() { local tag=$1 LFED=$2 CODES=$3 SV=$4 NR=$5 GRAPH=$6 RV=$7 ef=$8
  local RAW=$RUNS/${tag}_ef${ef}.log
  [ -f "$RAW" ] && return 0
  echo "--- GF COMP oppoint ${tag} ef${ef} $(date) ---" >> $G/gf_comp_gates.log
  env YP_LIGHTFOOT="$LFED" YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1 \
      YP_GF_FLAT=1 YP_EFS=$ef \
      "$BIN" "$CODES" "$SV" "$NR" "$P" "$GRAPH" "$PAY" "$GT" 10000 "$LVL" "$RV" > "$RAW" 2>&1 || return 1
  grep '\[gate\]' "$RAW" >> $G/gf_comp_gates.log
}

echo "=== GF COMP OP-POINTS START $(date) ===" >> "$M"
ps aux | grep -i fileproviderd | grep -v grep | awk '{print "=== fileproviderd cpu%:", $3, "==="}' >> "$M"
for p in 1 2; do
  gate_once cop${p} "$C_LFED" "$C_COD" "$C_SV" "$C_NR" "$C_GR" "$C_RV" 1450 || { echo "=== HARD FAIL cop$p ===" >> "$M"; exit 1; }
  gate_once sopA${p} "$S_LFED" "$S_COD" "$S_SV" "$S_NR" "$S_GR" "$S_RV" 1484 || { echo "=== HARD FAIL sopA$p ===" >> "$M"; exit 1; }
  gate_once sopB${p} "$S_LFED" "$S_COD" "$S_SV" "$S_NR" "$S_GR" "$S_RV" 1320 || { echo "=== HARD FAIL sopB$p ===" >> "$M"; exit 1; }
done
echo "=== GF COMP OP-POINTS COMPLETE $(date) ===" >> "$M"
