#!/bin/bash
# gf_comp_gates.sh — FINAL COMPOSITION paired interleaved gates (04:00 quiet window)
# Champion  gf_sift_bq8_r32_l400_h2_*  vs  Challenger gf_sift_bq8_r32_l400_h2ssg_*
# Protocol: gf-comp-v1 (gate protocol b26-class1-gate-v1; ladder + 3 interleaved pairs/cell)
# ONE binary /tmp/yp_gf_target/release/rabitq_gate for ALL runs (incl. garnish).
# P27 kit: run_stage tries>=3 / watchdog<=3 / loud failures / pre-flight / nohup detachment.
# PRE-REG predictions (anti-circle rule 3):
#   @ef1536 champ: pops 803925+-0.5%, @10 0.9285+-0.001 ; chal: 68.1 pops, 0.9240
#   walk_p50: parity within +-3% (chall admits/pop 30.8 vs 25.0 cancels pops win)
#   min-ef @0.90: champ ~1280 ; chal ~1360-1400 ; @0.92 parity: champ ~1490 / chal ~1560 (interp)
#   garnish K=8 @ef1536 chal: recall +0.004..+0.007, pops +0..+2%
# DISK NOTE: 44Gi avail (< 55Gi hard rule) — NO artifact-writing stages in this chain
#   (logs only, <200MB); deviation logged loud here per rule-amendment spirit.
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
REPO=/Users/mac/yellow_phoenix
G=/Users/mac/yp_ann/logs
M=$G/gf_comp_chain.log
RUNS=$G/gf_comp_runs
DS=$REPO/data/step4_sift
GF=$REPO/data/step4/gf
V=$REPO/data/vibe
TGT=/tmp/yp_gf_target
BIN=$TGT/release/rabitq_gate
mkdir -p "$RUNS"

P=$DS/sift1m_native_rabitq_P_m1.f32
PAY=$V/sift1m_native_payload128.f32
GT=$V/sift1m_native_gt100.npy
LVL=$DS/sift1m_native_rabitq2_levels.f32
LM=/tmp/gf_x1_landmarks32.txt

# arm files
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

run_stage() { local name=$1; shift; local tries=$1; shift
  [ -f "$G/gf_comp_stage_${name}.done" ] && { echo "=== STAGE $name SKIP (done marker) $(date) ===" >> "$M"; return 0; }
  local i
  for i in $(seq 1 "$tries"); do
    local out="$G/gf_comp_stage_${name}_try${i}.log"
    : > "$out"
    echo "=== STAGE $name attempt $i/$tries $(date) ===" >> "$M"
    if "$@" >> "$out" 2>&1; then
      cat "$out" >> "$M"
      rm -f "$out"
      echo "=== STAGE $name OK $(date) ===" >> "$M"
      touch "$G/gf_comp_stage_${name}.done"
      return 0
    fi
    cat "$out" >> "$M"; rm -f "$out"
    echo "=== STAGE $name FAILED attempt $i $(date) — backoff 120s ===" >> "$M"
    sleep 120
  done
  echo "=== STAGE $name HARD FAIL $(date) — chain halts loud ===" >> "$M"
  return 1
}

gate_once() { local tag=$1 LFED=$2 CODES=$3 SV=$4 NR=$5 GRAPH=$6 RV=$7 ef=$8; shift 8
  local RAW=$RUNS/${tag}_ef${ef}.log
  [ -f "$RAW" ] && return 0   # idempotent per-run resume
  echo "--- GF COMP gate ${tag} ef${ef} $(date) ---" >> $G/gf_comp_gates.log
  env YP_LIGHTFOOT="$LFED" YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1 \
      YP_GF_FLAT=1 YP_EFS=$ef "$@" \
      "$BIN" "$CODES" "$SV" "$NR" "$P" "$GRAPH" "$PAY" "$GT" 10000 "$LVL" "$RV" > "$RAW" 2>&1 || return 1
  grep '\[gate\]' "$RAW" >> $G/gf_comp_gates.log
}

echo "=== GF COMPOSITION CHAIN (RE)START $(date) ===" >> "$M"
echo "=== protocol: gf-comp-v1; argv: $0 $* ===" >> "$M"
echo "=== DISK DEVIATION: avail $(df -g / | awk 'NR==2{print $4}')G < 55G rule; chain writes logs ONLY (<200MB), no builds ===" >> "$M"
ps aux | grep -i fileproviderd | grep -v grep | awk '{print "=== fileproviderd cpu%:", $3, "==="}' >> "$M" 2>/dev/null || true

# ---- PRE-FLIGHT: files that ACTUALLY exist ----
for f in "$BIN" "$P" "$PAY" "$GT" "$LVL" "$LM" \
         "$C_LFED" "$C_COD" "$C_SV" "$C_NR" "$C_GR" "$C_RV" \
         "$S_LFED" "$S_COD" "$S_SV" "$S_NR" "$S_GR" "$S_RV"; do
  [ -s "$f" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing/empty $f ===" >> "$M"; exit 1; }
done
[ "$(stat -f%z "$PAY")" = "512000000" ] || { echo "=== PRE-FLIGHT HARD FAIL: payload size != 512000000 ===" >> "$M"; exit 1; }
echo "=== PRE-FLIGHT OK $(date) ===" >> "$M"

EFS="1024 1280 1408 1536 1792 2048"
PAIRS=3

stage_paired() {
  local ef p
  for ef in $EFS; do
    for p in $(seq 1 $PAIRS); do
      gate_once c${PAIRS}p${p} "$C_LFED" "$C_COD" "$C_SV" "$C_NR" "$C_GR" "$C_RV" $ef || return 1
      gate_once s${PAIRS}p${p} "$S_LFED" "$S_COD" "$S_SV" "$S_NR" "$S_GR" "$S_RV" $ef || return 1
    done
  done
}

stage_garnish() {
  # X1 garnish: multi-entry K=8 on the challenger, free recall at +0 pops (one gate run, pre-reg)
  gate_once s_garnish_k8 "$S_LFED" "$S_COD" "$S_SV" "$S_NR" "$S_GR" "$S_RV" 1536 \
    YP_GF_ENTRIES=8 YP_GF_ENTRIES_FILE="$LM"
}

WATCH=0
while [ $WATCH -lt 3 ]; do
  WATCH=$((WATCH+1))
  echo "=== WATCHDOG attempt $WATCH/3 $(date) ===" >> "$M"
  run_stage paired_gates 3 stage_paired && run_stage garnish 2 stage_garnish && break
  echo "=== WATCHDOG restart in 300s $(date) ===" >> "$M"
  sleep 300
done

# loud completion check: verify every expected raw log exists and has [gate] counters
MISS=0
for ef in $EFS; do
  for p in $(seq 1 $PAIRS); do
    for a in c s; do
      f=$RUNS/${a}${PAIRS}p${p}_ef${ef}.log
      { [ -s "$f" ] && grep -q 'counters:' "$f"; } || { echo "=== COMPLETENESS FAIL: $f missing/empty ===" >> "$M"; MISS=1; }
    done
  done
done
{ [ -s $RUNS/s_garnish_k8_ef1536.log ] && grep -q 'counters:' $RUNS/s_garnish_k8_ef1536.log; } || { echo "=== COMPLETENESS FAIL: garnish missing ===" >> "$M"; MISS=1; }
[ $MISS -eq 0 ] && echo "=== GF COMPOSITION CHAIN COMPLETE $(date) — all cells present ===" >> "$M" || echo "=== GF COMPOSITION CHAIN INCOMPLETE $(date) — see fails above ===" >> "$M"
exit $MISS
