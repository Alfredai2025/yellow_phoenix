#!/bin/bash
# gf_b2_chain.sh — GLASSFOOT Stage B2 "beam-collapse" build (council ruling R3,
# COUNCIL_GLASSFOOT_20261021.md; execution rules REGISTRY_GLASSFOOT_20261021.md).
#
# QUESTION: does Heuristic2-style selection (glass M7 / hnswlib heuristic-2
# class, OWN CODE from the published keep rule — pq_vamana YP_GF_SELECT=h2,
# commit 3401b7a6) + ef_construction 400 (YP_L=400, SymphonyQG/NGT N6 class)
# + one extra core pass (YP_GF_PASSES=3) collapse the beam on the bq8 R32
# SIFT-1M recipe? Fairness (council seat 2, correction C2): report the FULL
# recall@10/ef curve; compare pops/evals AT PARITY RECALL (not fixed ef);
# min-ef holding @10>=0.90 = the "beam width" target metric.
#
# PRE-REGISTERED (ruling R3): WIN = pops at parity recall -20..40% (<= ~82/q
# at the 0.92@10 class) AND/OR evals -20..35% at parity recall, build <=3x.
# KILL = parity-recall pops not < 90 at ef<=1536 after the ladder -> build
# axis closes WITH NUMBERS (full table published, paper wording recommended).
# Reference (banked G2, ledger 21:1x): bq8 R32 L200 a1.05: ef1536 @10 0.9219,
# 103.0 pops/q, 2042.9 evals/q, walk 1164us (M3* SCOUT). Walk-side identity:
# gorder -> lightfoot k64 -> rabitq_gate ef-ladder, nq10000 reps2, native
# 128d 2-bit codes from data/step4/gf/, YP_GF_FLAT=1, po=0 (= G2 protocol);
# po=8+PFGRAPH=1 paired arm = config candidate only (D-stage candidate per
# ledger 22:0x). Predictions (DESIGN TARGET, anti-circle rule 3): h2 keeps
# MORE diverse edges (smoke: avg_deg 0.023 vs 0.017 @n=2000) -> recall@10 at
# low ef rises; L400 build 2x L200 time; h2/L200 cell: pops 85-100 @0.92,
# h2/L400: pops 70-90; h2+L400+p3: marginal extra. Surprise -> grep ledger.
#
# P27 kit: run_stage retries>=3 (build stages 2), markers skip, LOUD banners,
# pre-flight ls of REAL files vs args, nohup-detached, chain log w/ timestamps,
# no caffeinate. Protocol v1: gate logs argv+env; raw runs -> gf_b2_runs/;
# [gate] summaries -> gf_b2_gates.log. All timings SCOUT (M3, Xeon=M3/2.4).
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
REPO=/Users/mac/yellow_phoenix
G=/Users/mac/yp_ann/logs
M=$G/gf_b2_chain.log
RUNS=$G/gf_b2_runs
DS=$REPO/data/step4_sift
GF=$REPO/data/step4/gf
V=$REPO/data/vibe
TGT=/tmp/yp_gf_target
BIN=$TGT/release/rabitq_gate
mkdir -p "$RUNS"
# exported: gate_run + inline bash -c stage bodies run in subshells
export G M RUNS BIN P PAY GT LVL GF

PQN=$V/sift1m_native_pq32_32.u8
PQNJ=$V/sift1m_native_pq32_32.json
PAY=$V/sift1m_native_payload128.f32
GT=$V/sift1m_native_gt100.npy
P=$DS/sift1m_native_rabitq_P_m1.f32
LVL=$DS/sift1m_native_rabitq2_levels.f32
CODES_M1=$DS/sift1m_native_rabitq2_codes_m1.u8
SV_M1=$DS/sift1m_native_rabitq2_sv_m1.f32
RV_M1=$DS/sift1m_native_rabitq2_rv_m1.f32
NORM_M1=$DS/sift1m_native_rabitq_norm_m1.f32

VERIFY=$G/gf_b2_verify.log

run_stage() { local name=$1; shift; local tries=$1; shift
  [ -f "$G/gf_b2_stage_${name}.done" ] && { echo "=== STAGE $name SKIP (done marker) $(date) ===" >> "$M"; return 0; }
  local i
  for i in $(seq 1 "$tries"); do
    local out="$G/gf_b2_stage_${name}_try${i}.log"
    : > "$out"
    echo "=== STAGE $name attempt $i/$tries $(date) ===" >> "$M"
    if "$@" >> "$out" 2>&1; then
      cat "$out" >> "$M"
      cat "$out" >> "$VERIFY"
      rm -f "$out"
      echo "=== STAGE $name OK $(date) ===" >> "$M"
      touch "$G/gf_b2_stage_${name}.done"
      return 0
    fi
    cat "$out" >> "$M"
    rm -f "$out"
    echo "=== STAGE $name FAILED attempt $i $(date) — backoff 120s ===" >> "$M"
    sleep 120
  done
  echo "=== STAGE $name HARD FAIL $(date) — chain halts loud ===" >> "$M"
  return 1
}

echo "=== GF B2 BEAM-COLLAPSE CHAIN (RE)START $(date) ===" >> "$M"
echo "=== protocol: gf-b2-r3-v1 (council ruling R3; gate protocol b26-class1-gate-v1) ===" >> "$M"
echo "=== argv: $0 $* ===" >> "$M"
echo "=== pre-reg WIN: parity-recall pops -20..40% (<=~82 @0.92@10) AND/OR evals -20..35%; kill: pops not <90 @ef<=1536 -> close with numbers ===" >> "$M"
echo "=== reference banked G2 bq8 R32 L200: ef1536 @10 0.9219 / 103.0 pops / 2042.9 evals / 1164us (M3* SCOUT) ===" >> "$M"
echo "=== fairness C2: FULL recall@10/ef curve; parity-recall comparison; min-ef @10>=0.90 reported ===" >> "$M"
ps aux | grep -i fileproviderd | grep -v grep | awk '{print "=== fileproviderd cpu%:", $3, "==="}' >> "$M" 2>/dev/null || true
df -h / >> "$M" 2>&1

# ---- PRE-FLIGHT: verify the files that ACTUALLY exist on disk ----
for f in "$PQN" "$PQNJ" "$PAY" "$GT" "$P" "$LVL" "$CODES_M1" "$SV_M1" "$RV_M1" "$NORM_M1" \
         "$TGT/release/pq_vamana" "$TGT/release/rq2_gorder" "$TGT/release/b27_lightfoot_edges" "$BIN" \
         "$GF/gf_sift_bq8_r32_l200_codes.u8" "$GF/gf_sift_bq8_r32_l200_sv.f32" \
         "$GF/gf_sift_bq8_r32_l200_norm.f32" "$GF/gf_sift_bq8_r32_l200_rv.f32" \
         "$GF/gf_sift_bq8_r32_l200_gorder.ypfl" "$GF/gf_sift_bq8_r32_l200_k64.lfed"; do
  [ -s "$f" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing/empty $f ===" >> "$M"; exit 1; }
done
[ "$(stat -f%z "$PAY")" = "512000000" ] || { echo "=== PRE-FLIGHT HARD FAIL: payload size $(stat -f%z "$PAY") != 512000000 ===" >> "$M"; exit 1; }
AVAIL_GB=$(df -g / | awk 'NR==2{print $4}')
[ "$AVAIL_GB" -ge 55 ] || { echo "=== PRE-FLIGHT HARD FAIL: only ${AVAIL_GB}G avail (need >=55) ===" >> "$M"; exit 1; }
echo "=== PRE-FLIGHT OK avail=${AVAIL_GB}G $(date) ===" >> "$M"

check_verify() { local pat=$1; shift
  grep -q "$pat" "$VERIFY" 2>/dev/null && return 0
  for f in "$@"; do [ -s "$f" ] || { echo "=== CHECK FAIL: '$pat' absent AND artifact $f missing ===" >> "$M"; return 1; }; done
  echo "=== CHECK note: '$pat' not in fresh verify log (marker-skipped stage) — binary-internal assert + artifacts trusted ===" >> "$M"
  return 0
}

# gate_run <tag> <LFED> <CODES> <SV> <NR> <GRAPH> <RV> <ef> [extra env...]
# (all args explicit: runs inside run_stage's bash -c subshells)
gate_run() { local tag=$1 LFED=$2 CODES=$3 SV=$4 NR=$5 GRAPH=$6 RV=$7 ef=$8; shift 8
  local suff=$tag; [ $# -gt 0 ] && suff=${tag}_po8
  local RAW=$RUNS/${suff}_ef${ef}.log
  echo "--- GF B2 gate ${suff} ef${ef} $(date) ---" >> $G/gf_b2_gates.log
  env YP_LIGHTFOOT="$LFED" YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1 YP_GF_FLAT=1 YP_EFS=$ef "$@" \
    "$BIN" "$CODES" "$SV" "$NR" "$P" "$GRAPH" "$PAY" "$GT" 10000 "$LVL" "$RV" > "$RAW" 2>&1 || return 1
  grep '\[gate\]' "$RAW" >> $G/gf_b2_gates.log
}
export -f gate_run

# full per-config pipeline: build -> gorder -> rename -> lightfoot -> ef ladder
# $1=tag $2=R $3=L $4=extra build env (string)
do_config() {
  local tag=$1
  local R=$2
  local LL=$3
  local XENV=$4
  local GRAPH=$GF/gf_sift_${tag}.ypfl
  local GGRAPH=$GF/gf_sift_${tag}_gorder.ypfl
  local LFED=$GF/gf_sift_${tag}_k64.lfed
  local GOUT=$GF/gout_${tag}
  local CODES=$GF/gf_sift_${tag}_codes.u8
  local SV=$GF/gf_sift_${tag}_sv.f32
  local NR=$GF/gf_sift_${tag}_norm.f32
  local RV=$GF/gf_sift_${tag}_rv.f32
  local MAP=$GF/gf_sift_${tag}_map.u32

  run_stage ${tag}_build 2 env YP_GF_BUILDQ=8 YP_R=$R YP_L=$LL YP_ALPHA_MILLI=1050 YP_PRUNE_MODE=f32 $XENV \
    "$TGT/release/pq_vamana" "$PQN" "$PQNJ" "$PAY" "$GRAPH" || return 1
  [ -s "$GRAPH" ] || { echo "=== STAGE ${tag}_build HARD FAIL: $GRAPH missing/empty ===" >> "$M"; return 1; }
  ls -la "$GRAPH" >> "$M"

  run_stage ${tag}_gorder 2 bash -c "rm -rf '$GOUT' && '$TGT/release/rq2_gorder' '$GRAPH' '$CODES_M1' '$SV_M1' '$RV_M1' '$NORM_M1' '$GOUT'" || return 1
  check_verify "EDGE MULTISET INVARIANT PASS" "$GGRAPH" "$CODES" "$MAP" || { echo "=== STAGE ${tag}_gorder HARD FAIL ===" >> "$M"; return 1; }

  run_stage ${tag}_rename 2 bash -c "
    set -e
    [ -s '$GOUT/rq2_gorder_map.u32' ] && mv '$GOUT/rq2_gorder_map.u32' '$MAP'
    [ -s '$GOUT/rq2_codes_gorder.u8' ] && mv '$GOUT/rq2_codes_gorder.u8' '$CODES'
    [ -s '$GOUT/rabitq2_sv_gorder.f32' ] && mv '$GOUT/rabitq2_sv_gorder.f32' '$SV'
    [ -s '$GOUT/rabitq2_rv_gorder.f32' ] && mv '$GOUT/rabitq2_rv_gorder.f32' '$RV'
    [ -s '$GOUT/rabitq_norm_gorder.f32' ] && mv '$GOUT/rabitq_norm_gorder.f32' '$NR'
    g=\$(ls '$GOUT'/*_gorder.ypfl)
    mv \"\$g\" '$GGRAPH'
    rmdir '$GOUT'
    [ \"\$(stat -f%z '$CODES')\" = '32000000' ] || { echo 'codes size mismatch'; exit 1; }
    for f in '$SV' '$NR' '$RV' '$MAP'; do [ \"\$(stat -f%z \"\$f\")\" = '4000000' ] || { echo \"size mismatch \$f\"; exit 1; }; done
    ls -la '$GF'/gf_sift_${tag}* >> '$M'
  " || return 1

  run_stage ${tag}_lightfoot 2 "$TGT/release/b27_lightfoot_edges" "$GGRAPH" "$LFED" 64 || return 1
  check_verify "LIGHTFOOT BUILDER TRIPWIRE PASS" "$LFED" || { echo "=== STAGE ${tag}_lightfoot HARD FAIL ===" >> "$M"; return 1; }

  run_stage ${tag}_gates 2 bash -c "
    set -e
    for ef in 64 128 256 384 512 768 1024 1280 1536 2048; do
      gate_run ${tag} '$LFED' '$CODES' '$SV' '$NR' '$GGRAPH' '$RV' \$ef || exit 1
    done
  " || return 1

  # prefetch config candidate (council 22:0x): paired po=0 / po=8+PFGRAPH=1
  # x2 reps-pair at ef=512 (mid cell; walk-time basis), po=0 arm re-run for
  # pairing (identical env to ladder arm).
  run_stage ${tag}_po8 2 bash -c "
    set -e
    for pair in 1 2; do
      gate_run ${tag}po8p\$pair '$LFED' '$CODES' '$SV' '$NR' '$GGRAPH' '$RV' 512 || exit 1
      gate_run ${tag}po8p\$pair '$LFED' '$CODES' '$SV' '$NR' '$GGRAPH' '$RV' 512 YP_GF_PFPO=8 YP_GF_PFGRAPH=1 || exit 1
    done
  " || return 1
  return 0
}

# ---- STAGE scout: ef-width scout on the EXISTING G2 bq8 R32 graph (seat 2
# pre-registered (a), no build needed): per-pop vs ef tests whether per-pop
# cost is pool-width-driven. Publish this table even if builds fail.
run_stage scout 3 bash -c "
  set -e
  for ef in 64 128 256 512; do
    gate_run scout_bq8_r32_l200 '$GF/gf_sift_bq8_r32_l200_k64.lfed' '$GF/gf_sift_bq8_r32_l200_codes.u8' '$GF/gf_sift_bq8_r32_l200_sv.f32' \
      '$GF/gf_sift_bq8_r32_l200_norm.f32' '$GF/gf_sift_bq8_r32_l200_gorder.ypfl' \
      '$GF/gf_sift_bq8_r32_l200_rv.f32' \$ef || exit 1
  done
" || { echo "=== GF B2 CHAIN HALTED at scout $(date) ===" >> "$M"; exit 1; }

# ---- ladder (a): minimal change — bq8 R32 L200 + h2
do_config bq8_r32_l200_h2 32 200 "YP_GF_SELECT=h2" \
  || { echo "=== GF B2 CHAIN HALTED at bq8_r32_l200_h2 $(date) ===" >> "$M"; exit 1; }

# ---- ladder (b): ef_construction 400 class — bq8 R32 L400 + h2
do_config bq8_r32_l400_h2 32 400 "YP_GF_SELECT=h2" \
  || { echo "=== GF B2 CHAIN HALTED at bq8_r32_l400_h2 $(date) ===" >> "$M"; exit 1; }

# ---- ladder (c): bq8 R32 L400 + h2 + one extra core pass (YP_GF_PASSES=3;
# the knob EXISTS — implemented 3401b7a6 per council R3, loop-bound only,
# not a new mechanism)
do_config bq8_r32_l400_h2_p3 32 400 "YP_GF_SELECT=h2 YP_GF_PASSES=3" \
  || { echo "=== GF B2 CHAIN HALTED at bq8_r32_l400_h2_p3 $(date) ===" >> "$M"; exit 1; }

echo "=== GF B2 BEAM-COLLAPSE CHAIN COMPLETE $(date) ===" >> "$M"
grep -E 'counters:|recall@10' "$G/gf_b2_gates.log" 2>/dev/null | tail -80 >> "$M" || true
touch "$G/gf_b2_complete.marker"
