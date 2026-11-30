#!/bin/bash
# gf_x1b_chain.sh — GLASSFOOT Stage X1 Arm 2: NSG ARCHITECTURE build+gate
# (execution rules REGISTRY_GLASSFOOT_20261021.md). Namespace gf_x1* (arm 2).
#
# QUESTION: does the glass/nsg.hpp ARCHITECTURE (MIT study, own-code
# reimplementation in pq_vamana YP_GF_NSG=1: NN-Descent kNNG seed ->
# candidate MERGE visited|out|kNNG -> h2 reverse links w/ cap -> BFS+graft
# connectivity repair) beat the B2 champion RECIPE (bq8 R32 L400 h2, same
# everything) at parity recall@10? Motivation: X0 autopsy (99.9% misses =
# never_seen / wrong basin) + github sweep (glass ef~40 is an architecture).
#
# PRE-REGISTERED (anti-circle rule 3, logged below before any build):
#  PREDICTION: parity-recall@10 pops -5..-20% vs champion (architecture is
#    the biggest unexplored delta; our walk chassis differs from glass, so
#    conservative). min-ef@0.90@10 1536 -> 1280 hoped, not required.
#  KEEP (mission pre-reg): parity-pops -15%+ (or recall@10 ef1536 +>=0.010
#    with pops <= champion).
#  KILL: parity-pops > -5% AND recall@10 ef1536 < champion +0.010 -> close
#    the NSG arm with numbers tonight.
#  Build-time cap: <=3x champion build (1524s) -> kill build leg if exceeded.
#
# CHAMPION REFERENCE (B2 banked): bq8 R32 L400 h2 ef1280 0.9006/64.8p/1625e |
# ef1536 0.9285/80.4p/2010e. X0 regate (this night, same session):
# pops=803925 recall@10=0.92849 @ef1536 bit-identical.
#
# P27 kit: run_stage retries (build>=2, gates>=2), markers skip, LOUD
# banners, pre-flight ls of REAL files vs args, nohup-detached, chain log
# w/ timestamps, no caffeinate. Protocol v1: gate logs argv+env; raw runs
# -> gf_x1b_runs/; [gate] summaries -> gf_x1b_gates.log. All timings SCOUT
# (M3, Xeon=M3/2.4); counters are noise-free. ONE live build: this chain
# must not run its build stage while any other chain builds (repo
# exclusivity; the Arm-1 gate ladder holds no build).
#
# DISK: re-checked at arm time; >=20GiB disclosed floor (Arm-1 header has
# the full 49GiB disclosure; this chain writes ~250MB of artifacts).
set -u
# P27 loud-death harness (same lesson as gf_x1_chain.sh: trap + loud log).
M=/Users/mac/yp_ann/logs/gf_x1b_chain.log
trap 'echo "=== GF X1B CHAIN TRAP EXIT/SIGNAL (exit=$?) $(date) ===" >> "$M"' EXIT TERM INT HUP
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
REPO=/Users/mac/yellow_phoenix
G=/Users/mac/yp_ann/logs
RUNS=$G/gf_x1b_runs
DS=$REPO/data/step4_sift
GF=$REPO/data/step4/gf
V=$REPO/data/vibe
TGT=/tmp/yp_gf_target
PV=$TGT/release/pq_vamana_x1nsg
GO=$TGT/release/rq2_gorder
LF=$TGT/release/b27_lightfoot_edges
BIN=$TGT/release/rabitq_gate_x1
mkdir -p "$RUNS"

P=$DS/sift1m_native_rabitq_P_m1.f32
LVL=$DS/sift1m_native_rabitq2_levels.f32
PAY=$V/sift1m_native_payload128.f32
GT=$V/sift1m_native_gt100.npy
PQN=$V/sift1m_native_pq32_32.u8
PQNJ=$V/sift1m_native_pq32_32.json
CODES_M1=$DS/sift1m_native_rabitq2_codes_m1.u8
SV_M1=$DS/sift1m_native_rabitq2_sv_m1.f32
RV_M1=$DS/sift1m_native_rabitq2_rv_m1.f32
NORM_M1=$DS/sift1m_native_rabitq_norm_m1.f32

TAG=bq8_r32_l400_h2_nsg
GRAPH=$GF/gf_sift_${TAG}.ypfl
GGRAPH=$GF/gf_sift_${TAG}_gorder.ypfl
LFED=$GF/gf_sift_${TAG}_k64.lfed
GOUT=$GF/gout_${TAG}
CODES=$GF/gf_sift_${TAG}_codes.u8
SV=$GF/gf_sift_${TAG}_sv.f32
NR=$GF/gf_sift_${TAG}_norm.f32
RV=$GF/gf_sift_${TAG}_rv.f32
MAP=$GF/gf_sift_${TAG}_map.u32

VERIFY=$G/gf_x1b_verify.log

run_stage() { local name=$1; shift; local tries=$1; shift
  [ -f "$G/gf_x1b_stage_${name}.done" ] && { echo "=== STAGE $name SKIP (done marker) $(date) ===" >> "$M"; return 0; }
  local i
  for i in $(seq 1 "$tries"); do
    local out="$G/gf_x1b_stage_${name}_try${i}.log"
    : > "$out"
    echo "=== STAGE $name attempt $i/$tries $(date) ===" >> "$M"
    if "$@" >> "$out" 2>&1; then
      cat "$out" >> "$M"
      cat "$out" >> "$VERIFY"
      rm -f "$out"
      echo "=== STAGE $name OK $(date) ===" >> "$M"
      touch "$G/gf_x1b_stage_${name}.done"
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

echo "=== GF X1B NSG-ARCH CHAIN (RE)START $(date) ===" >> "$M"
echo "=== protocol: gf-x1-arm2-v1 (gate protocol b26-class1-gate-v1) ===" >> "$M"
echo "=== argv: $0 $* ===" >> "$M"
echo "=== PRE-REG: KEEP parity-pops -15%+ OR recall@10ef1536 +0.010; KILL parity-pops >-5% AND recall +<0.010; PREDICTION parity-pops -5..-20% ===" >> "$M"
echo "=== reference champion bq8 R32 L400 h2 (B2/X0 banked): ef1280 0.9006/64.8p/1625e | ef1536 0.9285/80.4p/2010e ===" >> "$M"
ps aux | grep -i fileproviderd | grep -v grep | awk '{print "=== fileproviderd cpu%:", $3, "==="}' >> "$M" 2>/dev/null || true
df -h "$GF" >> "$M" 2>&1

# ---- PRE-FLIGHT: verify the files that ACTUALLY exist on disk ----
for f in "$PQN" "$PQNJ" "$PAY" "$GT" "$P" "$LVL" "$CODES_M1" "$SV_M1" "$RV_M1" "$NORM_M1" \
         "$PV" "$GO" "$LF" "$BIN" \
         "$GF/gf_sift_bq8_r32_l400_h2_gorder.ypfl"; do
  [ -s "$f" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing/empty $f ===" >> "$M"; exit 1; }
done
[ "$(stat -f%z "$PAY")" = "512000000" ] || { echo "=== PRE-FLIGHT HARD FAIL: payload size mismatch ===" >> "$M"; exit 1; }
AVAIL_GB=$(df -g "$GF" | awk 'NR==2{print $4}')
[ "$AVAIL_GB" -ge 20 ] || { echo "=== PRE-FLIGHT HARD FAIL: only ${AVAIL_GB}GiB avail (floor 20GiB, Arm-1 header disclosure) ===" >> "$M"; exit 1; }
echo "=== PRE-FLIGHT OK avail=${AVAIL_GB}GiB (~250MB footprint) $(date) ===" >> "$M"

check_verify() { local pat=$1; shift
  grep -q "$pat" "$VERIFY" 2>/dev/null && return 0
  for f in "$@"; do [ -s "$f" ] || { echo "=== CHECK FAIL: '$pat' absent AND artifact $f missing ===" >> "$M"; return 1; }; done
  echo "=== CHECK note: '$pat' not in fresh verify log (marker-skipped stage) ===" >> "$M"
  return 0
}

# gate_run <tag> <ef>
gate_run() { local tag=$1 ef=$2
  local RAW=$RUNS/${tag}_ef${ef}.log
  echo "--- GF X1B gate ${tag} ef${ef} $(date) ---" >> $G/gf_x1b_gates.log
  env YP_LIGHTFOOT="$LFED" YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1 YP_GF_FLAT=1 YP_EFS=$ef \
    "$BIN" "$CODES" "$SV" "$NR" "$P" "$GGRAPH" "$PAY" "$GT" 10000 "$LVL" "$RV" > "$RAW" 2>&1 || return 1
  grep '\[gate\]' "$RAW" >> $G/gf_x1b_gates.log
}
export -f gate_run
export G RUNS BIN P LVL PAY GT LFED CODES SV NR GGRAPH RV

# ---- STAGE nsg_build: bq8 R32 L400 h2 + NSG architecture ----
run_stage nsg_build 2 env YP_GF_BUILDQ=8 YP_R=32 YP_L=400 YP_ALPHA_MILLI=1050 YP_PRUNE_MODE=f32 \
  YP_GF_SELECT=h2 YP_GF_NSG=1 YP_GF_NNDK=32 YP_GF_NNDITERS=8 \
  "$PV" "$PQN" "$PQNJ" "$PAY" "$GRAPH" || { echo "=== GF X1B CHAIN HALTED at nsg_build $(date) ===" >> "$M"; exit 1; }
[ -s "$GRAPH" ] || { echo "=== STAGE nsg_build HARD FAIL: $GRAPH missing/empty ===" >> "$M"; exit 1; }
grep -q '"nsg":true' "$G/gf_x1b_verify.log" || { echo "=== STAGE nsg_build HARD FAIL: nsg!=true in build JSON ===" >> "$M"; exit 1; }
ls -la "$GRAPH" >> "$M"

run_stage nsg_gorder 2 bash -c "rm -rf '$GOUT' && '$GO' '$GRAPH' '$CODES_M1' '$SV_M1' '$RV_M1' '$NORM_M1' '$GOUT'" \
  || { echo "=== GF X1B CHAIN HALTED at nsg_gorder $(date) ===" >> "$M"; exit 1; }
check_verify "EDGE MULTISET INVARIANT PASS" "$GGRAPH" "$CODES" "$MAP" || { echo "=== STAGE nsg_gorder HARD FAIL ===" >> "$M"; exit 1; }

run_stage nsg_rename 2 bash -c "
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
  ls -la '$GF'/gf_sift_${TAG}* >> '$M'
" || { echo "=== GF X1B CHAIN HALTED at nsg_rename $(date) ===" >> "$M"; exit 1; }

run_stage nsg_lightfoot 2 "$LF" "$GGRAPH" "$LFED" 64 \
  || { echo "=== GF X1B CHAIN HALTED at nsg_lightfoot $(date) ===" >> "$M"; exit 1; }
check_verify "LIGHTFOOT BUILDER TRIPWIRE PASS" "$LFED" || { echo "=== STAGE nsg_lightfoot HARD FAIL ===" >> "$M"; exit 1; }

run_stage nsg_gates 2 bash -c "
  set -e
  for ef in 512 768 1024 1280 1536 2048; do
    gate_run ${TAG} \$ef || exit 1
  done
" || { echo "=== GF X1B CHAIN HALTED at nsg_gates $(date) ===" >> "$M"; exit 1; }

echo "=== GF X1B NSG-ARCH CHAIN COMPLETE $(date) ===" >> "$M"
grep -E 'recall@10|counters:' "$G/gf_x1b_gates.log" 2>/dev/null | tail -30 >> "$M" || true
touch "$G/gf_x1b_complete.marker"
