#!/bin/bash
# gf_x1_chain.sh — GLASSFOOT Stage X1 Arm 1: MULTI-ENTRY basin routing
# (I9; execution rules REGISTRY_GLASSFOOT_20261021.md). Namespace gf_x1*.
#
# QUESTION (autopsy-motivated): X0 autopsy found 7101/7151 misses =
# 'never_seen' — the beam never enters the target's BASIN. Does seeding the
# layer-0 walk with K entries (ep + K-1 offline k-means-medoid landmarks,
# gf_landmarks.rs -> /tmp/gf_x1_landmarks32.txt, graph-local indices) cut
# pops at parity recall@10? CHEAP variant: ep's top-(K-1) neighbor ring
# (YP_GF_ENTRIES=K, no file). This is ONE walk with K seeded basins — NOT
# the 2026-10-16 YP_SEEDS merged-walks scout.
#
# PRE-REGISTERED (anti-circle rule 3, logged below before any gate):
#  PREDICTION: ef1536 K=16/32 recall@10 +0.005..+0.015 vs champion 0.9285;
#    parity-recall pops 0..-12% (evals/admission economics dominate;
#    below -10% NOT expected).
#  WIN (mission pre-reg i): parity-recall@10 pops -10..30%.
#  KILL (mission pre-reg ii, b6-replay): pure recall-shifter signature
#    (recall up at pops up/equal, no parity-pops gain) -> KILL like b6.
#  b6 precedent (STEP4_STATUS block 6): multi-entry was recall-shifter at
#    the old graph; the entry-points paper claims 1.2-2.3x — this gate
#    retests on the beam-width basis at THIS graph (council C2).
#
# CHAMPION REFERENCE (B2 banked, ledger 01:2x/01:3x): bq8 R32 L400 h2,
# ef1280: @10 0.9006 / 64.8 pops / 1625 evals | ef1536: @10 0.9285 /
# 80.4 pops / 2010 evals. OFF-guard (this chain): pops==803925 AND
# recall@10==0.9285 (bit-identical, X0-regate basis).
#
# P27 kit: run_stage retries, markers skip, LOUD banners, pre-flight ls of
# REAL files vs args, nohup-detached, chain log w/ timestamps, no
# caffeinate. Protocol v1: gate logs argv+env (YP_GF_ENTRIES now in the env
# dump); raw runs -> gf_x1_runs/; [gate] summaries -> gf_x1_gates.log.
# All timings SCOUT (M3, Xeon=M3/2.4); counters are noise-free.
#
# DISK DISCLOSURE (2026-10-22 02:5x): Data volume avail = 49GiB (52.6GB) at
# arm time — BELOW the X0 conservative threshold (52GiB) because other
# overnight sessions consumed disk since X0's arm. This chain's total write
# footprint is <100MB (gate logs only; landmarks file already written to
# /tmp). A hard floor of 20GiB is enforced instead (intent of the rule:
# never die silently mid-chain on a big BUILD; there is no build here).
# Arm 2 (NSG build, ~200MB artifact) re-checks disk at its own arm time.
set -u
# P27 loud-death harness: any signal or unexpected exit leaves a trace in
# the chain log (the 2026-10-22 02:55 silent-death lesson: the first gf_x1
# arm died between stages with NO record; cause never identified).
M=/Users/mac/yp_ann/logs/gf_x1_chain.log
trap 'echo "=== GF X1 CHAIN TRAP EXIT/SIGNAL (exit=$?) $(date) ===" >> "$M"' EXIT TERM INT HUP
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
REPO=/Users/mac/yellow_phoenix
G=/Users/mac/yp_ann/logs
RUNS=$G/gf_x1_runs
DS=$REPO/data/step4_sift
GF=$REPO/data/step4/gf
V=$REPO/data/vibe
TGT=/tmp/yp_gf_target
BIN=$TGT/release/rabitq_gate_x1
LM=/tmp/gf_x1_landmarks32.txt
mkdir -p "$RUNS"

P=$DS/sift1m_native_rabitq_P_m1.f32
LVL=$DS/sift1m_native_rabitq2_levels.f32
PAY=$V/sift1m_native_payload128.f32
GT=$V/sift1m_native_gt100.npy
LFED=$GF/gf_sift_bq8_r32_l400_h2_k64.lfed
CODES=$GF/gf_sift_bq8_r32_l400_h2_codes.u8
SV=$GF/gf_sift_bq8_r32_l400_h2_sv.f32
NR=$GF/gf_sift_bq8_r32_l400_h2_norm.f32
GRAPH=$GF/gf_sift_bq8_r32_l400_h2_gorder.ypfl
RV=$GF/gf_sift_bq8_r32_l400_h2_rv.f32

VERIFY=$G/gf_x1_verify.log

run_stage() { local name=$1; shift; local tries=$1; shift
  [ -f "$G/gf_x1_stage_${name}.done" ] && { echo "=== STAGE $name SKIP (done marker) $(date) ===" >> "$M"; return 0; }
  local i
  for i in $(seq 1 "$tries"); do
    local out="$G/gf_x1_stage_${name}_try${i}.log"
    : > "$out"
    echo "=== STAGE $name attempt $i/$tries $(date) ===" >> "$M"
    if "$@" >> "$out" 2>&1; then
      cat "$out" >> "$M"
      cat "$out" >> "$VERIFY"
      rm -f "$out"
      echo "=== STAGE $name OK $(date) ===" >> "$M"
      touch "$G/gf_x1_stage_${name}.done"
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

echo "=== GF X1 MULTI-ENTRY CHAIN (RE)START $(date) ===" >> "$M"
echo "=== protocol: gf-x1-arm1-v1 (gate protocol b26-class1-gate-v1) ===" >> "$M"
echo "=== argv: $0 $* ===" >> "$M"
echo "=== PRE-REG: WIN parity-pops -10..30%; KILL b6-replay recall-shifter; PREDICTION ef1536 K=16/32 recall +0.005..+0.015, parity-pops 0..-12% ===" >> "$M"
echo "=== reference champion bq8 R32 L400 h2 (B2 banked): ef1280 0.9006/64.8p/1625e | ef1536 0.9285/80.4p/2010e; OFF-guard pops==803925 ===" >> "$M"
ps aux | grep -i fileproviderd | grep -v grep | awk '{print "=== fileproviderd cpu%:", $3, "==="}' >> "$M" 2>/dev/null || true
df -h "$GF" >> "$M" 2>&1

# ---- PRE-FLIGHT: verify the files that ACTUALLY exist on disk ----
for f in "$PAY" "$GT" "$P" "$LVL" "$BIN" "$LM" "$LFED" "$CODES" "$SV" "$NR" "$GRAPH" "$RV"; do
  [ -s "$f" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing/empty $f ===" >> "$M"; exit 1; }
done
[ "$(stat -f%z "$PAY")" = "512000000" ] || { echo "=== PRE-FLIGHT HARD FAIL: payload size $(stat -f%z "$PAY") != 512000000 ===" >> "$M"; exit 1; }
[ "$(wc -l < "$LM" | tr -d ' ')" -ge 31 ] || { echo "=== PRE-FLIGHT HARD FAIL: landmarks file < 31 lines ===" >> "$M"; exit 1; }
AVAIL_GB=$(df -g "$GF" | awk 'NR==2{print $4}')
[ "$AVAIL_GB" -ge 20 ] || { echo "=== PRE-FLIGHT HARD FAIL: only ${AVAIL_GB}GiB avail on $GF (disclosed floor 20GiB, see header) ===" >> "$M"; exit 1; }
echo "=== PRE-FLIGHT OK avail=${AVAIL_GB}GiB on $GF (49GiB@arm, <100MB footprint, disclosure in header) $(date) ===" >> "$M"

# gate_run <tag> <extra env as KEY=VAL...> -- <ef>
gate_run() { local tag=$1; shift
  local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done
  shift
  local ef=$1
  local RAW=$RUNS/${tag}_ef${ef}.log
  echo "--- GF X1 gate ${tag} ef${ef} $(date) ---" >> $G/gf_x1_gates.log
  env "${envs[@]}" YP_LIGHTFOOT="$LFED" YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1 YP_GF_FLAT=1 YP_EFS=$ef \
    "$BIN" "$CODES" "$SV" "$NR" "$P" "$GRAPH" "$PAY" "$GT" 10000 "$LVL" "$RV" > "$RAW" 2>&1 || return 1
  grep '\[gate\]' "$RAW" >> $G/gf_x1_gates.log
}
export -f gate_run
export G RUNS BIN P LVL PAY GT LFED CODES SV NR GRAPH RV LM

# ---- STAGE off_guard: bit-identical guard, default env (K=1 implicit) ----
run_stage off_guard 2 bash -c '
  set -e
  gate_run champ_off -- 1536 || exit 1
  grep -q "counters: pops=803925 " "$RUNS/champ_off_ef1536.log" || { echo "OFF-GUARD FAIL: pops != 803925"; exit 1; }
  grep -q "recall@10(dual-basis same-walk)=0.9285" "$RUNS/champ_off_ef1536.log" || { echo "OFF-GUARD FAIL: recall@10 != 0.9285"; exit 1; }
  echo "OFF-GUARD PASS: pops=803925 recall@10=0.9285 bit-identical to champion"
' || { echo "=== GF X1 CHAIN HALTED at off_guard $(date) ===" >> "$M"; exit 1; }

# ---- STAGE off_guard_explicit: YP_GF_ENTRIES=1 == default ----
run_stage off_guard_explicit 2 bash -c '
  set -e
  gate_run champ_k1 YP_GF_ENTRIES=1 -- 1536 || exit 1
  grep -q "counters: pops=803925 " "$RUNS/champ_k1_ef1536.log" || { echo "K1-GUARD FAIL: pops != 803925"; exit 1; }
  echo "K1-GUARD PASS: YP_GF_ENTRIES=1 bit-identical"
' || { echo "=== GF X1 CHAIN HALTED at off_guard_explicit $(date) ===" >> "$M"; exit 1; }

# ---- STAGE gates_landmarks: K in {4,8,16,32} x ef {1280,1536} ----
run_stage gates_landmarks 2 bash -c '
  set -e
  for K in 4 8 16 32; do
    for ef in 1280 1536; do
      gate_run lm_k${K} YP_GF_ENTRIES=$K YP_GF_ENTRIES_FILE=$LM -- $ef || exit 1
    done
  done
' || { echo "=== GF X1 CHAIN HALTED at gates_landmarks $(date) ===" >> "$M"; exit 1; }

# ---- STAGE gates_ring: CHEAP variant (ep neighbor ring), K=8 ----
run_stage gates_ring 2 bash -c '
  set -e
  for ef in 1280 1536; do
    gate_run ring_k8 YP_GF_ENTRIES=8 -- $ef || exit 1
  done
' || { echo "=== GF X1 CHAIN HALTED at gates_ring $(date) ===" >> "$M"; exit 1; }

echo "=== GF X1 MULTI-ENTRY CHAIN COMPLETE $(date) ===" >> "$M"
grep -E "recall@10|counters:" "$G/gf_x1_gates.log" 2>/dev/null | tail -30 >> "$M" || true
touch "$G/gf_x1_complete.marker"
