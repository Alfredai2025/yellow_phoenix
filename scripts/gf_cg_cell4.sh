#!/bin/bash
# gf_cg_cell4.sh — GF_CG CELL #4 (CODEGEN): target-cpu=native + PGO vs plain
# build. 2026-10-26, protocol gf-cg-cell4-v1. PRE-REG: MEASUREMENT_LEDGER
# ~02:05 (locked BEFORE any run; anti-circle rule 3).
#
# BUILD-LEVEL ONLY: RUSTFLAGS + separate target dirs, ZERO src edits.
#   BASE   = /tmp/yp_cg_base_target    (RUSTFLAGS unset — champion replicant)
#   NAT    = /tmp/yp_cg_target         (-C target-cpu=native)
#   PGOgen = /tmp/yp_cg_pgo_gen_target (-Cprofile-generate=/tmp/yp_cg_pgo/prof)
#   PGOuse = /tmp/yp_cg_pgo_use_target (-Cprofile-use=...profdata)
# /tmp/yp_sc4_target NOT touched. PGO arm at DEFAULT target-cpu (isolates PGO).
#
# INTEGRITY (each candidate BEFORE timing): G-counters ef128 po0 = 1340058/
# 42243887/103215 EXACT; G-resdump ef128 po32 FNV stream == BASE; G-recall
# ef128 0.6207 + rec10dual 0.9448 (+/-0.0005); ef1280 (gf_mr1 anchor env)
# pops=534943 EXACT + recall 0.90170 (+/-0.0005). Recall drift from a flipped
# FP reduction is REPORTED, not hidden.
# VERDICT BAR (mission-locked): mean e2e across 2 interleaved same-session
# rounds vs BASE >= +3% = KEEP; < +3% = measured, not adopted.
# SILICON: M3 Pro* SCOUT (Xeon=M3/2.4) on every timing; interleaved pair is
# the arbiter. P27 kit: run_stage retries, done markers, LOUD banners,
# pre-flight ls of REAL files + 9G disk floor, nohup detached, chain log.
# No caffeinate. Namespace gf_cg; commits "gf_cg:". Repo exclusivity held.
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
REPO=/Users/mac/yellow_phoenix
ANN=/Users/mac/yp_ann
G=$ANN/logs
M=$G/gf_cg_cell4_chain.log
RUNS=$G/gf_cg_runs
DS=$REPO/data/step4_sift
GF=$REPO/data/step4/gf
V=$REPO/data/vibe
B_BASE=/tmp/yp_cg_base_target/release/rabitq_gate
B_NAT=/tmp/yp_cg_target/release/rabitq_gate
B_PGogen=/tmp/yp_cg_pgo_gen_target/release/rabitq_gate
B_PGO=/tmp/yp_cg_pgo_use_target/release/rabitq_gate
PROF=/tmp/yp_cg_pgo/prof
PROFDATA=/tmp/yp_cg_pgo/rabitq.profdata
LLVM_PD=/opt/homebrew/opt/llvm@20/bin/llvm-profdata
mkdir -p "$RUNS" "$PROF"
trap 'echo "=== GF_CG CELL4 TRAP EXIT/SIGNAL (exit=$?) $(date) ===" >> "$M"' EXIT TERM INT HUP

P=$DS/sift1m_native_rabitq_P_m1.f32
PAY=$V/sift1m_native_payload128.f32
GT=$V/sift1m_gfsb_gtexact100.npy
LVL=$DS/sift1m_native_rabitq2_levels.f32
S_COD=$GF/gf_sift_bq8_r32_l400_h2ssg_codes.u8
S_SV=$GF/gf_sift_bq8_r32_l400_h2ssg_sv.f32
S_NR=$GF/gf_sift_bq8_r32_l400_h2ssg_norm.f32
B_GR=$GF/gf_sift_bq8_r32_l400_h2ssg_pnsb.ypfl
B_LFED=$GF/gf_sift_bq8_r32_l400_h2ssg_pnsb_k64.lfed
S_RV=$GF/gf_sift_bq8_r32_l400_h2ssg_rv.f32
SC2ROWS=$GF/gf_sift_bq8_r32_l400_h2ssg_pnsb_k64.sc2rows

say() { echo "=== $* $(date '+%H:%M:%S') ===" >> "$M"; }

wait_quiet() {
  local wait_s=${1:-2400}
  local deadline=$(( $(date +%s) + wait_s )) tries=0
  while :; do
    local fp load1; fp=0
    fp=$(ps aux | grep -i fileproviderd | grep -v grep | awk '{s+=$3} END {printf "%.0f", s}'); fp=${fp:-0}
    load1=$(sysctl -n vm.loadavg | awk '{print $2}')
    tries=$((tries+1))
    if awk "BEGIN{exit !($fp < 20 && $load1 < 1.5)}"; then
      say "QUIET WINDOW WITNESS: fileproviderd=${fp}% load1=${load1} (after $tries checks) — TIMED RUNS LABELED QUIET"
      return 0
    fi
    if [ "$(date +%s)" -ge "$deadline" ]; then
      say "QUIET WINDOW TIMEOUT (${wait_s}s): fileproviderd=${fp}% load1=${load1} — PROCEEDING NOISY-LABEL (SCOUT)"
      return 1
    fi
    sleep 60
  done
}

run_stage() { local name=$1; shift; local tries=$1; shift
  [ -f "$G/gf_cg4_${name}.done" ] && { say "STAGE $name SKIP (done marker)"; return 0; }
  local i
  for i in $(seq 1 "$tries"); do
    say "STAGE $name attempt $i/$tries"
    if "$@" >> "$M" 2>&1; then
      touch "$G/gf_cg4_${name}.done"; say "STAGE $name OK"; return 0
    fi
    say "STAGE $name FAILED attempt $i/$tries (backoff 120s)"; sleep 120
  done
  say "=== STAGE $name HARD FAIL (all $tries attempts) — STOP LOUD ==="; return 1
}

say "CHAIN START (nohup-detached, lid-safe; protocol gf-cg-cell4-v1)"
say "argv: $0 $* | builds: BASE=$B_BASE NAT=$B_NAT PGOgen=$B_PGogen PGOuse=$B_PGO"

st_preflight() {
  local f ok=1
  for f in "$P" "$PAY" "$GT" "$LVL" "$S_COD" "$S_SV" "$S_NR" "$B_GR" "$B_LFED" "$S_RV" "$SC2ROWS" "$B_BASE" "$B_NAT" "$B_PGogen"; do
    [ -s "$f" ] || { say "PRE-FLIGHT HARD FAIL: missing/empty $f"; ok=0; }
  done
  [ $ok -eq 1 ] || return 1
  [ -f "$SC2ROWS.done" ] || { say "PRE-FLIGHT HARD FAIL: sc2rows .done missing"; return 1; }
  local avail; avail=$(df -g / | awk 'NR==2{print $4}')
  say "PRE-FLIGHT disk avail ${avail}G (floor 9G)"
  [ "$avail" -ge 9 ] || return 1
  say "PRE-FLIGHT PASS"
}

st_pgo_train() { # training run: champion ef128 gate nq2000 reps2 po32, instrumented
  local RAW=$RUNS/pgo_train.log
  [ -s "$RAW" ] && [ -n "$(ls "$PROF"/cg-*.profraw 2>/dev/null)" ] && { say "PGO TRAIN SKIP (raw present)"; return 0; }
  # BUILD-JUNK PURGE: RUSTFLAGS=-Cprofile-generate also instruments build
  # scripts/proc-macros; their atexit profraws land in this dir as
  # default_%m_%p.profraw (02:00 observed). Training profiles must be ONLY
  # the gate's — purge everything before the training run.
  rm -f "$PROF"/*.profraw
  say "PGO TRAIN: purged build-junk profraws; training run starts"
  wait_quiet 600 || true
  env YP_LIGHTFOOT="$B_LFED" YP_BAND=1 YP_VSKIP=1 YP_GF_FLAT=1 \
      YP_MR_TOPK=1 YP_CAND=128 YP_REPS=2 YP_EFS=128 YP_CORE=4 \
      YP_SC2_ROWS="$SC2ROWS" YP_GF_PFPO=32 \
      LLVM_PROFILE_FILE="$PROF/cg-%p.profraw" \
      "$B_PGogen" "$S_COD" "$S_SV" "$S_NR" "$P" "$B_GR" "$PAY" "$GT" 2000 "$LVL" "$S_RV" > "$RAW" 2>&1 || { say "=== PGO TRAIN RUN FAILED ==="; return 1; }
  grep '\[gate\]' "$RAW" >> "$M"
  say "PGO TRAIN DONE: $(ls "$PROF"/*.profraw 2>/dev/null | wc -l | tr -d ' ') profraw files"
}

st_pgo_merge() {
  [ -s "$PROFDATA" ] && { say "PGO MERGE SKIP (profdata present)"; return 0; }
  "$LLVM_PD" merge -sparse "$PROF"/*.profraw -o "$PROFDATA" || { say "=== PGO MERGE FAILED ==="; return 1; }
  say "PGO MERGE OK: $PROFDATA ($(ls -la "$PROFDATA" | awk '{print $5}') bytes)"
}

st_build_pgo_use() {
  [ -x "$B_PGO" ] && [ -s /tmp/yp_cg_pgo_use_build.log ] && grep -q "Finished" /tmp/yp_cg_pgo_use_build.log && { say "PGOuse BUILD SKIP"; return 0; }
  (cd "$REPO" && RUSTFLAGS="-Cprofile-use=$PROFDATA" CARGO_TARGET_DIR=/tmp/yp_cg_pgo_use_target cargo build --release --bin rabitq_gate > /tmp/yp_cg_pgo_use_build.log 2>&1) || { say "=== PGOuse BUILD FAILED ==="; tail -5 /tmp/yp_cg_pgo_use_build.log >> "$M"; return 1; }
  say "PGOuse BUILD OK: $B_PGO"
}

# ---- gates ----
gate_ef128() { # tag binary extra-env...
  local tag=$1 bin=$2; shift 2
  local RAW=$RUNS/${tag}.log
  [ -f "$RAW" ] && return 0
  say "gate $tag ($(basename "$bin")) env: $*"
  env "$@" YP_LIGHTFOOT="$B_LFED" YP_BAND=1 YP_VSKIP=1 YP_GF_FLAT=1 \
      YP_MR_TOPK=1 YP_REPS=2 YP_EFS=128 YP_CORE=4 YP_SC2_ROWS="$SC2ROWS" \
      "$bin" "$S_COD" "$S_SV" "$S_NR" "$P" "$B_GR" "$PAY" "$GT" 10000 "$LVL" "$S_RV" > "$RAW" 2>&1 || { say "=== GATE $tag RAW FAIL ==="; return 1; }
  grep '\[gate\]' "$RAW" >> "$M" || { say "=== GATE $tag NO [gate] LINE — LOUD FAIL ==="; return 1; }
}

gate_ef1280() { # tag binary — the gf_mr1 anchor env (CAND=500)
  local tag=$1 bin=$2
  local RAW=$RUNS/${tag}.log
  [ -f "$RAW" ] && return 0
  say "gate $tag ($(basename "$bin")) ef1280 anchor env"
  env YP_LIGHTFOOT="$B_LFED" YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1 YP_GF_FLAT=1 \
      YP_EFS=1280 \
      "$bin" "$S_COD" "$S_SV" "$S_NR" "$P" "$B_GR" "$PAY" "$GT" 10000 "$LVL" "$S_RV" > "$RAW" 2>&1 || { say "=== GATE $tag RAW FAIL ==="; return 1; }
  grep '\[gate\]' "$RAW" >> "$M" || { say "=== GATE $tag NO [gate] LINE — LOUD FAIL ==="; return 1; }
}

st_guards() {
  # checks-only fast path: if all guard raws already exist (rerun after a
  # check-only fix), skip the quiet wait — guards are deterministic.
  local missing=0
  local b r
  for b in base nat pgo; do
    for r in counters resdump ef1280; do [ -f "$RUNS/cg_${b}_${r}.log" ] || missing=1; done
  done
  [ $missing -eq 0 ] && say "GUARDS: all raws present — checks-only fast path (no quiet wait)"
  [ $missing -eq 0 ] || wait_quiet 900 || true
  gate_ef128 cg_base_counters "$B_BASE" YP_GF_PFPO=0 YP_CAND=128 YP_COUNT_HOPS=1 || return 1
  gate_ef128 cg_base_resdump "$B_BASE" YP_GF_PFPO=32 YP_CAND=128 YP_DUMP_RES=1 || return 1
  gate_ef128 cg_nat_counters  "$B_NAT"  YP_GF_PFPO=0 YP_CAND=128 YP_COUNT_HOPS=1 || return 1
  gate_ef128 cg_nat_resdump   "$B_NAT"  YP_GF_PFPO=32 YP_CAND=128 YP_DUMP_RES=1 || return 1
  gate_ef128 cg_pgo_counters  "$B_PGO"  YP_GF_PFPO=0 YP_CAND=128 YP_COUNT_HOPS=1 || return 1
  gate_ef128 cg_pgo_resdump   "$B_PGO"  YP_GF_PFPO=32 YP_CAND=128 YP_DUMP_RES=1 || return 1
  gate_ef1280 cg_base_ef1280 "$B_BASE" || return 1
  gate_ef1280 cg_nat_ef1280  "$B_NAT"  || return 1
  gate_ef1280 cg_pgo_ef1280  "$B_PGO"  || return 1
  # --- G-counters: po0 == banked anchors EXACT ---
  local pp ee
  for b in base nat pgo; do
    pp=$(grep 'counters:' "$RUNS/cg_${b}_counters.log" | tail -1 | sed 's/.*pops=\([0-9]*\).*/\1/')
    ee=$(grep 'counters:' "$RUNS/cg_${b}_counters.log" | tail -1 | sed 's/.*edge_evals=\([0-9]*\).*/\1/')
    say "G-counters $b: pops=$pp edge_evals=$ee (banked 1340058/42243887)"
    { [ "$pp" = "1340058" ] && [ "$ee" = "42243887" ]; } || { say "=== GUARD FAIL G-counters $b: $pp/$ee != 1340058/42243887 ==="; return 1; }
  done
  # --- G-resdump: candidate po32 FNV stream == BASE stream ---
  for b in nat pgo; do
    if diff <(grep RESDUMP "$RUNS/cg_base_resdump.log") <(grep RESDUMP "$RUNS/cg_${b}_resdump.log") > /dev/null; then
      say "G-resdump $b PASS: FNV stream bit-identical to BASE ($(grep -c RESDUMP "$RUNS/cg_${b}_resdump.log") lines)"
    else
      say "=== GUARD FAIL G-resdump $b: po32 answers changed vs BASE ==="; return 1
    fi
  done
  # --- G-recall: ef128 headline/dual + ef1280 anchor ---
  local r10 rhead r0 p0
  for b in base nat pgo; do
    rhead=$(grep 'recall=' "$RUNS/cg_${b}_resdump.log" | tail -1 | sed -E 's/.*recall=([0-9.]+).*/\1/')
    r10=$(grep 'recall@10(dual-basis' "$RUNS/cg_${b}_resdump.log" | tail -1 | sed -E 's/.*=([0-9.]+) .*/\1/')
    say "G-recall $b ef128: headline=$rhead rec10dual=$r10 (anchors 0.6207/0.9448)"
    awk "BEGIN{exit !(($rhead - 0.6207) < 0.0005 && (0.6207 - $rhead) < 0.0005)}" || { say "=== GUARD FAIL G-recall $b headline $rhead vs 0.6207 — REDUCTION ORDER MAY HAVE FLIPPED ==="; return 1; }
    awk "BEGIN{exit !(($r10 - 0.9448) < 0.0005 && (0.9448 - $r10) < 0.0005)}" || { say "=== GUARD FAIL G-recall $b rec10dual $r10 vs 0.9448 — REDUCTION ORDER MAY HAVE FLIPPED ==="; return 1; }
    p0=$(grep 'counters:' "$RUNS/cg_${b}_ef1280.log" | tail -1 | sed 's/.*pops=\([0-9]*\).*/\1/')
    r0=$(grep 'recall@10(dual-basis' "$RUNS/cg_${b}_ef1280.log" | tail -1 | sed -E 's/.*=([0-9.]+) .*/\1/')
    say "G-recall $b ef1280: pops=$p0 recall=$r0 (banked 534943/0.90170)"
    [ "$p0" = "534943" ] || { say "=== GUARD FAIL G-recall $b ef1280 pops $p0 != 534943 ==="; return 1; }
    awk "BEGIN{exit !(($r0 - 0.90170) < 0.0005 && (0.90170 - $r0) < 0.0005)}" || { say "=== GUARD FAIL G-recall $b ef1280 recall $r0 vs 0.90170 ==="; return 1; }
  done
  say "ALL GUARDS PASS (3 builds x {counters, resdump, ef128 recall, ef1280 anchor})"
}

st_pairs() { # the arbiter: 2 interleaved rounds x (BASE, NAT, PGO) ef128 po32
  # 600s witness cap (ambient ~2 agent-session load is persistent tonight;
  # past it the pairs proceed NOISY-LABELED SCOUT — the interleaved rounds
  # are the arbiter, disclosed in the ledger).
  wait_quiet 600 || true
  local r
  for r in 1 2; do
    gate_ef128 cg_base_t$r "$B_BASE" YP_GF_PFPO=32 YP_CAND=128 YP_SC2_PROF=1 || return 1
    gate_ef128 cg_nat_t$r  "$B_NAT"  YP_GF_PFPO=32 YP_CAND=128 YP_SC2_PROF=1 || return 1
    gate_ef128 cg_pgo_t$r  "$B_PGO"  YP_GF_PFPO=32 YP_CAND=128 YP_SC2_PROF=1 || return 1
  done
  say "PAIRS DONE: 2 rounds x (BASE,NAT,PGO) ef128 po32 nq10000 reps2"
}

st_verdict() {
  local b n p be ne pe bw nw pw
  b=$(( $(grep 'END2END' "$RUNS/cg_base_t1.log" | sed -E 's/.*qps=([0-9]+).*/\1/') + $(grep 'END2END' "$RUNS/cg_base_t2.log" | sed -E 's/.*qps=([0-9]+).*/\1/') ))
  n=$(( $(grep 'END2END' "$RUNS/cg_nat_t1.log"  | sed -E 's/.*qps=([0-9]+).*/\1/') + $(grep 'END2END' "$RUNS/cg_nat_t2.log"  | sed -E 's/.*qps=([0-9]+).*/\1/') ))
  p=$(( $(grep 'END2END' "$RUNS/cg_pgo_t1.log"  | sed -E 's/.*qps=([0-9]+).*/\1/') + $(grep 'END2END' "$RUNS/cg_pgo_t2.log"  | sed -E 's/.*qps=([0-9]+).*/\1/') ))
  be=$(( $(grep 'END2END' "$RUNS/cg_base_t1.log" | sed -E 's/.*qps=([0-9]+).*/\1/') ))
  awk "BEGIN{
    base=$b/2; nat=$n/2; pgo=$p/2;
    dn=(nat-base)/base*100; dp=(pgo-base)/base*100;
    printf \"=== VERDICT TABLE (ef128 po32 nq10000 reps2, mean of 2 interleaved rounds, M3 Pro* SCOUT, Xeon=M3/2.4) ===\n\"
    printf \"BASE e2e=%.0f qps (~%.0f Xeon-equiv) | NAT e2e=%.0f qps (%+.2f%%) | PGO e2e=%.0f qps (%+.2f%%)\n\", base, base/2.4, nat, dn, pgo, dp
    if (dn >= 3) vn=\"KEEP — adopt target-cpu=native into the build recipe\"; else vn=\"measured, NOT adopted (<+3%% bar)\";
    if (dp >= 3) vp=\"KEEP — adopt PGO into the build recipe\"; else vp=\"measured, NOT adopted (<+3%% bar)\";
    printf \"NAT: %s | PGO: %s\n\", vn, vp
  }" >> "$M"
  # walk_p50 secondary record
  for t in base nat pgo; do
    bw=$(grep 'recall=' "$RUNS/cg_${t}_t1.log" | sed -E 's/.*walk_p50=([0-9.]+)us.*/\1/')
    nw=$(grep 'recall=' "$RUNS/cg_${t}_t2.log" | sed -E 's/.*walk_p50=([0-9.]+)us.*/\1/')
    say "walk_p50 $t: round1=${bw}us round2=${nw}us"
  done
}

rc=0
run_stage preflight 1 st_preflight || rc=1
[ $rc -eq 0 ] && { run_stage pgo_train 2 st_pgo_train || rc=1; }
[ $rc -eq 0 ] && { run_stage pgo_merge 2 st_pgo_merge || rc=1; }
[ $rc -eq 0 ] && { run_stage build_pgo_use 2 st_build_pgo_use || rc=1; }
[ $rc -eq 0 ] && { run_stage guards 2 st_guards || rc=1; }
[ $rc -eq 0 ] && { run_stage pairs 2 st_pairs || rc=1; }
[ $rc -eq 0 ] && { run_stage verdict 1 st_verdict || rc=1; }
if [ $rc -eq 0 ]; then
  say "CHAIN COMPLETE — all stages OK"
else
  say "=== CHAIN HARD FAIL — STOP LOUD, partials in $RUNS ==="
fi
exit $rc
