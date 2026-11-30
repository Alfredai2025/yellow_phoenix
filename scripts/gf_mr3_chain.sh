#!/bin/bash
# gf_mr3_chain.sh — MATCH-RIVALS STAGE 3 (small-width sorted RESULTS pool,
# gf_mr3): pyglass-LinearPool-faithful flat sorted pool (MrPool, YP_MR_POOL=1)
# vs the MR0 TopEf 4-ary heap on the YP_MR_TOPK=1 top-ef walk path.
#
# PRE-REG (locked before arming, anti-circle rule 3; verdict bars per mission):
#   P1 OFF-guard == banked bit-exact: pnsb ef1320 pops 555216 r@10 0.9067 |
#      ef1280 pops 534943 r@10 0.9017 (EXACT-gt basis, sift1m_gfsb_gtexact100).
#   P2 heap-arm anchors (YP_MR_TOPK=1, YP_MR_POOL unset, nq10000 reps2):
#      ef64 709454/0.86224 | ef128 1339956/0.94493 | ef256 2612982/0.98255 |
#      ef512 5167304/0.99546 (banked 2026-10-23 ~21:3x, ladder_mr1 logs).
#      OUTCOME NOTE (2026-10-23 ~23:0x): duel cells re-ran on the EXACT-gt
#      basis (per the guard's basis law), where the same walks print
#      0.8620 / 0.9445 / 0.9820 / 0.9949 — walk counters bit-identical across
#      bases, only the recall strings shift. The duel's ANCHOR EXPECT STRINGS
#      below are exact-basis; the banked gt100-basis strings were
#      0.8622/0.9449/0.9826/0.9955.
#   P3 flat==heap BIT-IDENTICAL at every duel cell (counters to the single
#      pop/eval; YP_DUMP_RES per-query FNV streams identical at nq2000).
#      Any divergence = implementation bug -> STOP + reconcile (NOT a
#      pre-reg miss to rationalize).
#   P4 (money, walk-time delta flat-vs-heap, paired ABBA): predict flat faster
#      by 1-5% at ef<=256, +-2% at ef512 (Seat-B cycle model at the results
#      pool; admit rate unbanked = the honest uncertainty). VERDICT BARS:
#      >=5% faster at ef<=256 with P3 holding -> ADOPT as small-beam chassis;
#      <2% -> keep heap (report honestly); between 2-5% -> marginal, report
#      numbers, no adoption claim.
#   TIMING INTEGRITY: all timings SCOUT (M3 Pro single-core ~2.4x Xeon 6230;
#      Xeon-equiv = M3/2.4); counters/recall deterministic + the primary
#      metric; machine-load witness (uptime) logged per run.
# GUARD (OFF == banked, default binary bit-identical): P1 cells.
# X0 law: scout cells ef<=500 MUST set YP_CAND=ef (the ef.max(k) clamp).
# PROTOCOL: gf-mr3-v1 (gate protocol b26-class1-gate-v1 underneath).
# P27 kit: run_stage retries>=3, markers skip, LOUD banners, pre-flight ls of
# REAL files, nohup-detached, chain log, no caffeinate, disk>=14GB.
# CARGO_TARGET_DIR=/tmp/yp_mr3_target — DO NOT touch /tmp/yp_mr0_target or
# /tmp/yp_gf_target (other sessions' chains may run).
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
REPO=/Users/mac/yellow_phoenix
G=/Users/mac/yp_ann/logs
M=$G/gf_mr3_chain.log
RUNS=$G/gf_mr3_runs
DS=$REPO/data/step4_sift
GF=$REPO/data/step4/gf
V=$REPO/data/vibe
TGT=/tmp/yp_mr3_target
BIN=$TGT/release/rabitq_gate
mkdir -p "$RUNS"

PAY=$V/sift1m_native_payload128.f32
GT_EXACT=$V/sift1m_gfsb_gtexact100.npy
P=$DS/sift1m_native_rabitq_P_m1.f32
LVL=$DS/sift1m_native_rabitq2_levels.f32

LFED=$GF/gf_sift_bq8_r32_l400_h2ssg_pnsb_k64.lfed
CODES=$GF/gf_sift_bq8_r32_l400_h2ssg_codes.u8
SV=$GF/gf_sift_bq8_r32_l400_h2ssg_sv.f32
NR=$GF/gf_sift_bq8_r32_l400_h2ssg_norm.f32
GRAPH=$GF/gf_sift_bq8_r32_l400_h2ssg_pnsb.ypfl
RV=$GF/gf_sift_bq8_r32_l400_h2ssg_rv.f32

echo "=== GF MR3 STAGE-3 CHAIN (RE)START $(date) ===" >> "$M"
echo "=== protocol: gf-mr3-v1 (flat sorted results pool vs TopEf heap, YP_MR_TOPK=1 path) ===" >> "$M"
echo "=== argv: $0 $* ===" >> "$M"
echo "=== pre-reg P1/P2/P3/P4 + verdict bars: see header of $0 ===" >> "$M"
uptime >> "$M" 2>&1
df -h / >> "$M" 2>&1

# ---- PRE-FLIGHT: verify the files that ACTUALLY exist on disk (P27 amend) ----
for f in "$PAY" "$GT_EXACT" "$P" "$LVL" "$LFED" "$CODES" "$SV" "$NR" "$GRAPH" "$RV"; do
  [ -s "$f" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing/empty $f ===" >> "$M"; exit 1; }
done
AVAIL_GB=$(df -g / | awk 'NR==2{print $4}')
[ "$AVAIL_GB" -ge 14 ] || { echo "=== PRE-FLIGHT HARD FAIL: only ${AVAIL_GB}G avail (need >=14) ===" >> "$M"; exit 1; }
echo "=== PRE-FLIGHT OK avail=${AVAIL_GB}G $(date) ===" >> "$M"

run_stage() { local name=$1; shift; local tries=$1; shift
  [ -f "$G/gf_mr3_stage_${name}.done" ] && { echo "=== STAGE $name SKIP (done marker) $(date) ===" >> "$M"; return 0; }
  local i
  for i in $(seq 1 "$tries"); do
    local out="$G/gf_mr3_stage_${name}_try${i}.log"
    : > "$out"
    echo "=== STAGE $name attempt $i/$tries $(date) ===" >> "$M"
    if "$@" >> "$out" 2>&1; then
      cat "$out" >> "$M"
      rm -f "$out"
      echo "=== STAGE $name OK $(date) ===" >> "$M"
      touch "$G/gf_mr3_stage_${name}.done"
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

# ---- STAGE build: fresh target dir, default gate binary + autopsy cfg check ----
stage_build() {
  ( cd "$REPO" && CARGO_TARGET_DIR=$TGT cargo build --release --bin rabitq_gate ) || return 1
  [ -s "$BIN" ] || { echo "BUILD FAIL: $BIN missing"; return 1; }
  ( cd "$REPO" && CARGO_TARGET_DIR=$TGT cargo check --release --features autopsy --bin rabitq_gate ) || return 1
  echo "BUILD OK: $BIN ($(ls -la "$BIN" | awk '{print $5}') bytes)"
}

# ---- STAGE tests: gf_mr3 property tests + gf_mr0 heap-test regression ----
stage_tests() {
  ( cd "$REPO" && CARGO_TARGET_DIR=$TGT cargo test --release --lib gf_mr3 ) || return 1
  ( cd "$REPO" && CARGO_TARGET_DIR=$TGT cargo test --release --lib gf_mr0_heap_tests ) || return 1
}

# gate_cell <tag> <pool 0|1> <ef> <cand> <nq> [dumpres]
gate_cell() { local tag=$1 pool=$2 ef=$3 cand=$4 nq=$5 dump=${6:-0}
  local RAW=$RUNS/${tag}_pool${pool}_ef${ef}.log
  echo "--- GF MR3 gate ${tag} YP_MR_TOPK=1 YP_MR_POOL=${pool} ef${ef} cand${cand} nq${nq} dumpres${dump} $(date) ---" >> $M
  uptime >> $M 2>&1
  if [ "$dump" = 1 ]; then
    env YP_MR_TOPK=1 YP_MR_POOL=$pool YP_DUMP_RES=1 YP_LIGHTFOOT="$LFED" YP_BAND=1 \
        YP_CAND=$cand YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1 YP_GF_FLAT=1 YP_EFS=$ef \
        "$BIN" "$CODES" "$SV" "$NR" "$P" "$GRAPH" "$PAY" "$GT_EXACT" "$nq" "$LVL" "$R" \
        > "$RAW" 2>&1 || return 1
  else
    env YP_MR_TOPK=1 YP_MR_POOL=$pool YP_LIGHTFOOT="$LFED" YP_BAND=1 YP_CAND=$cand \
        YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1 YP_GF_FLAT=1 YP_EFS=$ef \
        "$BIN" "$CODES" "$SV" "$NR" "$P" "$GRAPH" "$PAY" "$GT_EXACT" "$nq" "$LVL" "$R" \
        > "$RAW" 2>&1 || return 1
  fi
  grep '\[gate\]' "$RAW" >> $M
}

# counters_of <rawlog> -> "pops evals vskip"
counters_of() { local raw=$1
  grep "counters:" "$raw" | tail -1 | sed -E 's/.*pops=([0-9]+) edge_evals=([0-9]+).*vskip_blocks=([0-9]+).*/\1 \2 \3/'
}
# walkp50_of <rawlog> -> us
walkp50_of() { local raw=$1
  grep "walk_p50" "$raw" | tail -1 | sed -E 's/.*walk_p50=([0-9]+)us.*/\1/'
}
# recall10_of <rawlog>
recall10_of() { local raw=$1
  grep "recall@10(dual-basis" "$raw" | tail -1 | sed -E 's/.*=([0-9.]+) .*/\1/'
}

# ---- STAGE guard_off: OFF == banked bit-exact (P1) ----
stage_guard_off() {
  # OFF = neither YP_MR_TOPK nor YP_MR_POOL set. gate_cell always sets both,
  # so drive the binary directly for the OFF guard (same env minus the MR vars).
  local RAW=$RUNS/guard_off_ef1280.log
  echo "--- GF MR3 OFF-guard ef1280 nq10000 (no MR env) $(date) ---" >> $M
  uptime >> $M 2>&1
  env YP_LIGHTFOOT="$LFED" YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 \
      YP_VSKIP=1 YP_GF_FLAT=1 YP_EFS=1280 \
      "$BIN" "$CODES" "$SV" "$NR" "$P" "$GRAPH" "$PAY" "$GT_EXACT" 10000 "$LVL" "$R" \
      > "$RAW" 2>&1 || return 1
  grep '\[gate\]' "$RAW" >> $M
  local c=$(counters_of "$RAW") r=$(recall10_of "$RAW")
  [ "$c" = "534943 16957358 31277" ] || { echo "GUARD FAIL off ef1280 counters '$c' != '534943 16957358 31277'"; return 1; }
  [ "$r" = "0.9017" ] || { echo "GUARD FAIL off ef1280 r@10 '$r' != 0.9017"; return 1; }
  echo "GUARD PASS off ef1280 counters=$c r@10=$r"
  RAW=$RUNS/guard_off_ef1320.log
  echo "--- GF MR3 OFF-guard ef1320 nq10000 (no MR env) $(date) ---" >> $M
  env YP_LIGHTFOOT="$LFED" YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 \
      YP_VSKIP=1 YP_GF_FLAT=1 YP_EFS=1320 \
      "$BIN" "$CODES" "$SV" "$NR" "$P" "$GRAPH" "$PAY" "$GT_EXACT" 10000 "$LVL" "$R" \
      > "$RAW" 2>&1 || return 1
  grep '\[gate\]' "$RAW" >> $M
  c=$(counters_of "$RAW"); r=$(recall10_of "$RAW")
  [ "$c" = "555216 17588734 32667" ] || { echo "GUARD FAIL off ef1320 counters '$c' != '555216 17588734 32667'"; return 1; }
  [ "$r" = "0.9067" ] || { echo "GUARD FAIL off ef1320 r@10 '$r' != 0.9067"; return 1; }
  echo "GUARD PASS off ef1320 counters=$c r@10=$r"
}

# ---- STAGE duel: ABBA paired heap(0)/flat(1) at ef 64..512 (P2+P3+P4) ----
# Run tags A..D keep all four ABBA raws (same-arm runs get distinct files).
stage_duel() {
  for ef in 64 128 256 512; do
    gate_cell duelA 0 $ef $ef 10000 0 || return 1
    gate_cell duelB 1 $ef $ef 10000 0 || return 1
    gate_cell duelC 1 $ef $ef 10000 0 || return 1
    gate_cell duelD 0 $ef $ef 10000 0 || return 1
    # P3: bit-identity — all four runs must carry identical counters AND recall.
    local base="" base_r=""
    for t in A B C D; do
      local arm=0; [ "$t" = B -o "$t" = C ] && arm=1
      local raw=$RUNS/duel${t}_pool${arm}_ef${ef}.log
      local c=$(counters_of "$raw") r=$(recall10_of "$raw")
      if [ -z "$base" ]; then base=$c; base_r=$r; else
        [ "$c" = "$base" ] || { echo "=== BIT-IDENTITY FAIL ef$ef: pool counters '$c' != heap '$base' — STOP, reconcile ==="; return 1; }
        [ "$r" = "$base_r" ] || { echo "=== BIT-IDENTITY FAIL ef$ef: recall '$r' != '$base_r' — STOP, reconcile ==="; return 1; }
      fi
    done
    # P2: the heap runs must equal the banked anchor (counters + recall).
    case $ef in
      64)  [ "$base" = "709454 22487229 44890" ]    || { echo "ANCHOR FAIL ef64 '$base'"; return 1; }
           [ "$base_r" = "0.8620" ] || { echo "ANCHOR FAIL ef64 r@10 '$base_r' (exact-basis; gt100 prints 0.8622)"; return 1; } ;;
      128) [ "$base" = "1339956 42240335 103386" ] || { echo "ANCHOR FAIL ef128 '$base'"; return 1; }
           [ "$base_r" = "0.9445" ] || { echo "ANCHOR FAIL ef128 r@10 '$base_r' (exact-basis; gt100 prints 0.9449)"; return 1; } ;;
      256) [ "$base" = "2612982 82077286 268355" ] || { echo "ANCHOR FAIL ef256 '$base'"; return 1; }
           [ "$base_r" = "0.9820" ] || { echo "ANCHOR FAIL ef256 r@10 '$base_r' (exact-basis; gt100 prints 0.9826)"; return 1; } ;;
      512) [ "$base" = "5167304 161890078 722036" ] || { echo "ANCHOR FAIL ef512 '$base'"; return 1; }
           [ "$base_r" = "0.9949" ] || { echo "ANCHOR FAIL ef512 r@10 '$base_r' (exact-basis; gt100 prints 0.9955)"; return 1; } ;;
    esac
    # P4: paired walk_p50. ABBA: A,D heap; B,C flat. Report all four + the
    # per-pool median (bash: sort the two values, average -> integer).
    local ha=$(walkp50_of $RUNS/duelA_pool0_ef${ef}.log)
    local hb=$(walkp50_of $RUNS/duelD_pool0_ef${ef}.log)
    local fa=$(walkp50_of $RUNS/duelB_pool1_ef${ef}.log)
    local fb=$(walkp50_of $RUNS/duelC_pool1_ef${ef}.log)
    local hmed=$(echo "$ha $hb" | awk '{print ($1<$2?$1:$2) + int((($1>$2?$1:$2)-($1<$2?$1:$2))/2)}')
    local fmed=$(echo "$fa $fb" | awk '{print ($1<$2?$1:$2) + int((($1>$2?$1:$2)-($1<$2?$1:$2))/2)}')
    echo "=== DUEL ef$ef: heap p50 ${ha}/${hb} (med ${hmed})us  flat p50 ${fa}/${fb} (med ${fmed})us  counters=$base r@10=$base_r ===" >> $M
    echo "DUEL ef$ef heap=${ha},${hb}us(med$hmed) flat=${fa},${fb}us(med$fmed) counters=$base r@10=$base_r"
  done
}

# ---- STAGE fnv: per-query answer FNV diff at nq2000 (answer-level P3) ----
stage_fnv() {
  for ef in 64 128 256 512; do
    for arm in 0 1; do
      gate_cell fnv $arm $ef $ef 2000 1 || return 1
    done
    local h=$RUNS/fnv_pool0_ef${ef}.log f=$RUNS/fnv_pool1_ef${ef}.log
    grep 'RESDUMP' "$h" > $RUNS/fnv_pool0_ef${ef}.txt
    grep 'RESDUMP' "$f" > $RUNS/fnv_pool1_ef${ef}.txt
    if ! diff -q $RUNS/fnv_pool0_ef${ef}.txt $RUNS/fnv_pool1_ef${ef}.txt > /dev/null; then
      echo "=== FNV BIT-IDENTITY FAIL ef$ef: RESDUMP streams differ — STOP, reconcile ==="
      return 1
    fi
    local n=$(wc -l < $RUNS/fnv_pool0_ef${ef}.txt | tr -d ' ')
    echo "FNV PASS ef$ef ($n per-query FNVs identical)"
  done
}

case "${1:-all}" in
  build)     run_stage build 3 stage_build ;;
  tests)     run_stage tests 2 stage_tests ;;
  guard_off) run_stage guard_off 2 stage_guard_off ;;
  duel)      run_stage duel 2 stage_duel ;;
  fnv)       run_stage fnv 2 stage_fnv ;;
  all)
    run_stage build 3 stage_build || exit 1
    run_stage tests 2 stage_tests || exit 1
    run_stage guard_off 2 stage_guard_off || exit 1
    run_stage duel 2 stage_duel || exit 1
    run_stage fnv 2 stage_fnv || exit 1
    ;;
esac
echo "=== GF MR3 CHAIN COMPLETE $(date) ===" >> "$M"
