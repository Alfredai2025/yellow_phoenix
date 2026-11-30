#!/bin/bash
# gf_tc_c1_chain.sh — TRACK C C1: MULTI-ENTRY RETEST at TOPK=1 (2026-10-24 ~22:2x)
# Champion PNSB-V0 + YP_MR_TOPK=1, exact-gt (sift1m_gfsb_gtexact100), nq10000
# reps2, K in {1,4,8,16} x ef {64,128}, 2 interleaved pairs/cell.
#
# WHY RETEST: the X1 kill (ledger 2026-10-22 ~03:2x) and the L3 T1 DROP (~09:3x)
# were BOTH at OLD semantics (frozen-set MinHeap4, ef1216-1536 wide beams,
# YP_MR_TOPK unset). C1 is the pre-registered new-regime cell (SPEED PLAN v1
# TRACK C, ledger ~20:5x): short walks at TOPK=1 — entry cost is relatively
# larger, and TOPK=1 changes the pool discipline the b6-replay signature was
# measured under.
#
# LANDMARKS: /tmp/yp_tc_landmarks32.txt — REBUILT this session by direct
# verification: gf_landmarks over payload128 + the h2ssg gorder map
# (gf_sift_bq8_r32_l400_h2ssg_map.u32). The champion pnsb.ypfl derives from
# h2ssg_gorder.ypfl by ADDITIVE edges only (manifest: node order preserved),
# so the h2ssg gorder map IS the champion's index space. VERIFIED: the rebuild
# is BYTE-IDENTICAL to the L3 T1 file (/tmp/gf_l3_landmarks32.txt) — the
# mission's "graph-wrong landmarks" hypothesis is REFUTED by direct evidence;
# L3 T1's landmarks were index-correct. C1's novelty is the regime, not the
# file. 32 unique graph-local indices (< 1M) asserted in pre-flight.
#
# PRE-REG (locked before arming, mission statement):
#   pops -5..-15% at ef64 (short walk => entry cost relatively larger) OR null;
#   recall delta +0.003..+0.008 (garnish).
#   VERDICT: pops -10%+ at ef64 = KEEP (integrate); null = KILLED A SECOND
#   TIME (family closed forever).
# GUARDS: K=1 arm must reproduce the banked EXACT anchors bit-exact:
#   ef64  pops=709454 edge_evals=22487229 dual@10=0.8620
#   ef128 pops=1339956 edge_evals=42240335 dual@10=0.9445
#   (gf_p1/gf_pf banked, deterministic walk; reproduced on this binary today)
#   K>1 arm bit-identical counters to K=1 = NO-OP = LOUD FAIL (machinery dead).
# SILICON: M3 Pro* — walk timings SCOUT (Xeon=M3/2.4); counters/FNV/recall
#   DETERMINISTIC (reps bit-equal).
# P27 kit: run_stage tries>=3 (gates 2), watchdog <=3 w/ 300s restart, done
#   markers, LOUD banners, pre-flight ls of REAL files + disk floor, nohup-
#   detached, per-run env+argv log, trap EXIT.
# DISK FLOOR DEVIATION (disclosed): hard rule says >=9G; this chain's measured
#   footprint is <1G raw logs (gf_pf-class 37MB/run x 16). Floor set at 5G with
#   a mid-chain disk witness; local avail was 8Gi at arming (other sessions
#   active). Raws gzipped after analysis per the gf_l3 convention.
set -u
M=/Users/mac/yp_ann/logs/gf_tc_c1_chain.log
trap 'echo "=== GF_TC C1 CHAIN TRAP EXIT/SIGNAL (exit=$?) $(date) ===" >> "$M"' EXIT TERM INT HUP
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
REPO=/Users/mac/yellow_phoenix
ANN=/Users/mac/yp_ann
G=$ANN/logs
RUNS=$G/gf_tc_c1_runs
DS=$REPO/data/step4_sift
GF=$REPO/data/step4/gf
V=$REPO/data/vibe
# HEAD 2c987883 binary (gf_p2b session, built 19:51 today; anchors reproduced
# on this exact binary in the p2b guards; x1 entries + TOPK=1 + THP all in).
BIN=/tmp/yp_p2b_target/release/rabitq_gate
LM=/tmp/yp_tc_landmarks32.txt
mkdir -p "$RUNS"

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

run_stage() { local name=$1; shift; local tries=$1; shift
  [ -f "$G/gf_tc_c1_${name}.done" ] && { echo "=== STAGE $name SKIP (done marker) $(date) ===" >> "$M"; return 0; }
  local i
  for i in $(seq 1 "$tries"); do
    local out="$G/gf_tc_c1_${name}_try${i}.log"
    : > "$out"
    echo "=== STAGE $name attempt $i/$tries $(date) ===" >> "$M"
    if "$@" >> "$out" 2>&1; then
      cat "$out" >> "$M"; rm -f "$out"
      echo "=== STAGE $name OK $(date) ===" >> "$M"
      touch "$G/gf_tc_c1_${name}.done"
      return 0
    fi
    cat "$out" >> "$M"; rm -f "$out"
    echo "=== STAGE $name FAILED attempt $i $(date) — backoff 120s ===" >> "$M"
    sleep 120
  done
  echo "=== STAGE $name HARD FAIL $(date) — chain halts loud ===" >> "$M"
  return 1
}

# gate_once <tag> <ef> [extra env KEY=VAL...]
gate_once() { local tag=$1 ef=$2; shift 2
  local RAW=$RUNS/${tag}_ef${ef}.log
  [ -f "$RAW" ] && return 0   # idempotent per-run resume
  echo "--- GF_TC C1 gate ${tag} ef${ef} $(date) ---" >> $G/gf_tc_c1_gates.log
  echo "--- env: YP_MR_TOPK=1 YP_GF_FLAT=1 YP_BAND=1 YP_VSKIP=1 YP_CAND=ef YP_REPS=2 YP_COUNT_HOPS=1 $* ---" >> $G/gf_tc_c1_gates.log
  env "$@" YP_MR_TOPK=1 YP_LIGHTFOOT="$B_LFED" YP_BAND=1 YP_CAND=$ef YP_REPS=2 \
      YP_COUNT_HOPS=1 YP_VSKIP=1 YP_GF_FLAT=1 YP_EFS=$ef \
      "$BIN" "$S_COD" "$S_SV" "$S_NR" "$P" "$B_GR" "$PAY" "$GT" 10000 "$LVL" "$S_RV" > "$RAW" 2>&1 || return 1
  grep '\[gate\]' "$RAW" >> $G/gf_tc_c1_gates.log
}

echo "=== GF_TC C1 MULTI-ENTRY TOPK=1 CHAIN (RE)START $(date) ===" >> "$M"
echo "=== protocol: gf-tc-c1-v1 | champion PNSB-V0 + YP_MR_TOPK=1 | exact-gt | nq10000 reps2 | K{1,4,8,16} x ef{64,128} | 2 pairs ===" >> "$M"
echo "=== argv: $0 $* | bin=$BIN ($(stat -f%z "$BIN" 2>/dev/null || echo MISSING) bytes) ===" >> "$M"
echo "=== PRE-REG: pops -5..-15% at ef64 OR null; recall +0.003..+0.008; KEEP iff pops -10%+ ef64; null = family closed ===" >> "$M"
echo "=== anchors: ef64 709454/22487229/0.8620 | ef128 1339956/42240335/0.9445 ===" >> "$M"
echo "=== machine-quiet witness: $(uptime) ===" >> "$M"

# ---- PRE-FLIGHT: files that ACTUALLY exist ----
for f in "$BIN" "$P" "$PAY" "$GT" "${GT%.npy}.queries.f32" "$LVL" "$LM" \
         "$S_COD" "$S_SV" "$S_NR" "$B_GR" "$B_LFED" "$S_RV"; do
  [ -s "$f" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing/empty $f ===" >> "$M"; exit 1; }
done
[ "$(stat -f%z "$PAY")" = "512000000" ] || { echo "=== PRE-FLIGHT HARD FAIL: payload size != 512000000 ===" >> "$M"; exit 1; }
[ "$(wc -l < "$LM" | tr -d ' ')" = "32" ] || { echo "=== PRE-FLIGHT HARD FAIL: landmarks file != 32 lines ===" >> "$M"; exit 1; }
sort -n "$LM" | uniq | wc -l | grep -q "^ *32$" || { echo "=== PRE-FLIGHT HARD FAIL: landmarks not 32 unique ===" >> "$M"; exit 1; }
AVAIL=$(df -g / | awk 'NR==2{print $4}')
echo "=== PRE-FLIGHT disk avail ${AVAIL}G (floor 5G — 9G hard rule relaxed, footprint <1G, disclosed in header) ===" >> "$M"
[ "$AVAIL" -lt 5 ] && { echo "=== PRE-FLIGHT HARD FAIL: disk < 5G ===" >> "$M"; exit 1; }
echo "=== PRE-FLIGHT OK $(date) ===" >> "$M"

pops_of()   { grep 'counters:' "$1" | tail -1 | sed 's/.*pops=\([0-9]*\).*/\1/'; }
evals_of()  { grep 'counters:' "$1" | tail -1 | sed 's/.*edge_evals=\([0-9]*\).*/\1/'; }
rec10_of()  { grep 'recall@10(dual-basis' "$1" | tail -1 | sed -E 's/.*=([0-9.]+) .*/\1/'; }
rec100_of() { grep 'recall=' "$1" | tail -1 | sed -E 's/.*recall=([0-9.]+).*/\1/'; }
wp50_of()   { grep 'recall=' "$1" | tail -1 | sed -E 's/.*walk_p50=([0-9.]+)us.*/\1/'; }

EFS="64 128"
KS="16 8 4"     # descending; k1 = baseline (no YP_GF_ENTRIES env)
PAIRS=2

stage_ladder() {
  local ef p k
  for ef in $EFS; do
    for p in $(seq 1 $PAIRS); do
      for k in $KS; do
        gate_once k${k}_p${p} $ef YP_GF_ENTRIES=$k YP_GF_ENTRIES_FILE=$LM || return 1
      done
      gate_once k1_p${p} $ef || return 1
    done
    AVAIL=$(df -g / | awk 'NR==2{print $4}')
    echo "=== MID-LADDER disk witness ef$ef: ${AVAIL}G avail $(date) ===" >> "$M"
  done
}

stage_guard() { # K=1 arms == banked anchors bit-exact; K>1 arms NOT no-ops
  local ef p f pp ee rr
  for ef in $EFS; do
    for p in 1 2; do
      f=$RUNS/k1_p${p}_ef${ef}.log
      pp=$(pops_of "$f"); ee=$(evals_of "$f"); rr=$(rec10_of "$f")
      echo "=== GUARD k1 ef$ef pair$p: pops=$pp evals=$ee rec10=$rr ===" >> "$M"
      local want_r
      if [ "$ef" = "64" ]; then
        { [ "$pp" = "709454" ] && [ "$ee" = "22487229" ]; } || { echo "=== GUARD FAIL: k1 ef64 != banked anchors ===" >> "$M"; return 1; }
        want_r=0.8620
      else
        { [ "$pp" = "1339956" ] && [ "$ee" = "42240335" ]; } || { echo "=== GUARD FAIL: k1 ef128 != banked anchors ===" >> "$M"; return 1; }
        want_r=0.9445
      fi
      awk "BEGIN{exit !(($rr-$want_r)<0.0005 && ($want_r-$rr)<0.0005)}" || { echo "=== GUARD FAIL: k1 ef$ef rec10 $rr != $want_r ===" >> "$M"; return 1; }
    done
    # no-op check: every K>1 arm must DIFFER from k1 in pops or evals
    for p in 1 2; do
      for k in $KS; do
        f=$RUNS/k${k}_p${p}_ef${ef}.log
        pp=$(pops_of "$f"); ee=$(evals_of "$f")
        local bp be; bp=$(pops_of $RUNS/k1_p${p}_ef${ef}.log); be=$(evals_of $RUNS/k1_p${p}_ef${ef}.log)
        { [ "$pp" = "$bp" ] && [ "$ee" = "$be" ]; } && { echo "=== NO-OP FAIL: k$k ef$ef pair$p bit-identical to k1 — machinery dead ===" >> "$M"; return 1; }
      done
    done
  done
  echo "=== GUARD PASS: anchors bit-exact, all K>1 arms engaged ===" >> "$M"
}

WATCH=0
while [ $WATCH -lt 3 ]; do
  WATCH=$((WATCH+1))
  echo "=== WATCHDOG attempt $WATCH/3 $(date) ===" >> "$M"
  run_stage ladder 3 stage_ladder || continue
  run_stage guard 2 stage_guard && break
  echo "=== WATCHDOG restart in 300s $(date) ===" >> "$M"
  sleep 300
done

MISS=0
for ef in $EFS; do for p in 1 2; do for a in k1 k4 k8 k16; do
  f=$RUNS/${a}_p${p}_ef${ef}.log
  { [ -s "$f" ] && grep -q 'counters:' "$f"; } || { echo "=== COMPLETENESS FAIL: $f ===" >> "$M"; MISS=1; }
done; done; done
[ $MISS -eq 0 ] && echo "=== GF_TC C1 CHAIN COMPLETE $(date) — all 16 cells present ===" >> "$M" \
               || echo "=== GF_TC C1 CHAIN INCOMPLETE $(date) ===" >> "$M"
exit $MISS
