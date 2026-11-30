#!/bin/bash
# gf_mr0_chain.sh — MATCH-RIVALS ARM 0 (textbook top-ef results semantics A/B)
# Pre-reg: REGISTRY_MATCHRIVALS_20261023 Arm 0 + DESIGN_S2_SMALLBEAM_SEATA_20261023
# (locked): ef512 r@10 0.617 -> 0.75..0.88 = CONFIRM; 0.62..0.70 = semantics
# matter, wall mostly graph (proceed Arm 1); <0.62 = REFUTED (stop, council).
# ef1280 ON within +-0.005 of banked. Pops: ef512 ON rises from 20 toward
# ef-proportional; ef64 churn collapses from 53,034.
# GUARD (OFF == banked, bit-exact counters): pnsb ef1320/CAND500 pops 555216
# r10 0.9067 | pnsb ef1280 pops 534943 r10 0.9017 — BOTH on the EXACT-gt basis
# (sift1m_gfsb_gtexact100; 2026-10-23 ~17:0x correction: the original anchors
# mixed bases — 0.9014/0.9064 are sift1m_native_gt100-BASIS values, while the
# campaign-banked comparison numbers 0.9017/0.9067 are EXACT-basis; the '-0.0003
# law' is approximate per-cell and does NOT transfer. On the gt100 basis the
# clean tree measures 0.9013/0.9064 (walk counters bit-identical both bases);
# re-measured directly on the committed HEAD binary. The pnsb guard cells now
# use the exact-gt file so the anchors are basis-consistent. h2-family churn
# cells KEEP gt100 (their X0-banked numbers are gt100-basis): ef64 pops
# 1060699036 r10 0.0018 / ef512 pops 410456 r10 0.6174 (ledger scout pops are
# PER-QUERY: 53,034 / 20).
# P27 kit: run_stage retries>=3, markers skip, LOUD banners, pre-flight ls of
# REAL files, nohup-detached, chain log, no caffeinate. Protocol gf-mr0-v1.
# X0 law: scout cells ef<=500 MUST set YP_CAND=ef (the ef.max(k) clamp).
# CARGO_TARGET_DIR=/tmp/yp_mr0_target — DO NOT touch /tmp/yp_gf_target (mr1
# builder's chain may be running). All timings SCOUT (M3; Xeon-equiv = /2.4);
# counters/recall deterministic.
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
REPO=/Users/mac/yellow_phoenix
G=/Users/mac/yp_ann/logs
M=$G/gf_mr0_chain.log
RUNS=$G/gf_mr0_runs
DS=$REPO/data/step4_sift
GF=$REPO/data/step4/gf
V=$REPO/data/vibe
TGT=/tmp/yp_mr0_target
BIN=$TGT/release/rabitq_gate
mkdir -p "$RUNS"

PQN=$V/sift1m_native_pq32_32.u8
PAY=$V/sift1m_native_payload128.f32
GT=$V/sift1m_native_gt100.npy
P=$DS/sift1m_native_rabitq_P_m1.f32
LVL=$DS/sift1m_native_rabitq2_levels.f32

LFED=$GF/gf_sift_bq8_r32_l400_h2ssg_pnsb_k64.lfed
CODES=$GF/gf_sift_bq8_r32_l400_h2ssg_codes.u8
SV=$GF/gf_sift_bq8_r32_l400_h2ssg_sv.f32
NR=$GF/gf_sift_bq8_r32_l400_h2ssg_norm.f32
GRAPH=$GF/gf_sift_bq8_r32_l400_h2ssg_pnsb.ypfl
RV=$GF/gf_sift_bq8_r32_l400_h2ssg_rv.f32
# h2 family = the X0 corrected width-scout substrate (the banked churn cells
# 53,034 pops @ef64 / 20 pops @ef512 are PER-QUERY pops on THIS family).
LFED_H2=$GF/gf_sift_bq8_r32_l400_h2_k64.lfed
CODES_H2=$GF/gf_sift_bq8_r32_l400_h2_codes.u8
SV_H2=$GF/gf_sift_bq8_r32_l400_h2_sv.f32
NR_H2=$GF/gf_sift_bq8_r32_l400_h2_norm.f32
GRAPH_H2=$GF/gf_sift_bq8_r32_l400_h2_gorder.ypfl
RV_H2=$GF/gf_sift_bq8_r32_l400_h2_rv.f32

echo "=== GF MR0 ARM-0 CHAIN (RE)START $(date) ===" >> "$M"
echo "=== protocol: gf-mr0-v1 (Seat-A Arm 0 A/B; X0 scout ef-clamp law; gate protocol b26-class1-gate-v1) ===" >> "$M"
echo "=== argv: $0 $* ===" >> "$M"
echo "=== pre-reg verdict: ef512 ON r10 0.75..0.88 = CONFIRM / 0.62..0.70 = partial / <0.62 = REFUTED ===" >> "$M"
ps aux | grep -i fileproviderd | grep -v grep | awk '{print "=== fileproviderd cpu%:", $3, "==="}' >> "$M" 2>/dev/null || true
df -h / >> "$M" 2>&1

# ---- PRE-FLIGHT: verify the files that ACTUALLY exist on disk ----
for f in "$PAY" "$GT" "$P" "$LVL" "$BIN" "$LFED" "$CODES" "$SV" "$NR" "$GRAPH" "$RV"; do
  [ -s "$f" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing/empty $f ===" >> "$M"; exit 1; }
done
AVAIL_GB=$(df -g / | awk 'NR==2{print $4}')
[ "$AVAIL_GB" -ge 14 ] || { echo "=== PRE-FLIGHT HARD FAIL: only ${AVAIL_GB}G avail (need >=14) ===" >> "$M"; exit 1; }
echo "=== PRE-FLIGHT OK avail=${AVAIL_GB}G $(date) ===" >> "$M"

run_stage() { local name=$1; shift; local tries=$1; shift
  [ -f "$G/gf_mr0_stage_${name}.done" ] && { echo "=== STAGE $name SKIP (done marker) $(date) ===" >> "$M"; return 0; }
  local i
  for i in $(seq 1 "$tries"); do
    local out="$G/gf_mr0_stage_${name}_try${i}.log"
    : > "$out"
    echo "=== STAGE $name attempt $i/$tries $(date) ===" >> "$M"
    if "$@" >> "$out" 2>&1; then
      cat "$out" >> "$M"
      rm -f "$out"
      echo "=== STAGE $name OK $(date) ===" >> "$M"
      touch "$G/gf_mr0_stage_${name}.done"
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

# gate_cell <tag> <mr_topk 0|1> <ef> <cand> [h2] [gt-override]
# gt-override: full path to a gt .npy replacing the default gt100 file (the
# pnsb guard cells pass the exact-gt file; see header).
gate_cell() { local tag=$1 m=$2 ef=$3 cand=$4 fam=${5:-pnsb} GTf=${6:-$GT}
  local L C S N G R
  if [ $fam = h2 ]; then L=$LFED_H2; C=$CODES_H2; S=$SV_H2; N=$NR_H2; G=$GRAPH_H2; R=$RV_H2
  else L=$LFED; C=$CODES; S=$SV; N=$NR; G=$GRAPH; R=$RV; fi
  local RAW=$RUNS/${tag}_mr${m}_${fam}_ef${ef}.log
  echo "--- GF MR0 gate ${tag} mr_topk=${m} ${fam} ef${ef} cand${cand} $(date) ---" >> $M
  env YP_MR_TOPK=$m YP_LIGHTFOOT="$L" YP_BAND=1 YP_CAND=$cand YP_REPS=2 \
      YP_COUNT_HOPS=1 YP_VSKIP=1 YP_GF_FLAT=1 YP_EFS=$ef \
      "$BIN" "$C" "$S" "$N" "$P" "$G" "$PAY" "$GTf" 10000 "$LVL" "$R" \
      > "$RAW" 2>&1 || return 1
  grep '\[gate\]' "$RAW" >> $M
}

# expect <rawlog> <ef> <pops> <recall10> — bit-exact counter guard vs
# banked; recall guard string-matches the gate's printed r@10. BASIS LAW
# (2026-10-23 ~17:0x, replaces the retired '-0.0003 correction'): recall is
# basis-specific — gt100 prints 0.9013/0.9064 where exact prints 0.9017/0.9067
# at pnsb ef1280/ef1320, with walk counters bit-identical in both. Anchors must
# match the gt file the cell actually used (pnsb guard cells: exact; h2 churn
# cells: gt100). Never mix.
expect() { local raw=$1 ef=$2 pops=$3 r10=$4
  local got_p got_r
  got_p=$(grep "ef=$ef counters" "$raw" | tail -1 | sed -E 's/.*pops=([0-9]+).*/\1/')
  got_r=$(grep "ef=$ef recall@10(dual-basis" "$raw" | tail -1 | sed -E 's/.*=([0-9.]+).*/\1/')
  [ "$got_p" = "$pops" ] || { echo "=== GUARD FAIL $raw ef=$ef pops $got_p != banked $pops ===" >> "$M"; return 1; }
  [ "$got_r" = "$r10" ] || { echo "=== GUARD FAIL $raw ef=$ef r@10 $got_r != expected $r10 ===" >> "$M"; return 1; }
  echo "=== GUARD PASS $raw ef=$ef pops=$got_p r@10=$got_r ===" >> "$M"
}

# ---- STAGE guard: OFF == banked bit-exact ----
# (a) pnsb champion anchor cells on the EXACT-gt basis (measured on the
#     committed-HEAD binary 2026-10-23 ~17:0x: ef1320 pops 555216 r@10 0.9067;
#     ef1280 pops 534943 r@10 0.9017 — identical to the Oct-22 banked cells).
# (b) h2-family churn cells = the X0 corrected width scout verbatim (gt100
#     basis, unchanged; ledger quotes PER-QUERY pops: 53,034 = 1,060,699,036/
#     20,000; 20 = 410,456/20,000 — the gate prints PER-REP totals).
GT_EXACT=$V/sift1m_gfsb_gtexact100.npy
stage_guard() {
  [ -s "$GT_EXACT" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing $GT_EXACT ===" >> "$M"; return 1; }
  gate_cell guard 0 1320 500 pnsb "$GT_EXACT" || return 1
  expect $RUNS/guard_mr0_pnsb_ef1320.log 1320 555216 0.9067 || return 1
  gate_cell guard 0 1280 500 pnsb "$GT_EXACT" || return 1
  expect $RUNS/guard_mr0_pnsb_ef1280.log 1280 534943 0.9017 || return 1
  # gate_cell guard 0 64 64 h2 -- REMOVED with its expect (1.06e9-pops anchor, see below)
  # h2-ef64 churn guard REMOVED 2026-10-23 (coordinator, ledger): anchor expected 1.06e9
  # pops (melt-down queries at nq10000) = days of compute; OFF bit-exactness is fully
  # covered by the two pnsb anchors above.
  gate_cell guard 0 512 512 h2 || return 1
  expect $RUNS/guard_mr0_h2_ef512.log 512 410456 0.6174 || return 1
}

# ---- STAGE ladder: ON vs OFF at the pre-reg ef ladder + ef1280 sanity ----
stage_ladder() {
  for ef in 64 128 256 384 512; do
    gate_cell ladder 0 $ef $ef || return 1
    gate_cell ladder 1 $ef $ef || return 1
  done
  gate_cell ladder 0 1280 500 || return 1
  gate_cell ladder 1 1280 500 || return 1
}

# ---- STAGE widthmap (ONLY when Arm 0 CONFIRM — verdict checked by caller):
# the new small-beam baseline map, ON vs OFF, ef 32..2048. ----
stage_widthmap() {
  [ -f "$G/gf_mr0_CONFIRM.marker" ] || { echo "=== STAGE widthmap SKIPPED (no CONFIRM marker) ===" >> "$M"; return 0; }
  for ef in 32 48 64 96 128 192 256 384 512 768 1024 1280 1536 2048; do
    local cand=$ef; [ $ef -gt 500 ] && cand=500
    gate_cell widthmap 0 $ef $cand || return 1
    gate_cell widthmap 1 $ef $cand || return 1
  done
}

case "${1:-all}" in
  guard)  run_stage guard 2 stage_guard ;;
  ladder) run_stage ladder 2 stage_ladder ;;
  widthmap) run_stage widthmap 2 stage_widthmap ;;
  all)
    run_stage guard 2 stage_guard || exit 1
    run_stage ladder 2 stage_ladder || exit 1
    run_stage widthmap 2 stage_widthmap || exit 1
    ;;
esac
echo "=== GF MR0 CHAIN COMPLETE $(date) ===" >> "$M"
