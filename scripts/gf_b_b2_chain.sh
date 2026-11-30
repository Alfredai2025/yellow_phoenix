#!/bin/bash
# gf_b2_chain.sh — TRACK B B-phase-2: GATE B2 (kernel) + GATE B3 (THE WALK
# KILL GATE) (2026-10-25, protocol gf-b-v1; pre-reg LOCKED
# MEASUREMENT_LEDGER.md ~05:2x + DESIGN_GF_B_KERNEL_20261025.md BEFORE any
# build; anti-circle rule 3; phase-1 verdict ledger ~07:4x).
#
# MISSION: B2 = the K1 M=4 int-gather batch kernel (SC2-c template, NEON +
# AVX2, the M f32 1/s_v epilogue BINDS) micro+fidelity (bar <= 25.5 ns/eval
# M3 = 1.5x the 2-bit 17ns; fidelity kernel==scalar EXACT >=20M dots).
# B3 = the walk kill gate: the M=4 walk (same chassis: MinHeap4/TopEf pools,
# staged 32-blocks, po ramp, SC2 int-key slotting with the per-rotation s_v
# epilogue) vs the banked champion (mode-4 + po=32, 140us, 0.9448), ef128 +
# ef64, nq10000 reps2 exact-gt, clean same-session pairs. BARS (locked):
# recall@10-dual >= 0.9425 AND walk_p50 < 140us -> else KILL (third strike:
# the codec family closes; the paper documents the variance-law verification
# as the result).
#
# PRE-REG PREDICTIONS (locked, ledger ~05:2x + design doc):
#   B2: 20-30 ns/eval M3 scout (bar <=25.5ns).
#   B3: recall 0.942..0.946 @ef128 (pooled parity, worst-per-query slightly
#       below, the walk's ef128 depth absorbs it); walk 125-140us (popcount
#       scoring saves ALU, the 92B factors row costs an extra touch per pop,
#       net wash-to-win). KILL: recall < 0.9425 or walk >= 140us.
#
# SILICON: M3 Pro* SCOUT (Xeon=M3/2.4) on every timing; macOS load ~2
# multi-session — verdict rests on same-session interleaved pairs.
# P27 kit: run_stage tries>=3 (build 2), done markers, LOUD banners,
# pre-flight ls of REAL files + 9G disk floor, nohup detached, per-chain log,
# argv+protocol logged. No caffeinate. Namespace gf_b; commits "gf_b:".
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
REPO=/Users/mac/yellow_phoenix
ANN=/Users/mac/yp_ann
G=$ANN/logs
M=$G/gf_b2_chain.log
RUNS=$G/gf_b2_runs
DS=$REPO/data/step4_sift
GF=$REPO/data/step4/gf
V=$REPO/data/vibe
GB=$ANN/data/gf_b
BIN=/tmp/yp_b_target/release/gf_b_walk
KBIN=/tmp/yp_b_target/release/gf_b_kernel
CBIN=/tmp/yp_b_target/release/rabitq_gate
mkdir -p "$RUNS"
trap 'echo "=== GF_B2 CHAIN TRAP EXIT/SIGNAL (exit=$?) $(date) ===" >> "$M"' EXIT TERM INT HUP

P=$GB/gf_b_P_m4.f32
PAY=$V/sift1m_native_payload128.f32
GT=$V/sift1m_gfsb_gtexact100.npy
QUERIES=$V/sift1m_gfsb_gtexact100.queries.f32
B_COD=$GB/gf_b_codes_m4.u8
B_SV=$GB/gf_b_sv_m4.f32
B_NR=$GB/gf_b_norm.f32
B_LFED=$GF/gf_sift_bq8_r32_l400_h2ssg_pnsb_k64.lfed
C_SV=$GF/gf_sift_bq8_r32_l400_h2ssg_sv.f32
C_RV=$GF/gf_sift_bq8_r32_l400_h2ssg_rv.f32
C_COD=$GF/gf_sift_bq8_r32_l400_h2ssg_codes.u8
C_NR=$GF/gf_sift_bq8_r32_l400_h2ssg_norm.f32
C_P=$DS/sift1m_native_rabitq_P_m1.f32
C_GR=$GF/gf_sift_bq8_r32_l400_h2ssg_pnsb.ypfl
C_LVL=$DS/sift1m_native_rabitq2_levels.f32
SC2ROWS=$GF/gf_sift_bq8_r32_l400_h2ssg_pnsb_k64.sc2rows

run_stage() { local name=$1; shift; local tries=$1; shift
  [ -f "$G/gf_b2_${name}.done" ] && { echo "=== STAGE $name SKIP (done marker) $(date) ===" >> "$M"; return 0; }
  local i
  for i in $(seq 1 "$tries"); do
    echo "=== STAGE $name attempt $i/$tries $(date) ===" >> "$M"
    if "$@" >> "$M" 2>&1; then
      echo "=== STAGE $name OK $(date) ===" >> "$M"
      touch "$G/gf_b2_${name}.done"
      return 0
    fi
    echo "=== STAGE $name FAILED attempt $i $(date) — backoff 120s ===" >> "$M"
    sleep 120
  done
  echo "=== STAGE $name HARD FAIL $(date) — chain halts loud ===" >> "$M"
  return 1
}

echo "=== GF_B2 CHAIN (RE)START $(date) ===" >> "$M"
echo "=== protocol: gf-b-v1 B-phase-2 | B2 K1 kernel gate + B3 WALK KILL GATE | M=4 ONLY | bars: recall>=0.9425 AND walk<140us | kill = codec family closes (third strike) ===" >> "$M"
echo "=== argv: $0 $* | bins: $KBIN $BIN $CBIN ===" >> "$M"
echo "=== PRE-REG (locked ~05:2x + design doc, before launch): B2 20-30ns (bar 25.5) | B3 recall 0.942..0.946, walk 125-140us | KILL recall<0.9425 or walk>=140us ===" >> "$M"
echo "=== machine-quiet witness: $(uptime) ===" >> "$M"

# ---- PRE-FLIGHT: files that ACTUALLY exist (P27 amendment: ls the real ones)
for f in "$KBIN" "$BIN" "$CBIN" "$B_COD" "$B_SV" "$B_NR" "$P" "$B_LFED" "$PAY" "$GT" "$QUERIES" \
         "$C_SV" "$C_RV" "$C_COD" "$C_NR" "$C_P" "$C_GR" "$C_LVL" "$SC2ROWS"; do
  [ -s "$f" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing/empty $f ===" >> "$M"; exit 1; }
done
[ -f "$SC2ROWS.done" ] || { echo "=== PRE-FLIGHT HARD FAIL: sc2rows .done missing (SC2-0 freeze integrity) ===" >> "$M"; exit 1; }
AVAIL=$(df -g / | awk 'NR==2{print $4}')
echo "=== PRE-FLIGHT disk avail ${AVAIL}G (floor 9G) ===" >> "$M"
[ "$AVAIL" -lt 9 ] && { echo "=== PRE-FLIGHT HARD FAIL: disk < 9G ===" >> "$M"; exit 1; }
echo "=== PRE-FLIGHT OK $(date) ===" >> "$M"

# ---- STAGE b2gate: the kernel micro+fidelity gate (nq=8 x 2.6M evals)
stage_b2gate() {
  local RAW=$RUNS/b2_kernel_m3.log
  [ -f "$RAW" ] && return 0
  env GF_B_STAGE=B2 "$KBIN" "$B_COD" "$B_SV" "$B_NR" "$P" "$QUERIES" 8 2600000 > "$RAW" 2>&1 || return 1
  grep '\[gate\]' "$RAW" >> "$M"
}
run_stage b2gate 2 stage_b2gate || exit 1

# ---- STAGE pairs: the B3 kill gate, same-session interleaved clean pairs.
# Champion = rabitq_gate mode-4 + po=32 (banked config) at ef==CAND cells;
# B = gf_b_walk at the same cells. Order interleaves champ/B twice (the
# clean-pair arbiter).
gate_champ() { local tag=$1; shift
  local RAW=$RUNS/${tag}.log
  [ -f "$RAW" ] && return 0
  echo "--- GF_B2 champ gate ${tag} $(date) ---" >> "$M"
  env "$@" YP_LIGHTFOOT="$B_LFED" YP_BAND=1 YP_VSKIP=1 YP_GF_FLAT=1 \
      YP_MR_TOPK=1 YP_REPS=2 YP_CORE=4 YP_SC2_ROWS="$SC2ROWS" \
      "$CBIN" "$C_COD" "$C_SV" "$C_NR" "$C_P" "$C_GR" "$PAY" "$GT" 10000 "$C_LVL" "$C_RV" > "$RAW" 2>&1 || return 1
  grep '\[gate\]' "$RAW" >> "$M"
}
gate_b() { local tag=$1; shift
  local RAW=$RUNS/${tag}.log
  [ -f "$RAW" ] && return 0
  echo "--- GF_B2 B gate ${tag} $(date) ---" >> "$M"
  env "$@" YP_BAND=1 YP_DUMP_RES=1 \
      "$BIN" "$B_COD" "$B_SV" "$B_NR" "$P" "$B_LFED" "$PAY" "$GT" "$C_SV" "$C_RV" 10000 142657 > "$RAW" 2>&1 || return 1
  grep -E '\[gate\]|gf_b' "$RAW" >> "$M"
}
stage_pairs() {
  # ef128 cell (CAND=128), two interleaved rounds
  gate_champ champ128_r1 YP_GF_PFPO=32 YP_CAND=128 YP_EFS=128 || return 1
  gate_b     b128_r1     YP_GF_PFPO=32 YP_CAND=128 YP_EFS=128 || return 1
  gate_champ champ128_r2 YP_GF_PFPO=32 YP_CAND=128 YP_EFS=128 || return 1
  gate_b     b128_r2     YP_GF_PFPO=32 YP_CAND=128 YP_EFS=128 || return 1
  # ef64 cell (CAND=64)
  gate_champ champ64_r1 YP_GF_PFPO=32 YP_CAND=64 YP_EFS=64 || return 1
  gate_b     b64_r1     YP_GF_PFPO=32 YP_CAND=64 YP_EFS=64 || return 1
  gate_champ champ64_r2 YP_GF_PFPO=32 YP_CAND=64 YP_EFS=64 || return 1
  gate_b     b64_r2     YP_GF_PFPO=32 YP_CAND=64 YP_EFS=64 || return 1
}
run_stage pairs 2 stage_pairs || exit 1

# ---- STAGE guard: extract the pair table + the kill verdict
rec10_of() { grep 'recall@10(dual' "$1" | tail -1 | sed -E 's/.*=([0-9.]+) .*/\1/'; }
rec10band_of() { grep 'UNSOUND-CERT band' "$1" | tail -1 | sed -E 's/.*recall@10\(dual\)=([0-9.]+).*/\1/'; }
rec_of()   { grep 'recall=' "$1" | tail -1 | sed -E 's/.*recall=([0-9.]+).*/\1/'; }
wp50_of()  { grep 'recall=' "$1" | tail -1 | sed -E 's/.*walk_p50=([0-9.]+)us.*/\1/'; }
pops_of()  { grep 'counters:' "$1" | tail -1 | sed 's/.*pops=\([0-9]*\).*/\1/'; }
evals_of() { grep 'counters:' "$1" | tail -1 | sed 's/.*edge_evals=\([0-9]*\).*/\1/'; }

stage_guard() {
  echo "=== GUARD G-B2: kernel gate ===" >> "$M"
  grep -E 'FIDELITY|TIMING|VERDICT B2' $RUNS/b2_kernel_m3.log >> "$M"
  local cb
  cb=$(grep 'VERDICT B2' $RUNS/b2_kernel_m3.log | tail -1)
  [[ "$cb" == *"PASS | fidelity EXACT"* ]] \
    || { echo "=== GUARD FAIL B2: $cb ===" >> "$M"; return 1; }
  # B determinism: RESDUMP streams of the two rounds bit-identical
  if diff <(grep RESDUMP $RUNS/b128_r1.log) <(grep RESDUMP $RUNS/b128_r2.log) > /dev/null; then
    echo "=== GUARD G-resdump PASS: b128 rounds bit-identical ($(grep -c RESDUMP $RUNS/b128_r1.log) lines) ===" >> "$M"
  else
    echo "=== GUARD FAIL G-resdump: b128 round1 != round2 ===" >> "$M"; return 1
  fi
  # the pair tables
  local wca wcb wba wbb rba rbb pca pcb pea peb
  wca=$(wp50_of $RUNS/champ128_r1.log); wcb=$(wp50_of $RUNS/champ128_r2.log)
  wba=$(wp50_of $RUNS/b128_r1.log);     wbb=$(wp50_of $RUNS/b128_r2.log)
  rba=$(rec10band_of $RUNS/b128_r1.log); rbb=$(rec10band_of $RUNS/b128_r2.log)
  pca=$(rec10_of $RUNS/champ128_r1.log);pcb=$(rec10_of $RUNS/champ128_r2.log)
  pea=$(evals_of $RUNS/b128_r1.log);    peb=$(evals_of $RUNS/b128_r2.log)
  echo "=== GUARD G-pair ef128 (M3 SCOUT*): champ ${wca}/${wcb}us rec10 ${pca}/${pcb} | B ${wba}/${wbb}us rec10 ${rba}/${rbb} evals ${pea}/${peb} ===" >> "$M"
  awk "BEGIN{
    wc=($wca+$wcb)/2; wb=($wba+$wbb)/2; rc=($pca+$pcb)/2; rb=($rba+$rbb)/2;
    printf \"=== PAIR ef128 means: champ %.1fus rec10 %.4f | B %.1fus rec10 %.4f ===\n\", wc, rc, wb, rb
    kill=\"\";
    if (rb < 0.9425) kill = kill \" RECALL<0.9425\";
    if (wb >= 140.0) kill = kill \" WALK>=140us\";
    if (kill == \"\") printf \"=== VERDICT B3 ef128: WIN (both bars pass) ===\n\";
    else printf \"=== VERDICT B3 ef128: KILL —%s (codec family closes per pre-reg, third strike) ===\n\", kill
  }" >> "$M"
  # ef64 secondary cell
  local w64a w64b wb64a wb64b rb64a rb64b
  w64a=$(wp50_of $RUNS/champ64_r1.log); w64b=$(wp50_of $RUNS/champ64_r2.log)
  wb64a=$(wp50_of $RUNS/b64_r1.log);    wb64b=$(wp50_of $RUNS/b64_r2.log)
  rb64a=$(rec10band_of $RUNS/b64_r1.log); rb64b=$(rec10band_of $RUNS/b64_r2.log)
  echo "=== GUARD G-pair ef64 (secondary): champ ${w64a}/${w64b}us | B ${wb64a}/${wb64b}us rec10 ${rb64a}/${rb64b} ===" >> "$M"
  # B clean-leg recall (the honest codec-quality arbiter, untimed)
  grep 'CLEAN' $RUNS/b128_r1.log | tail -1 >> "$M"
}
run_stage guard 2 stage_guard || exit 1

echo "=== GF_B2 CHAIN COMPLETE $(date) — all stages OK ===" >> "$M"
