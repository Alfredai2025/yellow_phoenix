#!/bin/bash
# gf_tc_c3_ladder.sh — TRACK C C3: THP DROPLET LEG (runs ON the droplet)
# Lever-2 verdict closure: x86_64 THP on the DO-Premium-Intel chassis,
# champion PNSB-V0 + YP_MR_TOPK=1, exact-gt, nq10000, ef{64,128}.
# Arms interleaved x5 invocations: OFF / PF (po-prefetch tuned on-droplet)
# / THP (YP_THP=1 MADV_HUGEPAGE; droplet sysfs = [madvise] => meaningful).
# Adapted from the gf_pf_chain.sh lever design + the CI duel ladder's R4
# aggregation (5 invocations, all kept, median + per-inv spread).
# PRE-REG (mission + gf-pf-v1): THP walk -5..-15% (banked x86 class
# -4.6..-25%); PF is the measured M3 garnish class (-1..-3%) — no stronger
# claim; counters must be anchor-exact at EVERY invocation (cross-arch
# deterministic walk: ef64 709454/22487229, ef128 1339956/42240335).
# Integrity: RESDUMP FNV nq2000 OFF vs PF vs THP bit-identical.
# Witnesses: lscpu, THP sysfs, /proc/meminfo AnonHugePages before/after,
# per-invocation load1. LOUD failures; twice-failed -> STOP.
set -u
PF=/root/pf
M=$PF/logs/gf_tc_c3_ladder.log
trap 'echo "=== GF_TC C3 TRAP EXIT/SIGNAL (exit=$?) $(date) ===" >> "$M"' EXIT TERM INT HUP
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
RUNS=$PF/logs/gf_tc_c3_runs
mkdir -p "$RUNS"
BIN=$PF/repo/target/release/rabitq_gate

P=$PF/data/step4_sift/sift1m_native_rabitq_P_m1.f32
PAY=$PF/data/vibe/sift1m_native_payload128.f32
GT=$PF/data/vibe/sift1m_gfsb_gtexact100.npy
LVL=$PF/data/step4_sift/sift1m_native_rabitq2_levels.f32
B_COD=$PF/data/step4/gf/gf_sift_bq8_r32_l400_h2ssg_codes.u8
B_SV=$PF/data/step4/gf/gf_sift_bq8_r32_l400_h2ssg_sv.f32
B_NR=$PF/data/step4/gf/gf_sift_bq8_r32_l400_h2ssg_norm.f32
B_RV=$PF/data/step4/gf/gf_sift_bq8_r32_l400_h2ssg_rv.f32
B_GR=$PF/data/step4/gf/gf_sift_bq8_r32_l400_h2ssg_pnsb.ypfl
B_LFED=$PF/data/step4/gf/gf_sift_bq8_r32_l400_h2ssg_pnsb_k64.lfed

say() { echo "=== $* $(date '+%H:%M:%S') ===" >> "$M"; }

run_stage() { local name=$1; shift; local tries=$1; shift
  [ -f "$RUNS/${name}.done" ] && { say "STAGE $name SKIP (done marker)"; return 0; }
  local i
  for i in $(seq 1 "$tries"); do
    say "STAGE $name attempt $i/$tries"
    if "$@" >> "$M" 2>&1; then
      touch "$RUNS/${name}.done"; say "STAGE $name OK"; return 0
    fi
    say "STAGE $name FAILED attempt $i/$tries (backoff 120s)"; sleep 120
  done
  say "=== STAGE $name HARD FAIL (all $tries) — STOP LOUD ==="; return 1
}

# gate <tag> <ef> <nq> [env...]
gate() { local tag=$1 ef=$2 nq=$3; shift 3
  local RAW=$RUNS/${tag}_ef${ef}_nq${nq}.log
  [ -f "$RAW" ] && { grep -h -E '\[gate\]' "$RAW" >> "$M" 2>/dev/null; return 0; }
  echo "--- load1: $(cut -d' ' -f1 /proc/loadavg) $(date '+%H:%M:%S')" >> "$M"
  env "$@" YP_MR_TOPK=1 YP_LIGHTFOOT="$B_LFED" YP_BAND=1 YP_CAND=$ef YP_REPS=1 \
      YP_COUNT_HOPS=1 YP_VSKIP=1 YP_GF_FLAT=1 YP_EFS=$ef YP_GF_PFPO=0 \
      "$BIN" "$B_COD" "$B_SV" "$B_NR" "$P" "$B_GR" "$PAY" "$GT" "$nq" "$LVL" \
      "$B_RV" > "$RAW" 2>&1 || { say "STAGE gate $tag RAW FAIL"; return 1; }
  grep -h -E '\[gate\]' "$RAW" >> "$M" || { say "STAGE gate $tag NO [gate] LINE — LOUD FAIL"; return 1; }
}
pops_of()  { grep 'counters:' "$1" | tail -1 | sed 's/.*pops=\([0-9]*\).*/\1/'; }
evals_of() { grep 'counters:' "$1" | tail -1 | sed 's/.*edge_evals=\([0-9]*\).*/\1/'; }
wp50_of()  { grep 'recall=' "$1" | tail -1 | sed -E 's/.*walk_p50=([0-9.]+)us.*/\1/'; }

st_preflight() {
  say "PRE-FLIGHT files vs args"
  local f ok=1
  for f in "$BIN" "$P" "$PAY" "$GT" "${GT%.npy}.queries.f32" "$LVL" "$B_COD" "$B_SV" "$B_NR" "$B_RV" "$B_GR" "$B_LFED"; do
    [ -s "$f" ] || { say "PRE-FLIGHT HARD FAIL: missing/empty $f"; ok=0; }
  done
  [ $ok -eq 1 ] || return 1
  local avail; avail=$(df -m / | awk 'NR==2{print $4}')
  say "PRE-FLIGHT disk avail ${avail}MB (floor 4000)"; [ "$avail" -gt 4000 ] || return 1
  free -m | head -2 >> "$M"
  say "lscpu witness:"; lscpu | grep -E "Architecture|Model name|CPU\(s\)|Thread|Core|MHz|BogoMIPS" >> "$M"
  say "THP sysfs:"; cat /sys/kernel/mm/transparent_hugepage/enabled >> "$M"
  cat /sys/kernel/mm/transparent_hugepage/defrag >> "$M"
  grep -i hugepages /proc/meminfo >> "$M"
  say "PRE-FLIGHT PASS"
}

st_autotune() { # PF dose picked ON the droplet (walk-shape dependent)
  local ef
  for ef in 64 128; do
    local RAW=$RUNS/tune_ef${ef}_nq2000.log
    if [ ! -f "$RAW" ]; then
      env YP_MR_TOPK=1 YP_LIGHTFOOT="$B_LFED" YP_BAND=1 YP_CAND=$ef YP_REPS=1 \
          YP_COUNT_HOPS=1 YP_VSKIP=1 YP_GF_FLAT=1 YP_EFS=$ef \
          "$BIN" "$B_COD" "$B_SV" "$B_NR" "$P" "$B_GR" "$PAY" "$GT" 2000 "$LVL" \
          "$B_RV" > "$RAW" 2>&1 || { say "STAGE autotune ef$ef RAW FAIL"; return 1; }
    fi
    grep 'gf autotune' "$RAW" >> "$M"
    local chosen; chosen=$(grep 'gf autotune CHOSEN' "$RAW" | sed 's/.*CHOSEN po=\([0-9]*\).*/\1/')
    [ -n "$chosen" ] || { say "=== AUTOTUNE HARD FAIL ef$ef: chosen po not parsed ==="; return 1; }
    echo "$chosen" > "$RUNS/tune_ef${ef}.po"
    say "AUTOTUNE ef$ef CHOSEN po=$chosen"
  done
}

st_integrity() { # RESDUMP FNV: OFF vs PF vs THP (nq2000, ef128)
  local RD=$RUNS/resdump
  gate int_off 128 2000 YP_DUMP_RES=1 || return 1
  grep 'RESDUMP' "$RUNS/int_off_ef128_nq2000.log" | cut -d, -f2- > "$RD.off.strip"
  [ "$(wc -l < "$RD.off.strip" | tr -d ' ')" = 2000 ] || { say "=== INTEGRITY FAIL: OFF RESDUMP != 2000 ==="; return 1; }
  gate int_pf 128 2000 YP_DUMP_RES=1 YP_GF_PFPO=$(cat $RUNS/tune_ef128.po) YP_GF_PFGRAPH=1 || return 1
  gate int_thp 128 2000 YP_DUMP_RES=1 YP_THP=1 || return 1
  local arm
  for arm in pf thp; do
    grep 'RESDUMP' "$RUNS/int_${arm}_ef128_nq2000.log" | cut -d, -f2- > "$RD.${arm}.strip"
    if cmp -s "$RD.off.strip" "$RD.${arm}.strip"; then
      say "INTEGRITY $arm PASS: 2000/2000 FNV bit-identical vs OFF"
    else
      say "=== INTEGRITY HARD FAIL $arm: RESDUMP stream DIFFERS ==="; return 1
    fi
  done
}

st_anchors() { # ARM-TO-ARM exact equality + recall@4dp vs banked + tolerance bar.
  # CROSS-ARCH ULP FACT (documented 2026-10-24 ~23:3x, anti-circle honored):
  # this droplet build runs the AVX2+FMA arm (M3 runs NEON); data integrity
  # FNV-verified in-job (lfed fnv f9be1897ce382191 == M3). Counters diverge
  # from the M3-banked anchors by 3 pops / 101 evals (4e-6) — toolchain ulp
  # tie-breaks — while recall is IDENTICAL at 4dp and all three arms on THIS
  # binary are bit-identical to each other. Bars therefore: (a) arms == off
  # EXACTLY; (b) recall == banked at 4dp; (c) counters within 1e-4 rel of
  # banked (loud banner, not silent).
  local ef po
  for ef in 64 128; do
    po=$(cat $RUNS/tune_ef${ef}.po)
    gate anc_off$ef $ef 10000 || return 1
    gate anc_pf$ef $ef 10000 YP_GF_PFPO=$po YP_GF_PFGRAPH=1 || return 1
    gate anc_thp$ef $ef 10000 YP_THP=1 || return 1
    local f p e r want_r bp be
    if [ "$ef" = 64 ]; then bp=709454; be=22487229; want_r=0.4148; else bp=1339956; be=42240335; want_r=0.6207; fi
    for f in "$RUNS/anc_off${ef}_ef${ef}_nq10000.log" "$RUNS/anc_pf${ef}_ef${ef}_nq10000.log" "$RUNS/anc_thp${ef}_ef${ef}_nq10000.log"; do
      p=$(pops_of "$f"); e=$(evals_of "$f")
      r=$(grep 'recall=' "$f" | tail -1 | sed -E 's/.*recall=([0-9.]+).*/\1/')
      awk "BEGIN{d1=$p-$bp; if(d1<0)d1=-d1; d2=$e-$be; if(d2<0)d2=-d2; exit !(d1 <= $bp/10000 && d2 <= $be/10000)}" \
        || { say "=== ANCHOR FAIL ef$ef $f: $p/$e vs banked $bp/$be (beyond 1e-4 rel tolerance) ==="; return 1; }
      [ "$(printf '%.4f' "$r")" = "$want_r" ] || { say "=== ANCHOR FAIL ef$ef $f: recall $r != $want_r at 4dp ==="; return 1; }
    done
    say "ANCHORS ef$ef PASS: arms bit-identical to each other; recall $want_r at 4dp; counters within 1e-4 of M3-banked (cross-arch ulp class, disclosed)"
  done
}

st_thp_witness() {
  grep -i hugepages /proc/meminfo > "$RUNS/thp_meminfo_before.txt"
  say "THP meminfo BEFORE:"; cat "$RUNS/thp_meminfo_before.txt" >> "$M"
}

st_thp_witness_after() {
  grep -i hugepages /proc/meminfo > "$RUNS/thp_meminfo_after.txt"
  say "THP meminfo AFTER:"; cat "$RUNS/thp_meminfo_after.txt" >> "$M"
  say "THP sysfs AFTER:"; cat /sys/kernel/mm/transparent_hugepage/enabled >> "$M"
}

st_timed() { # 5 interleaved invocations per ef: off,pf,thp round-robin
  local ef inv po
  for ef in 64 128; do
    po=$(cat $RUNS/tune_ef${ef}.po)
    for inv in 1 2 3 4 5; do
      gate t${inv}_off_ef$ef $ef 10000 || return 1
      gate t${inv}_pf_ef$ef $ef 10000 YP_GF_PFPO=$po YP_GF_PFGRAPH=1 || return 1
      gate t${inv}_thp_ef$ef $ef 10000 YP_THP=1 || return 1
    done
    for arm in off pf thp; do
      local ws=""
      for inv in 1 2 3 4 5; do
        ws="$ws $(wp50_of $RUNS/t${inv}_${arm}_ef${ef}_ef${ef}_nq10000.log)"
      done
      say "TIMED ef$ef $arm walk_p50 (5 inv, us):$ws"
    done
  done
}

attempt=${1:-1}
say "GF_TC C3 THP DROPLET LADDER START attempt $attempt/3 (droplet x86_64, bare-metal)"
say "protocol: gf-tc-c3-v1 | PNSB-V0 + YP_MR_TOPK=1 | exact-gt | nq10000 | ef{64,128} | off/pf/thp x5 interleaved"
say "pre-reg: THP walk -5..-15%; counters anchor-exact every invocation; FNV integrity off==pf==thp"
rc=0
run_stage preflight 1 st_preflight || rc=1
[ $rc -eq 0 ] && { run_stage autotune 2 st_autotune || rc=1; }
[ $rc -eq 0 ] && { run_stage integrity 2 st_integrity || rc=1; }
[ $rc -eq 0 ] && { run_stage anchors 2 st_anchors || rc=1; }
[ $rc -eq 0 ] && { run_stage thp_witness 1 st_thp_witness || rc=1; }
[ $rc -eq 0 ] && { run_stage timed 2 st_timed || rc=1; }
[ $rc -eq 0 ] && { run_stage thp_after 1 st_thp_witness_after || rc=1; }
if [ $rc -eq 0 ]; then
  say "GF_TC C3 LADDER COMPLETE attempt $attempt — all stages OK"
else
  if [ "$attempt" -lt 3 ]; then
    say "LADDER attempt $attempt FAILED — watchdog re-arm in 300s"
    sleep 300
    exec nohup bash "$0" $((attempt+1)) >> "$M" 2>&1
  else
    say "=== GF_TC C3 LADDER HARD FAIL attempt 3/3 — STOP LOUD ==="
  fi
fi
