#!/bin/bash
# gf_b_chain.sh — TRACK B (gf_b namespace) B-phase-1: packer + B1 fidelity gate
# (2026-10-25 ~06:5x; protocol gf-b-v1; pre-reg LOCKED MEASUREMENT_LEDGER.md
# ~05:2x 2026-10-25 — B1 pearson>=0.94 @<=64B; B2/B3 bind later phases).
# Chain STOPS at the fidelity verdict: NO kernel build here (B-phase-2 arms
# only after B1 passes). SCOUT/analysis grade; fidelity is machine-independent.
# P27 kit: run_stage tries>=3 (pack/fidelity >=2), watchdog <=3 w/ 300s
# restarts + done markers, LOUD failures only, pre-flight ls of REAL files +
# >=9G disk floor, nohup-detached, per-chain log, trap EXIT. No caffeinate.
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
ANN=/Users/mac/yp_ann
REPO=/Users/mac/yellow_phoenix
G=$ANN/logs
M=$G/gf_b_trackb_chain.log
OUT=$ANN/data/gf_b
mkdir -p "$OUT" /tmp/yp_b_target
touch "$M"
trap 'echo "=== GF_B TRACK-B CHAIN TRAP EXIT/SIGNAL (exit=$?) $(date) ===" >> "$M"' EXIT TERM INT HUP

PAY=$ANN/data/payload_sift.f32
QUERIES=$REPO/data/vibe/sift1m_gfsb_gtexact100.queries.f32
A_COD=$REPO/data/step4_sift/sift1m_native_rabitq2_codes_m1.u8
A_LVL=$REPO/data/step4_sift/sift1m_native_rabitq2_levels.f32
A_SV=$REPO/data/step4_sift/sift1m_native_rabitq2_sv_m1.f32
A_P=$REPO/data/step4_sift/sift1m_native_rabitq_P_m1.f32

run_stage() { local name=$1; shift; local tries=$1; shift
  [ -f "$G/gf_b_stage_${name}.done" ] && { echo "=== STAGE $name SKIP (done marker) $(date) ===" >> "$M"; return 0; }
  local i
  for i in $(seq 1 "$tries"); do
    echo "=== STAGE $name attempt $i/$tries $(date) ===" >> "$M"
    if "$@" >> "$M" 2>&1; then
      echo "=== STAGE $name OK $(date) ===" >> "$M"
      touch "$G/gf_b_stage_${name}.done"
      return 0
    fi
    echo "=== STAGE $name FAILED attempt $i $(date) — backoff 120s ===" >> "$M"
    sleep 120
  done
  echo "=== STAGE $name HARD FAIL $(date) — chain halts loud ===" >> "$M"
  return 1
}

say() { echo "=== $* $(date '+%H:%M:%S') ===" >> "$M"; }

# --- pre-flight: REAL files on disk vs args + disk floor (P27 amendment) ---
say "PRE-FLIGHT: ls real files + disk floor 9G"
ok=1
for f in "$PAY" "$QUERIES" "$A_COD" "$A_LVL" "$A_SV" "$A_P" \
         "$ANN/scripts/gf_b_pack.py" "$ANN/scripts/gf_b_fidelity.py" "$ANN/scripts/gf_b_fnv.rs"; do
  if [ ! -f "$f" ]; then echo "=== PRE-FLIGHT MISSING: $f ===" >> "$M"; ok=0; fi
done
[ "$(stat -f%z "$PAY")" = "512000000" ] || { echo "=== PRE-FLIGHT payload size mismatch ===" >> "$M"; ok=0; }
[ "$(stat -f%z "$QUERIES")" = "5120000" ] || { echo "=== PRE-FLIGHT queries size mismatch ===" >> "$M"; ok=0; }
free_g=$(df -g /Users/mac | tail -1 | awk '{print $4}')
echo "PRE-FLIGHT disk free ${free_g}G (floor 9G)" >> "$M"
[ "$free_g" -ge 9 ] || { echo "=== PRE-FLIGHT DISK FLOOR FAIL ===" >> "$M"; ok=0; }
uname -a >> "$M" 2>&1
sysctl -n machdep.cpu.brand_string >> "$M" 2>&1
[ $ok -eq 1 ] || { echo "=== PRE-FLIGHT HARD FAIL — chain halts ===" >> "$M"; exit 1; }
say "PRE-FLIGHT OK"

attempt_chain() {
  run_stage fnvhelper 2 rustc -O -o /tmp/yp_b_target/gf_b_fnv "$ANN/scripts/gf_b_fnv.rs" || return 1
  run_stage pack 2 python3 "$ANN/scripts/gf_b_pack.py" || return 1
  if [ -f "$G/gf_b_stage_fnv_codes.done" ]; then
    say "STAGE fnv_codes SKIP (done marker)"
  else
    echo "=== STAGE fnv_codes $(date) ===" >> "$M"
    /tmp/yp_b_target/gf_b_fnv "$OUT"/gf_b_codes_m{2,3,4}.u8 >> "$M" 2>&1 \
      && { touch "$G/gf_b_stage_fnv_codes.done"; echo "=== STAGE fnv_codes OK $(date) ===" >> "$M"; } \
      || { echo "=== STAGE fnv_codes HARD FAIL $(date) ===" >> "$M"; return 1; }
  fi
  run_stage fidelity 2 python3 "$ANN/scripts/gf_b_fidelity.py" || return 1
  say "TRACK B B-PHASE-1 CHAIN COMPLETE"
}

for a in 1 2 3; do
  say "CHAIN TOP-LEVEL ATTEMPT $a/3"
  if attempt_chain; then
    echo "=== GF_B TRACK-B B-PHASE-1 COMPLETE $(date) ===" >> "$M"
    exit 0
  fi
  say "CHAIN ATTEMPT $a FAILED — watchdog restart in 300s"
  sleep 300
done
echo "=== GF_B TRACK-B CHAIN WATCHDOG EXHAUSTED (3 attempts) — HARD FAIL $(date) ===" >> "$M"
exit 1
