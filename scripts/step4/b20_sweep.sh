#!/bin/bash
# B20 BURST-POPPING SWEEP (2026-10-18): the campaign's last mechanism
# experiment. Arms W in {8,32,128} (tau default 0.05, scan 64), nq200 paired
# same-session OFF (3 pairs per W) + nq1000 page-rate telemetry per arm.
# Guards (pre-registered): recall 0.9353 +/- 0.001 (absolute, vs gt) at every
# arm; hop/eval counters are TELEMETRY (walk shape changes by design).
# Machine NOISY (fileproviderd ~200%): all timings SCOUT; verdicts rest on
# deterministic counters + within-run contrasts + paired A/B medians.
# P27 kit: run_stage retries>=3, loud failures, artifact verification.
set -u
D=~/yp_ann/data/step4; V=~/yp_ann/data/vibe
BIN=/tmp/yp_prof_target/release/rabitq_gate
LOG=~/yp_ann/logs/b20_sweep_run.log
ARGS200="$D/rq2_codes_gorder.u8 $D/rabitq2_sv_gorder.f32 $D/rabitq_norm_gorder.f32 $D/rabitq_P_m1.f32 $D/yahoo_pq96_vamana_r64l200_f32build_gorder.ypfl $V/yahoo-minilm_payload256.f32 $V/yahoo-minilm_gt100.npy 200 $D/rabitq2_levels.f32 $D/rabitq2_rv_gorder.f32"
ARGS1000="${ARGS200/ 200 / 1000 }"
BASE_ENV="YP_TCOLOC=$D/rabitq2_ypt2_gorder.bin YP_BAND=1 YP_EFS=2048 YP_CAND=500 YP_REPS=1 YP_COUNT_HOPS=1 YP_PROF=1"

run_stage() { # name tries csv extra_env...
  local name=$1; local tries=$2; local csv=$3; shift 3
  local args=$ARGS200
  case "$name" in *1000*) args=$ARGS1000 ;; esac
  [ -n "$csv" ] && rm -f "$csv"
  for try in $(seq 1 "$tries"); do
    echo "=== ARM $name ===" >> "$LOG"
    echo "--- arm $name attempt $try $(date) ---" >> "$LOG"
    if [ -n "$csv" ]; then
      env YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026" \
          YP_SWEEP_LOG="$csv" $BASE_ENV "$@" \
          "$BIN" $args >> "$LOG" 2>&1
    else
      env YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026" \
          $BASE_ENV "$@" \
          "$BIN" $args >> "$LOG" 2>&1
    fi
    local rc=$?
    if [ $rc -eq 0 ] && { [ -z "$csv" ] || [ -s "$csv" ]; }; then
      echo "arm $name OK $(date) ${csv:+rows=$(wc -l < "$csv" | tr -d ' ')}" >> "$LOG"
      return 0
    fi
    echo "=== STAGE $name FAILED (rc=$rc, try $try) $(date) ===" >> "$LOG"
    sleep 120
  done
  echo "=== STAGE $name HARD FAIL after $tries attempts $(date) ===" >> "$LOG"
  return 1
}

echo "=== B20 BURST-POPPING SWEEP START $(date) ===" > "$LOG"
echo "=== CAVEAT: machine NOISY (fileproviderd ~200%); timings SCOUT; verdicts on counters+contrasts+paired A/B ===" >> "$LOG"
echo "=== PRE-REG: P1 page_hit>=15% @W>=32 | P2 same/cross>=1.3x | P3 paired walk<=-10% | KILL recall breach / page<5% all W / no W faster ===" >> "$LOG"

FAIL=0
# nq200 paired: OFF immediately before each W run (tight same-session pairs)
for W in 8 32 128; do
  for p in 1 2 3; do
    run_stage off_p$p  3 ""           || FAIL=1
    run_stage w${W}_p$p 3 "" YP_BURST_W=$W || FAIL=1
  done
done
# nq1000 page-rate telemetry (sweeper CSV on)
run_stage off1000_pre 3 ~/yp_ann/logs/b20_sweep_off1000_pre.csv || FAIL=1
run_stage w8_1000     3 ~/yp_ann/logs/b20_sweep_w8_1000.csv    YP_BURST_W=8  || FAIL=1
run_stage w32_1000    3 ~/yp_ann/logs/b20_sweep_w32_1000.csv   YP_BURST_W=32 || FAIL=1
run_stage w128_1000   3 ~/yp_ann/logs/b20_sweep_w128_1000.csv  YP_BURST_W=128 || FAIL=1

echo "=== B20 SWEEP DONE FAIL=$FAIL $(date) ===" >> "$LOG"
python3 ~/yp_ann/scripts/b20_burst.py "$LOG" ~/yp_ann/logs ~/yp_ann/logs/b20_analysis.txt
echo "=== B20 ANALYSIS WRITTEN $(date) ===" >> "$LOG"
