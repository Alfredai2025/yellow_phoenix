#!/bin/bash
# B27 JOINT CALIBRATION sweep — coordinate descent + joint refinement on the
# CURRENT champion stack (v2 fused records + banked kernel + vskip + YP_BAND=1).
# Bound by REGISTRY_CALIB_20261020.md. Sweeper on for finalists/stage-2.
# Gate: nq1000 reps2, paired interleaved vs incumbent, 2 pairs/cell (stage 1),
# 3 pairs/cell (stage 2). Recall floor 0.9316. Replacement rule: paired QPS
# better AND recall >= floor.
# P27 kit: pre-flight ls, per-stage retries (3x/120s), loud banners, markers,
# nohup-detached, argv+protocol logged by the gate itself, no caffeinate.
set -u
L=/Users/mac/yp_ann/logs
G=$L/b27_calib_chain.log
D=/Users/mac/yp_ann/data/step4
V=/Users/mac/yp_ann/data/vibe
TGT=/tmp/yp_calib_target
BIN=$TGT/release/rabitq_gate
GRAPH=$V/yahoo_dense_m_r64_a105_gorder.ypfl
RV=$D/rabitq2_rv_gorder_dense_m.f32
NR=$D/rabitq_norm_gorder_dense_m.f32
P=$D/rabitq_P_m1.f32
LV=$D/rabitq2_levels.f32
PAY=$V/yahoo-minilm_payload256.f32
GT=$V/yahoo-minilm_gt100.npy
R96=$D/rq2_codes_gorder_dense_m.u8
SV96=$D/rabitq2_sv_gorder_dense_m.f32
REC=$D/rq2_ypt5_dense_m_gorder.bin   # v2 fused records (champion default walk layout)
ARGS="$R96 $SV96 $NR $P $GRAPH $PAY $GT 1000 $LV $RV"

# default walk env (champion manifest); per-cell overrides applied by run_one
BASE_ENV=(YP_BAND=1 YP_EFS=2048 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1 YP_YPT3=$REC)

banner() { echo "=== $1 $(date) ===" >> "$G"; }

run_stage() { local name=$1; shift; local tries=$1; shift
  [ -f "$L/b27_calib_${name}.done" ] && { banner "STAGE $name SKIP (done)"; return 0; }
  local i
  for i in $(seq 1 "$tries"); do
    banner "STAGE $name attempt $i/$tries"
    if "$@" >> "$G" 2>&1; then
      banner "STAGE $name OK"; touch "$L/b27_calib_${name}.done"; return 0
    fi
    banner "STAGE $name FAILED attempt $i — backoff 120s"; sleep 120
  done
  banner "STAGE $name HARD FAIL — chain halts, loud"; return 1
}

# run_one <tag> <sweep_on 0|1> <overrides...>  (override "YP_VSKIP_UNSET" unsets vskip)
run_one() {
  local tag=$1; shift
  local sweep_on=$1; shift
  local sweep=/tmp/b27_calib_sweep_${tag}.csv
  rm -f "$sweep"
  {
    echo "--- CALIB RUN tag=$tag $(date) ---"
    echo "--- env: ${BASE_ENV[*]} overrides: $* ---"
  } >> "$G"
  local envargs=("${BASE_ENV[@]}")
  local extra=() unset_vskip=0
  local o
  for o in "$@"; do
    if [ "$o" = "YP_VSKIP_UNSET" ]; then unset_vskip=1; else extra+=("$o"); fi
  done
  if [ "$sweep_on" = "1" ]; then extra+=(YP_SWEEP_LOG=$sweep); fi
  local extra_exp=()
  [ ${#extra[@]} -gt 0 ] && extra_exp=("${extra[@]}")
  if [ "$unset_vskip" = "1" ]; then
    env -u YP_VSKIP "${envargs[@]}" ${extra_exp[@]+"${extra_exp[@]}"} "$BIN" $ARGS >> "$G" 2>&1
  else
    env "${envargs[@]}" ${extra_exp[@]+"${extra_exp[@]}"} "$BIN" $ARGS >> "$G" 2>&1
  fi
  local rc=$?
  if [ "$sweep_on" = "1" ] && [ ! -s "$sweep" ]; then
    banner "RUN $tag FAILED: sweep log missing"; return 1
  fi
  return $rc
}

# ---- stage guard: reproduce banked champion guard on the fresh binary ----
stage_guard() {
  banner "GUARD RUN incumbent (fresh prof-capable binary, default path)"
  run_one guard0 0 || return 1
  # extract the last gate line for ef=2048
  local line
  line=$(grep "recall=" "$G" | tail -1)
  echo "--- GUARD line: $line" >> "$G"
  local pops evals recall
  pops=$(echo "$line" | sed -n 's/.*hops=\([0-9]*\) edge_evals=\([0-9]*\) pruned.*/\1/p')
  evals=$(echo "$line" | sed -n 's/.*hops=\([0-9]*\) edge_evals=\([0-9]*\) pruned.*/\2/p')
  recall=$(echo "$line" | grep -o 'reps \[[0-9., ]*\]' | tr -d 'reps[] ,')
  echo "--- GUARD parsed: pops=$pops evals=$evals recall=$recall" >> "$G"
  if [ "$pops" != "133173" ] || [ "$evals" != "3097184" ]; then
    banner "GUARD HARD FAIL: expected pops=133173 evals=3097184, got pops=$pops evals=$evals — ENGINE DRIFT, STOP"
    return 1
  fi
  case "$recall" in
    *0.93656*) banner "GUARD PASS: pops/evals/recall reproduce banked guard" ;;
    *) banner "GUARD HARD FAIL: recall $recall != 0.93656 — ENGINE DRIFT, STOP"; return 1 ;;
  esac
}

# ---- stage 1: coordinate sweep, 2 interleaved pairs per cell ----
stage1() {
  # cell spec: "tag|sweep|overrides..."
  local cells=(
    "ef1024|0|YP_EFS=1024"
    "ef1536|0|YP_EFS=1536"
    "ef3072|0|YP_EFS=3072"
    "bm015|0|YP_BAND_M=0.15"
    "bm030|0|YP_BAND_M=0.30"
    "cand300|0|YP_CAND=300"
    "cand700|0|YP_CAND=700"
    "vskipoff|0|YP_VSKIP_UNSET"
  )
  local spec tag sweep ov pair
  for spec in "${cells[@]}"; do
    tag=${spec%%|*}; rest=${spec#*|}; sweep=${rest%%|*}; ov=${rest#*|}
    for pair in 1 2; do
      if [ $((pair % 2)) = 1 ]; then
        run_one "s1_${tag}_p${pair}a" "$sweep" $ov || return 1
        run_one "s1_inc_${tag}_p${pair}b" 0 || return 1
      else
        run_one "s1_inc_${tag}_p${pair}b" 0 || return 1
        run_one "s1_${tag}_p${pair}a" "$sweep" $ov || return 1
      fi
    done
    banner "CELL s1_$tag COMPLETE (2 pairs)"
  done
}

# ---- stage 2: joint top-2 per axis, 3 pairs per cell ----
# TOP2 is filled in by the coordinator after stage-1 analysis; default = champion axes.
stage2() {
  local cells=(${TOP2_CELLS:-})
  [ ${#cells[@]} -eq 0 ] && { banner "STAGE 2: no TOP2_CELLS provided — using champion-only identity cell"; cells=("incumbent"); }
  local spec tag pair
  for spec in "${cells[@]}"; do
    tag=$(echo "$spec" | tr ' =' '__')
    local ov=()
    if [ "$spec" != "incumbent" ]; then
      local kv
      for kv in $(echo "$spec" | tr ',' ' '); do ov+=("$kv"); done
    fi
    for pair in 1 2 3; do
      if [ $((pair % 2)) = 1 ]; then
        run_one "s2_${tag}_p${pair}a" 1 ${ov[@]+"${ov[@]}"} || return 1
        run_one "s2_inc_${tag}_p${pair}b" 1 || return 1
      else
        run_one "s2_inc_${tag}_p${pair}b" 1 || return 1
        run_one "s2_${tag}_p${pair}a" 1 ${ov[@]+"${ov[@]}"} || return 1
      fi
    done
    banner "CELL s2_$tag COMPLETE (3 pairs, sweeper on)"
  done
}

banner "B27 JOINT CALIBRATION CHAIN START argv=$*"
banner "protocol: b27-calib-v1 (coordinate descent + joint top-2; REGISTRY_CALIB_20261020)"
df -h / >> "$G"
# pre-flight: files that ACTUALLY feed the chain
for f in $BIN $GRAPH $RV $NR $P $LV $PAY $GT $R96 $SV96 $REC; do
  [ -s "$f" ] || { banner "PRE-FLIGHT HARD FAIL: missing $f"; exit 1; }
done
banner "PRE-FLIGHT OK $(date)"
run_stage guard 1 stage_guard   || exit 1
run_stage stage1 2 stage1       || exit 1
banner "STAGE1 COMPLETE — coordinator analysis picks TOP2 per axis before stage2"
if [ "${SKIP_STAGE2:-0}" != "1" ]; then
  run_stage stage2 2 stage2     || exit 1
fi
banner "B27 JOINT CALIBRATION CHAIN COMPLETE $(date)"
touch "$L/b27_calib_complete.marker"
