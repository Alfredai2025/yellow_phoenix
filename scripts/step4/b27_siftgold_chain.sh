#!/bin/bash
# B27 SIFTGOLD — SIFT-1M degree sweep on the PADDED engine (REGISTRY_SIFTGOLD_20261021).
# NATIVEd verdict (2026-10-21) exonerated padding: padded-384 estimator has HIGHER
# fidelity (6 vs 2 bits/real-dim) -> sweep runs on the EXISTING padded sift1m pipeline
# artifacts. R64 champion (sift1m_dense_r64_a105_gorder.ypfl, copied yahoo recipe) exists.
#
# SWEEP: vamana R in {16,24,32} (L200 a1.05 f32, pq96 build space, padded payload384),
# gorder (hardcoded outputs renamed in wrapper, b22 pattern), LIGHTFOOT k64 edges,
# then GATE at the bar area: ef {2048,2560,3072} x 1 pass -> per-R lowest ef clearing
# recall>=0.90 -> 2 more passes at that ef (3 passes total = 3-pair rigor, YP_REPS=2 each).
# If no ef clears 0.90 for an R: loud BELOW-BAR banner, extra passes at ef3072 anyway.
#
# R30 CONFIRMATION (2026-10-21 post-sweep): the bowl fitter named the vertex R~=30,
# ef2560 (all three sweep R's cleared 0.90 at ef2560; U-minimum near R30). Per the
# chain's registered rule, confirm with a full build at R=30: vamana (L200 a1.05 f32,
# padded engine) -> gorder -> LIGHTFOOT k64 -> gates at ef2560 x 3 passes (nq10000
# reps2, 3-pair rigor). Markers r30_*; artifacts namespaced _r30; refuse-overwrite.
#
# DISK NOTE (outcome-accountability): only ~5.6G avail at R30 launch (sweep consumed
# ~11G). R30 needs ~3.6G (graph+gorder+lfed) -> thresholds lowered pre-flight >=4G,
# per-build >=4G, actual avail bannered at every stage.
#
# PRE-REGISTERED PREDICTIONS (anti-circle rule 3; banked R64 padded: 0.8805@ef2048,
# 0.9366@ef3072, nq10000 reps2):
#   build wall: 10-22 min per R (R64 took 21.5 min; lower R prunes fewer edges)
#   recall ordering at fixed ef: R32 >= R24 >= R16; R32 clears 0.90 at ef2560-3072,
#   R24 marginal at 3072, R16 possibly below bar at 3072.
#   QPS at bar edge: R16 fastest per-eval -> the U-curve point of the sweep.
#   SURPRISE PROTOCOL: recall outside [0.80, 0.97] at ef3072 -> stop, ledger check.
#
# P27 kit: per-stage retries (>=3 build/3 gates, 120s backoff), watchdog re-runnable
# from top (markers skip finished stages), LOUD banners only, pre-flight ls of the files
# that ACTUALLY exist, disk >=10G pre-flight + >=6G before each build, nohup-detached,
# NO caffeinate. Stage 0 = smoke test of the NATIVEd-rebuilt binaries against the padded
# R64 champion (they were recompiled 2026-10-21 08:45-09:06; the padded gates were banked
# with the pre-NATIVEd binary) — recall must land in [0.85,0.92] at ef2048 nq1000 or halt.
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
REPO=/Users/mac/yellow_phoenix
L=$REPO/logs
M=$L/b27_siftgold_chain.log
GL=$L/b27_siftgold_gates.log
DS=$REPO/data/step4_sift
V=$REPO/data/vibe
TGT=/tmp/yp_dgen_target
BIN=$TGT/release/rabitq_gate
PAY=$V/sift1m_payload384.f32
GT=$V/sift1m_gt100.npy
PQ96=$V/sift1m_pq96_96.u8
PQ96J=$V/sift1m_pq96_96.json
RS="16 24 32"

run_stage() { local name=$1; shift; local tries=$1; shift
  [ -f "$L/b27_siftgold_stage_${name}.done" ] && { echo "=== STAGE $name SKIP (done marker) $(date) ===" >> "$M"; return 0; }
  local i
  for i in $(seq 1 "$tries"); do
    echo "=== STAGE $name attempt $i/$tries $(date) ===" >> "$M"
    if "$@" >> "$M" 2>&1; then
      echo "=== STAGE $name OK $(date) ===" >> "$M"
      touch "$L/b27_siftgold_stage_${name}.done"
      return 0
    fi
    echo "=== STAGE $name FAILED attempt $i $(date) — backoff 120s ===" >> "$M"
    sleep 120
  done
  echo "=== STAGE $name HARD FAIL $(date) — chain halts loud ===" >> "$M"
  return 1
}

gate_args() { # $1 = R -> echoes the 10 gate positional args for that R's gorder set
  echo "$DS/rq2_codes_gorder_sift_r$1.u8 $DS/rabitq2_sv_gorder_sift_r$1.f32 $DS/rabitq_norm_gorder_sift_r$1.f32 $DS/rabitq_P_m1.f32 $V/sift1m_dense_r$1_a105_gorder.ypfl $PAY $GT 10000 $DS/rabitq2_levels.f32 $DS/rabitq2_rv_gorder_sift_r$1.f32"
}

echo "=== B27 SIFTGOLD DEGREE-SWEEP CHAIN START $(date) ===" > "$M"
echo "=== protocol: b27-siftgold-v1 (REGISTRY_SIFTGOLD_20261021, padded engine) ===" >> "$M"
echo "=== argv: $0 $* ===" >> "$M"
echo "=== sweep: R in {16,24,32} L200 a1.05 f32 pq96 -> gorder -> lightfoot k64 -> gate ef{2048,2560,3072} ===" >> "$M"
df -h / >> "$M" 2>&1

# ---- PRE-FLIGHT: verify the files that ACTUALLY exist on disk (P27 amendment) ----
MISS=0
for f in "$PQ96" "$PQ96J" "$PAY" "$GT" "$V/sift1m_gt100.queries.f32" \
         "$DS/rabitq2_codes_m1.u8" "$DS/rabitq2_sv_m1.f32" "$DS/rabitq2_rv_m1.f32" \
         "$DS/rabitq2_levels.f32" "$DS/rabitq_P_m1.f32" "$DS/rabitq_norm_m1.f32" \
         "$TGT/release/pq_vamana" "$TGT/release/rq2_gorder" "$TGT/release/b27_lightfoot_edges" "$BIN" \
         "$DS/rq2_codes_gorder_sift.u8" "$DS/rabitq2_sv_gorder_sift.f32" \
         "$DS/rabitq2_rv_gorder_sift.f32" "$DS/rabitq_norm_gorder_sift.f32" \
         "$V/sift1m_dense_r64_a105_gorder.ypfl" "$V/sift1m_lightfoot_k64.lfed"; do
  [ -s "$f" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing $f ===" >> "$M"; MISS=1; }
done
[ "$MISS" = 0 ] || { echo "=== PRE-FLIGHT HARD FAIL — chain halts ===" >> "$M"; exit 1; }
AVAIL_GB=$(df -g / | awk 'NR==2{print $4}')
[ "$AVAIL_GB" -ge 4 ] || { echo "=== PRE-FLIGHT HARD FAIL: only ${AVAIL_GB}G avail (need >=4; R30 run needs ~3.6G) ===" >> "$M"; exit 1; }
echo "=== PRE-FLIGHT OK avail=${AVAIL_GB}G (R30 lowered threshold, sweep done) $(date) ===" >> "$M"

# ---- STAGE 0: smoke test — NATIVEd-rebuilt binaries vs padded R64 champion ----
# (banked pre-NATIVEd: ef2048 0.8805@666QPS nq10000. Scout nq1000 reps1, recall band [0.85,0.92].)
if [ ! -s "$L/b27_siftgold_stage_smoke.done" ]; then
  run_stage smoke 2 bash -c "
    echo '--- SIFTGOLD SMOKE r64 ef2048 nq1000 reps1 $(date) ---' >> $GL
    env YP_LIGHTFOOT=$V/sift1m_lightfoot_k64.lfed YP_BAND=1 YP_CAND=500 YP_REPS=1 \
        YP_COUNT_HOPS=1 YP_VSKIP=1 YP_EFS=2048 '$BIN' \
        $DS/rq2_codes_gorder_sift.u8 $DS/rabitq2_sv_gorder_sift.f32 \
        $DS/rabitq_norm_gorder_sift.f32 $DS/rabitq_P_m1.f32 \
        $V/sift1m_dense_r64_a105_gorder.ypfl $PAY $GT 1000 \
        $DS/rabitq2_levels.f32 $DS/rabitq2_rv_gorder_sift.f32 >> $GL 2>&1 || exit 1
    SM=\$(awk '/\[gate\] ef=2048 recall=/{r=\$3; sub(\"recall=\",\"\",r); print r}' $GL | tail -1)
    echo \"=== SMOKE recall=\$SM (band [0.85,0.92], banked 0.8805) ===\" >> $M
    awk -v r=\"\$SM\" 'BEGIN{exit !(r+0>=0.85 && r+0<=0.92)}'
  " || exit 1
fi

# ---- per-R pipeline: build -> gorder -> rename -> lightfoot -> gate pass1 -> gate best ----
for R in $RS; do
  GRAPH=$V/sift1m_dense_r${R}_a105.ypfl
  GGRAPH=$V/sift1m_dense_r${R}_a105_gorder.ypfl
  LF=$V/sift1m_lightfoot_r${R}_k64.lfed
  GOUT=$DS/b27_siftgold_gorder_out_r${R}

  # skip R's already fully swept (watchdog: markers gate everything below)
  if [ -f "$L/b27_siftgold_stage_r${R}_gatebest.done" ]; then
    echo "=== R=$R already swept (gatebest marker) — skip $(date) ===" >> "$M"
    continue
  fi
  # disk sanity before each build (each R writes ~3.6G of graph+gorder+lfed)
  AVAIL_GB=$(df -g / | awk 'NR==2{print $4}')
  [ "$AVAIL_GB" -ge 4 ] || { echo "=== PRE-BUILD HARD FAIL r$R: only ${AVAIL_GB}G avail (need >=4) ===" >> "$M"; exit 1; }
  echo "=== R=$R disk avail=${AVAIL_GB}G $(date) ===" >> "$M"

  # vamana build (pq96 build space, padded payload, L200 a1.05 f32; YP_R=$R)
  if [ ! -s "$L/b27_siftgold_stage_r${R}_build.done" ]; then
    run_stage r${R}_build 2 env YP_R=$R YP_L=200 YP_ALPHA_MILLI=1050 YP_PRUNE_MODE=f32 \
      "$TGT/release/pq_vamana" "$PQ96" "$PQ96J" "$PAY" "$GRAPH" || exit 1
  fi
  [ -s "$GRAPH" ] || { echo "=== STAGE r${R}_build HARD FAIL: $GRAPH missing/empty ===" >> "$M"; exit 1; }
  ls -la "$GRAPH" >> "$M"

  # gorder relabel (hardcoded output names -> rename in wrapper, b22/DGEN pattern)
  if [ ! -s "$L/b27_siftgold_stage_r${R}_gorder.done" ]; then
    run_stage r${R}_gorder 2 bash -c "rm -rf '$GOUT' && '$TGT/release/rq2_gorder' '$GRAPH' '$DS/rabitq2_codes_m1.u8' '$DS/rabitq2_sv_m1.f32' '$DS/rabitq2_rv_m1.f32' '$DS/rabitq_norm_m1.f32' '$GOUT'" || exit 1
  fi
  grep -q "EDGE MULTISET INVARIANT PASS" "$M" || { echo "=== STAGE r${R}_gorder HARD FAIL: edge-multiset invariant line missing ===" >> "$M"; exit 1; }
  if [ ! -s "$L/b27_siftgold_stage_r${R}_rename.done" ]; then
    run_stage r${R}_rename 2 bash -c "
      set -e
      ls -la '$GOUT'
      g=\$(ls '$GOUT'/*_gorder.ypfl)
      mv \$g '$GGRAPH'
      mv '$GOUT'/rq2_codes_gorder.u8 '$DS'/rq2_codes_gorder_sift_r$R.u8
      mv '$GOUT'/rabitq2_sv_gorder.f32 '$DS'/rabitq2_sv_gorder_sift_r$R.f32
      mv '$GOUT'/rabitq2_rv_gorder.f32 '$DS'/rabitq2_rv_gorder_sift_r$R.f32
      mv '$GOUT'/rabitq_norm_gorder.f32 '$DS'/rabitq_norm_gorder_sift_r$R.f32
      mv '$GOUT'/rq2_gorder_map.u32 '$DS'/rq2_gorder_map_sift_r$R.u32
      rmdir '$GOUT'
      ls -la '$GGRAPH' '$DS'/rq2_codes_gorder_sift_r$R.u8 '$DS'/rabitq2_sv_gorder_sift_r$R.f32 \
              '$DS'/rabitq2_rv_gorder_sift_r$R.f32 '$DS'/rabitq_norm_gorder_sift_r$R.f32 \
              '$DS'/rq2_gorder_map_sift_r$R.u32
    " || exit 1
  fi

  # LIGHTFOOT k64 edges (built-in FNV tripwire, refuse-overwrite)
  if [ ! -s "$L/b27_siftgold_stage_r${R}_lightfoot.done" ]; then
    run_stage r${R}_lightfoot 3 "$TGT/release/b27_lightfoot_edges" "$GGRAPH" "$LF" 64 || exit 1
  fi
  [ -s "$LF" ] || { echo "=== STAGE r${R}_lightfoot HARD FAIL: $LF missing ===" >> "$M"; exit 1; }
  grep -q "TRIPWIRE PASS" "$M" || { echo "=== STAGE r${R}_lightfoot HARD FAIL: FNV tripwire line missing ===" >> "$M"; exit 1; }
  ls -la "$LF" >> "$M"

  # GATE pass 1: ef {2048,2560,3072} x 1 pass (YP_REPS=2 inside each run), bar area
  ARGS=$(gate_args $R)
  if [ ! -s "$L/b27_siftgold_stage_r${R}_gate1.done" ]; then
    run_stage r${R}_gate1 3 bash -c "
      echo '=== GATE argv r$R: $BIN $ARGS ===' >> $M
      echo '=== GATE env r$R: YP_LIGHTFOOT=$LF YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1 ===' >> $M
      for ef in 2048 2560 3072; do
        echo \"--- SIFTGOLD r$R pass1 ef\$ef \$(date) ---\" >> $GL
        env YP_LIGHTFOOT=$LF YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1 \
            YP_EFS=\$ef '$BIN' $ARGS >> $GL 2>&1 || exit 1
      done
    " || exit 1
  fi
  # per-R best ef = lowest ef with recall>=0.90 in the last 3 gate lines of this R's pass1
  SEG=$(awk "/--- SIFTGOLD r$R pass1 ef2048/{n=NR} n && NR>=n" $GL)
  echo "=== SIFTGOLD r$R pass1 results ===" >> "$M"
  echo "$SEG" | awk '/\[gate\] ef=[0-9]+ recall=/{print "  "$0}' >> "$M"
  BEST=$(echo "$SEG" | awk '/\[gate\] ef=[0-9]+ recall=/{ef=$2; sub("ef=","",ef); rec=$3; sub("recall=","",rec); if (rec+0>=0.90) {print ef; exit}}')
  if [ -z "$BEST" ]; then
    BEST=3072
    echo "=== SIFTGOLD r$R BELOW BAR: no ef in {2048,2560,3072} cleared recall>=0.90 — extra passes at ef3072 flagged below-bar ===" >> "$M"
  else
    echo "=== SIFTGOLD r$R best_ef=$BEST (lowest ef clearing 0.90) ===" >> "$M"
  fi

  # GATE best-ef confirmation: 2 more passes (3 total at best ef)
  if [ ! -s "$L/b27_siftgold_stage_r${R}_gatebest.done" ]; then
    run_stage r${R}_gatebest 3 bash -c "
      for pass in 2 3; do
        echo \"--- SIFTGOLD r$R pass\$pass ef$BEST (best-ef confirmation) \$(date) ---\" >> $GL
        env YP_LIGHTFOOT=$LF YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1 \
            YP_EFS=$BEST '$BIN' $ARGS >> $GL 2>&1 || exit 1
      done
    " || exit 1
  fi
  echo "=== SIFTGOLD r$R best-ef confirmation results (ef$BEST, 3 passes total) ===" >> "$M"
  awk "/--- SIFTGOLD r$R pass2 ef/{n=NR} n && NR>=n && /\[gate\] ef=[0-9]+ recall=/{print \"  \"\$0}" $GL >> "$M"
done

# ---- R30 CONFIRMATION BUILD (bowl-fitter vertex; gates at ef2560 x 3 passes) ----
R=30
GRAPH=$V/sift1m_dense_r${R}_a105.ypfl
GGRAPH=$V/sift1m_dense_r${R}_a105_gorder.ypfl
LF=$V/sift1m_lightfoot_r${R}_k64.lfed
GOUT=$DS/b27_siftgold_gorder_out_r${R}

AVAIL_GB=$(df -g / | awk 'NR==2{print $4}')
[ "$AVAIL_GB" -ge 4 ] || { echo "=== PRE-BUILD HARD FAIL r$R: only ${AVAIL_GB}G avail (need >=4) ===" >> "$M"; exit 1; }
echo "=== R=30 CONFIRMATION BUILD START disk avail=${AVAIL_GB}G $(date) ===" >> "$M"

if [ ! -s "$L/b27_siftgold_stage_r${R}_build.done" ]; then
  run_stage r${R}_build 2 env YP_R=$R YP_L=200 YP_ALPHA_MILLI=1050 YP_PRUNE_MODE=f32 \
    "$TGT/release/pq_vamana" "$PQ96" "$PQ96J" "$PAY" "$GRAPH" || exit 1
fi
[ -s "$GRAPH" ] || { echo "=== STAGE r${R}_build HARD FAIL: $GRAPH missing/empty ===" >> "$M"; exit 1; }
ls -la "$GRAPH" >> "$M"

if [ ! -s "$L/b27_siftgold_stage_r${R}_gorder.done" ]; then
  run_stage r${R}_gorder 2 bash -c "rm -rf '$GOUT' && '$TGT/release/rq2_gorder' '$GRAPH' '$DS/rabitq2_codes_m1.u8' '$DS/rabitq2_sv_m1.f32' '$DS/rabitq2_rv_m1.f32' '$DS/rabitq_norm_m1.f32' '$GOUT'" || exit 1
fi
grep -q "EDGE MULTISET INVARIANT PASS" "$M" || { echo "=== STAGE r${R}_gorder HARD FAIL: edge-multiset invariant line missing ===" >> "$M"; exit 1; }
if [ ! -s "$L/b27_siftgold_stage_r${R}_rename.done" ]; then
  run_stage r${R}_rename 2 bash -c "
    set -e
    ls -la '$GOUT'
    g=\$(ls '$GOUT'/*_gorder.ypfl)
    mv \$g '$GGRAPH'
    mv '$GOUT'/rq2_codes_gorder.u8 '$DS'/rq2_codes_gorder_sift_r$R.u8
    mv '$GOUT'/rabitq2_sv_gorder.f32 '$DS'/rabitq2_sv_gorder_sift_r$R.f32
    mv '$GOUT'/rabitq2_rv_gorder.f32 '$DS'/rabitq2_rv_gorder_sift_r$R.f32
    mv '$GOUT'/rabitq_norm_gorder.f32 '$DS'/rabitq_norm_gorder_sift_r$R.f32
    mv '$GOUT'/rq2_gorder_map.u32 '$DS'/rq2_gorder_map_sift_r$R.u32
    rmdir '$GOUT'
    ls -la '$GGRAPH' '$DS'/rq2_codes_gorder_sift_r$R.u8 '$DS'/rabitq2_sv_gorder_sift_r$R.f32 \
            '$DS'/rabitq2_rv_gorder_sift_r$R.f32 '$DS'/rabitq_norm_gorder_sift_r$R.f32 \
            '$DS'/rq2_gorder_map_sift_r$R.u32
  " || exit 1
fi

if [ ! -s "$L/b27_siftgold_stage_r${R}_lightfoot.done" ]; then
  run_stage r${R}_lightfoot 3 "$TGT/release/b27_lightfoot_edges" "$GGRAPH" "$LF" 64 || exit 1
fi
[ -s "$LF" ] || { echo "=== STAGE r${R}_lightfoot HARD FAIL: $LF missing ===" >> "$M"; exit 1; }
grep -q "TRIPWIRE PASS" "$M" || { echo "=== STAGE r${R}_lightfoot HARD FAIL: FNV tripwire line missing ===" >> "$M"; exit 1; }
ls -la "$LF" >> "$M"

# confirmation gates: ef2560 x 3 passes (nq10000 reps2; the bowl-fitter vertex cell)
ARGS=$(gate_args $R)
if [ ! -s "$L/b27_siftgold_stage_r${R}_gateconf.done" ]; then
  run_stage r${R}_gateconf 3 bash -c "
    echo '=== GATE argv r$R: $BIN $ARGS ===' >> $M
    echo '=== GATE env r$R: YP_LIGHTFOOT=$LF YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1 YP_EFS=2560 (x3 passes) ===' >> $M
    for pass in 1 2 3; do
      echo \"--- SIFTGOLD r$R confirmation pass\$pass ef2560 \$(date) ---\" >> $GL
      env YP_LIGHTFOOT=$LF YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1 \
          YP_EFS=2560 '$BIN' $ARGS >> $GL 2>&1 || exit 1
    done
  " || exit 1
fi
echo "=== SIFTGOLD r$R confirmation results (ef2560, 3 passes) ===" >> "$M"
awk "/--- SIFTGOLD r$R confirmation pass1/{n=NR} n && NR>=n && /\[gate\] ef=[0-9]+ recall=/{print \"  \"\$0}" $GL >> "$M"
# confirmation tripwire: every pass must clear the 0.90 bar, else loud (no auto-halt of
# the report, but the cell is flagged so the morning reader sees it)
NCONF=$(awk "/--- SIFTGOLD r$R confirmation pass1/{n=NR} n && NR>=n && /\[gate\] ef=2560 recall=/{c++} END{print c+0}" $GL)
NOK=$(awk "/--- SIFTGOLD r$R confirmation pass1/{n=NR} n && NR>=n && /\[gate\] ef=2560 recall=/{r=\$3; sub(\"recall=\",\"\",r); if (r+0>=0.90) ok++} END{print ok+0}" $GL)
if [ "$NCONF" = "3" ] && [ "$NOK" = "3" ]; then
  echo "=== SIFTGOLD r$R CONFIRMATION PASS: 3/3 passes at ef2560 cleared recall>=0.90 ===" >> "$M"
else
  echo "=== SIFTGOLD r$R CONFIRMATION BELOW BAR: only $NOK/3 passes at ef2560 >=0.90 — investigate before adopting ===" >> "$M"
fi

echo "=== B27 SIFTGOLD CHAIN COMPLETE $(date) ===" >> "$M"
echo "=== SUMMARY: per-R pass1 + best-ef cells (recall@100, QPS M3* = M3/2.4 Xeon-equiv) ===" >> "$M"
grep "SIFTGOLD r.* results\|best_ef\|BELOW BAR\|\[gate\] ef=" "$M" | tail -60 >> "$M"
df -h / >> "$M" 2>&1
touch "$L/b27_siftgold_complete.marker"
