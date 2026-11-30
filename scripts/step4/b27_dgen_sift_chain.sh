#!/bin/bash
# B27 D-GEN PHASE 1 — SIFT-1M small-bench pipeline (council spec
# /Users/mac/yp_ann/REGISTRY_DGEN_SIFT_SPEC.md, 2026-10-21). Builder seat DGEN.
#
# KEY DESIGN RECORD (pre-registered): the engine is 384-hardwired end-to-end
# (RQ_DIM=384 src/rabitq.rs, d=384 rabitq_gate.rs, PQ_DIMS=384 pq_vamana.rs).
# ZERO engine code is touched: SIFT 128 -> 384 zero-padding replicates the
# yahoo champion's exact precedent (256 -> 384 padding, raw-L2 verify exact
# under zero padding). Cross-arch compile check NOT required (no d-touch).
# Layout choice (S6): LF-direct = YP_LIGHTFOOT flat edge array, no fused
# records build (spec recommendation).
#
# PRE-REGISTERED PREDICTIONS (anti-circle rule 3, before any run):
#   graph wall: 40-80 min (yahoo 1.4M ~85min inferred; SIFT 1M smaller)
#   recall@100 ef2048 cand500 band: 0.93 +/- 0.03 (yahoo champion 0.9366)
#   QPS M3* scouts: ~900-1500 @ef2048; ~2500-4000 @ef512
#   RIVAL BAR: hnswlib ~8,400 QPS @>=0.90 Xeon single-thread (soft anchor,
#   ~20k M3-equiv) — prediction: we do NOT match it on this small bench;
#   that gap is the honest expected outcome of phase 1.
# SURPRISE PROTOCOL: any result outside 2x these bands -> stop, ledger check.
#
# P27 kit: per-stage retries (>=3, 120s backoff), watchdog re-runnable from
# top (markers skip finished stages), LOUD banners only, pre-flight ls of the
# files that ACTUALLY exist, nohup-detached, NO caffeinate.
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
REPO=/Users/mac/yellow_phoenix
L=$REPO/logs
M=$L/b27_dgen_sift_chain.log
DS=$REPO/data/step4_sift           # rotate/code artifacts (dir-namespaced)
V=$REPO/data/vibe                  # payload/gt/graphs sift1m_*-prefixed
TGT=/tmp/yp_dgen_target
PY=/tmp/yp_dgen_env/bin/python
H5=/Users/mac/yp_ann/data/sift-128-euclidean.hdf5
PAY=$V/sift1m_payload384.f32
GT=$V/sift1m_gt100.npy
QRY=$V/sift1m_gt100.queries.f32
PQ96=$V/sift1m_pq96_96.u8
PQ96J=$V/sift1m_pq96_96.json
GRAPH=$V/sift1m_dense_r64_a105.ypfl
GGRAPH=$V/sift1m_dense_r64_a105_gorder.ypfl
LF=$V/sift1m_lightfoot_k64.lfed
GOUT=$DS/b27_gorder_out_tmp
BIN=$TGT/release/rabitq_gate

run_stage() { local name=$1; shift; local tries=$1; shift
  [ -f "$L/b27_dgen_sift_stage_${name}.done" ] && { echo "=== STAGE $name SKIP (done marker) $(date) ===" >> "$M"; return 0; }
  local i
  for i in $(seq 1 "$tries"); do
    echo "=== STAGE $name attempt $i/$tries $(date) ===" >> "$M"
    if "$@" >> "$M" 2>&1; then
      echo "=== STAGE $name OK $(date) ===" >> "$M"
      touch "$L/b27_dgen_sift_stage_${name}.done"
      return 0
    fi
    echo "=== STAGE $name FAILED attempt $i $(date) — backoff 120s ===" >> "$M"
    sleep 120
  done
  echo "=== STAGE $name HARD FAIL $(date) — chain halts loud ===" >> "$M"
  return 1
}

echo "=== B27 D-GEN SIFT-1M CHAIN START $(date) ===" > "$M"
echo "=== protocol: b27-dgen-sift-v1 (REGISTRY_DGEN_SIFT_SPEC.md 2026-10-21) ===" >> "$M"
echo "=== argv: $0 $* ===" >> "$M"
echo "=== engine: ZERO d-touches; 128->384 zero-pad (yahoo 256->384 precedent) ===" >> "$M"
echo "=== layout: LF-direct (YP_LIGHTFOOT), no fused records ===" >> "$M"
df -h / >> "$M" 2>&1

# ---- PRE-FLIGHT: verify the files that ACTUALLY exist on disk ----
[ -s "$H5" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing hdf5 $H5 ===" >> "$M"; exit 1; }
[ -x "$PY" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing uv env python $PY ===" >> "$M"; exit 1; }
AVAIL_GB=$(df -g / | awk 'NR==2{print $4}')
[ "$AVAIL_GB" -ge 8 ] || { echo "=== PRE-FLIGHT HARD FAIL: only ${AVAIL_GB}G avail (need >=8) ===" >> "$M"; exit 1; }
echo "=== PRE-FLIGHT OK avail=${AVAIL_GB}G $(date) ===" >> "$M"

# ---- STAGE build_bins ----
run_stage build_bins 2 bash -c "cd $REPO && CARGO_TARGET_DIR=$TGT cargo build --release --bin pq_vamana --bin rabitq_gate --bin rq2_gorder --bin b27_lightfoot_edges" || exit 1
for b in pq_vamana rabitq_gate rq2_gorder b27_lightfoot_edges; do
  [ -x "$TGT/release/$b" ] || { echo "=== STAGE build_bins HARD FAIL: $TGT/release/$b missing ===" >> "$M"; exit 1; }
done

# ---- S1: convert hdf5 -> permanent artifacts ----
run_stage convert 3 "$PY" $REPO/scripts/step4/b27_dgen_sift_convert.py || exit 1
[ -s "$PAY" ] && [ -s "$GT" ] && [ -s "$QRY" ] || { echo "=== STAGE convert HARD FAIL: artifacts missing ===" >> "$M"; exit 1; }
[ "$(stat -f%z "$PAY")" = "1536000000" ] || { echo "=== STAGE convert HARD FAIL: payload size $(stat -f%z "$PAY") != 1536000000 ===" >> "$M"; exit 1; }
ls -la "$PAY" "$GT" "$QRY" >> "$M"

# ---- S2a: PQ96 build-space codes (verbatim yahoo pack_pq96 logic) ----
run_stage pq96 3 "$PY" $REPO/scripts/step4/b27_dgen_sift_pack_pq96.py "$PAY" "$PQ96" "$PQ96J" || exit 1
[ -s "$PQ96" ] && [ -s "$PQ96J" ] || { echo "=== STAGE pq96 HARD FAIL ===" >> "$M"; exit 1; }

# ---- S2b-i: 1-bit pack (generates the seeded Haar P + raw norms; codes kept
#      as the rabitq1-prune fallback arm, champion basis m=1) ----
run_stage pack1 3 "$PY" $REPO/scripts/step4/pack_rabitq.py --m 1 \
  --payload "$PAY" --outdir "$DS" || exit 1
[ -s "$DS/rabitq_P_m1.f32" ] && [ -s "$DS/rabitq_norm_m1.f32" ] || { echo "=== STAGE pack1 HARD FAIL ===" >> "$M"; exit 1; }

# ---- S2b-ii: 2-bit 96B codes (champion walk codec; logs pearson QA) ----
run_stage pack2 3 "$PY" $REPO/scripts/step4/pack_rabitq2.py \
  --payload "$PAY" --outdir "$DS" || exit 1
for f in rabitq2_codes_m1.u8 rabitq2_sv_m1.f32 rabitq2_rv_m1.f32 rabitq2_levels.f32; do
  [ -s "$DS/$f" ] || { echo "=== STAGE pack2 HARD FAIL: $DS/$f missing ===" >> "$M"; exit 1; }
done

# ---- S3: vamana build (THE long stage; yahoo-champion params R=64 L=200
#      alpha=1.05 f32-prune; YP_NBUILD default 100k core + attach, same as
#      the yahoo champion recipe) ----
if [ ! -s "$L/b27_dgen_sift_stage_graph.done" ]; then
  run_stage graph 2 env YP_R=64 YP_L=200 YP_ALPHA_MILLI=1050 YP_PRUNE_MODE=f32 \
    "$TGT/release/pq_vamana" "$PQ96" "$PQ96J" "$PAY" "$GRAPH" || exit 1
fi
[ -s "$GRAPH" ] || { echo "=== STAGE graph HARD FAIL: $GRAPH missing/empty ===" >> "$M"; exit 1
  }
ls -la "$GRAPH" >> "$M"

# ---- S4: gorder (hardcoded output names -> rename wrapper, b22 pattern) ----
if [ ! -s "$L/b27_dgen_sift_stage_gorder.done" ]; then
  run_stage gorder 2 bash -c "rm -rf $GOUT && '$TGT/release/rq2_gorder' '$GRAPH' '$DS/rabitq2_codes_m1.u8' '$DS/rabitq2_sv_m1.f32' '$DS/rabitq2_rv_m1.f32' '$DS/rabitq_norm_m1.f32' '$GOUT'" || exit 1
fi
grep -q "EDGE MULTISET INVARIANT PASS" "$M" || { echo "=== STAGE gorder HARD FAIL: edge-multiset invariant line missing ===" >> "$M"; exit 1; }
if [ ! -s "$L/b27_dgen_sift_stage_rename.done" ]; then
  run_stage rename 2 bash -c "
    set -e
    ls -la $GOUT
    g=\$(ls $GOUT/*_gorder.ypfl)
    mv \$g $GGRAPH
    mv $GOUT/rq2_codes_gorder.u8 $DS/rq2_codes_gorder_sift.u8
    mv $GOUT/rabitq2_sv_gorder.f32 $DS/rabitq2_sv_gorder_sift.f32
    mv $GOUT/rabitq2_rv_gorder.f32 $DS/rabitq2_rv_gorder_sift.f32
    mv $GOUT/rabitq_norm_gorder.f32 $DS/rabitq_norm_gorder_sift.f32
    mv $GOUT/rq2_gorder_map.u32 $DS/rq2_gorder_map_sift.u32
    rmdir $GOUT
    ls -la $GGRAPH $DS/rq2_codes_gorder_sift.u8 $DS/rabitq2_sv_gorder_sift.f32 \
            $DS/rabitq2_rv_gorder_sift.f32 $DS/rabitq_norm_gorder_sift.f32 \
            $DS/rq2_gorder_map_sift.u32
  " || exit 1
fi

# ---- S5: LIGHTFOOT edges (built-in FNV tripwire, refuse-overwrite) ----
if [ ! -s "$L/b27_dgen_sift_stage_lightfoot.done" ]; then
  run_stage lightfoot 3 "$TGT/release/b27_lightfoot_edges" "$GGRAPH" "$LF" 64 || exit 1
fi
[ -s "$LF" ] || { echo "=== STAGE lightfoot HARD FAIL: $LF missing ===" >> "$M"; exit 1; }
grep -q "TRIPWIRE PASS" "$M" || { echo "=== STAGE lightfoot HARD FAIL: FNV tripwire line missing ===" >> "$M"; exit 1; }
ls -la "$LF" >> "$M"

# ---- S7: gate + efEDGE ladder, LF-direct layout, nq=10000, reps=2 ----
GATE_ARGS="$DS/rq2_codes_gorder_sift.u8 $DS/rabitq2_sv_gorder_sift.f32 $DS/rabitq_norm_gorder_sift.f32 $DS/rabitq_P_m1.f32 $GGRAPH $PAY $GT 10000 $DS/rabitq2_levels.f32 $DS/rabitq2_rv_gorder_sift.f32"
BASE_ENV="YP_LIGHTFOOT=$LF YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1"
if [ ! -s "$L/b27_dgen_sift_stage_gates.done" ]; then
  run_stage gates 2 bash -c "
    echo '=== GATE argv: $BIN $GATE_ARGS ===' >> $M
    echo '--- DGEN SIFT warmup (tripwire: LIGHTFOOT attached PASSED) $(date) ---' >> $L/b27_dgen_sift_gates.log
    env $BASE_ENV '$BIN' $GATE_ARGS >> $L/b27_dgen_sift_gates.log 2>&1 || exit 1
    grep -q 'LIGHTFOOT flat edge array attached' $L/b27_dgen_sift_gates.log || { echo '=== WARMUP HARD FAIL: LIGHTFOOT attach line missing ===' >> $M; exit 1; }
    for pass in 1 2; do
      for ef in 512 1024 1536 2048 3072; do
        echo \"--- DGEN SIFT pass\$pass ef\$ef \$(date) ---\" >> $L/b27_dgen_sift_gates.log
        env $BASE_ENV YP_EFS=\$ef '$BIN' $GATE_ARGS >> $L/b27_dgen_sift_gates.log 2>&1 || exit 1
      done
    done
  " || exit 1
fi

echo "=== B27 D-GEN SIFT-1M CHAIN COMPLETE $(date) ===" >> "$M"
grep '\[gate\]' $L/b27_dgen_sift_gates.log >> "$M" 2>&1 || true
touch "$L/b27_dgen_sift_complete.marker"
