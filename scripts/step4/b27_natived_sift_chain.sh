#!/bin/bash
# B27 NATIVEd — SIFT-1M NATIVE d=128 pipeline (registry REGISTRY_NATIVED_20261021,
# 2026-10-21). Same shape as b27_dgen_sift_chain.sh but NO padding: the engine
# is now dimension-native (d resolved from P.f32; one binary, any d).
#
# PRE-REGISTERED PREDICTIONS (anti-circle rule 3, before any run):
#   codes: 2-bit x 128 dims = 32B rows (vs 96B padded) -> 3x less code traffic;
#   payload rows 512B (vs 1536B) -> ~3x less verify DRAM traffic.
#   Walk eval count is graph-quality-dominated (recipe identical R=64 L=200
#   a=1.05 f32), so pops should be within +/-20% of the padded ladder's.
#   QPS prediction: >=1.5x the padded cell at matched ef (bar: 581 @ef3072 ->
#   >=870); point estimate 1000-1800 @ef3072, recall 0.90-0.94 (SIFT is
#   friendlier than yahoo text embeddings; padded ef3072 was 0.9366).
#   VERDICT GATE: native recall>=0.90 at >=1.5x padded QPS (581 -> >=870 M3*).
# SURPRISE PROTOCOL: result outside 2x these bands -> stop, ledger check.
#
# P27 kit: per-stage retries (>=3, 120s backoff), watchdog re-runnable from
# top (markers skip finished stages), LOUD banners, pre-flight ls, nohup
# detached, NO caffeinate. Binaries in /tmp/yp_dgen_target (release).
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
REPO=/Users/mac/yellow_phoenix
L=$REPO/logs
M=$L/b27_natived_sift_chain.log
DS=$REPO/data/step4_sift           # rotate/code artifacts (sift1m_native_ prefix)
V=$REPO/data/vibe                  # payload/gt/graphs sift1m_native_*
TGT=/tmp/yp_dgen_target
PY=/tmp/yp_dgen_env/bin/python
PAY=$V/sift1m_native_payload128.f32
GT=$V/sift1m_native_gt100.npy
QRY=$V/sift1m_native_gt100.queries.f32
PQN=$V/sift1m_native_pq32_32.u8
PQNJ=$V/sift1m_native_pq32_32.json
GRAPH=$V/sift1m_native_dense_r64_a105.ypfl
GGRAPH=$V/sift1m_native_dense_r64_a105_gorder.ypfl
LF=$V/sift1m_native_lightfoot_k64.lfed
GOUT=$DS/b27_natived_gorder_out_tmp
BIN=$TGT/release/rabitq_gate

run_stage() { local name=$1; shift; local tries=$1; shift
  [ -f "$L/b27_natived_sift_stage_${name}.done" ] && { echo "=== STAGE $name SKIP (done marker) $(date) ===" >> "$M"; return 0; }
  local i
  for i in $(seq 1 "$tries"); do
    echo "=== STAGE $name attempt $i/$tries $(date) ===" >> "$M"
    if "$@" >> "$M" 2>&1; then
      echo "=== STAGE $name OK $(date) ===" >> "$M"
      touch "$L/b27_natived_sift_stage_${name}.done"
      return 0
    fi
    echo "=== STAGE $name FAILED attempt $i $(date) — backoff 120s ===" >> "$M"
    sleep 120
  done
  echo "=== STAGE $name HARD FAIL $(date) — chain halts loud ===" >> "$M"
  return 1
}

echo "=== B27 NATIVEd SIFT-1M d=128 CHAIN START $(date) ===" > "$M"
echo "=== protocol: b27-natived-sift-v1 (REGISTRY_NATIVED_20261021) ===" >> "$M"
echo "=== argv: $0 $* ===" >> "$M"
echo "=== engine: d native (resolved from P.f32); cross-arch checked aarch64+x86_64 2026-10-21 ===" >> "$M"
echo "=== layout: LF-direct (YP_LIGHTFOOT), no fused records ===" >> "$M"
echo "=== pre-registered: QPS >=870@ef3072 (1.5x padded 581), point 1000-1800; recall 0.90-0.94 ===" >> "$M"
df -h / >> "$M" 2>&1

# ---- PRE-FLIGHT: verify the files that ACTUALLY exist on disk ----
[ -x "$PY" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing uv env python $PY ===" >> "$M"; exit 1; }
[ -s "$PAY" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing $PAY (run the native payload slice first) ===" >> "$M"; exit 1; }
[ -s "$GT" ] && [ -s "$QRY" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing native gt/queries ===" >> "$M"; exit 1; }
[ "$(stat -f%z "$PAY")" = "512000000" ] || { echo "=== PRE-FLIGHT HARD FAIL: payload size $(stat -f%z "$PAY") != 512000000 ===" >> "$M"; exit 1; }
AVAIL_GB=$(df -g / | awk 'NR==2{print $4}')
[ "$AVAIL_GB" -ge 8 ] || { echo "=== PRE-FLIGHT HARD FAIL: only ${AVAIL_GB}G avail (need >=8) ===" >> "$M"; exit 1; }
echo "=== PRE-FLIGHT OK avail=${AVAIL_GB}G $(date) ===" >> "$M"

# ---- STAGE build_bins ----
run_stage build_bins 2 bash -c "cd $REPO && CARGO_TARGET_DIR=$TGT cargo build --release --bin pq_vamana --bin rabitq_gate --bin rq2_gorder --bin b27_lightfoot_edges" || exit 1
for b in pq_vamana rabitq_gate rq2_gorder b27_lightfoot_edges; do
  [ -x "$TGT/release/$b" ] || { echo "=== STAGE build_bins HARD FAIL: $TGT/release/$b missing ===" >> "$M"; exit 1; }
done

# ---- S2a: PQ32 build-space codes (NG = 128/4 = 32 groups, 32B rows) ----
run_stage pq32 3 "$PY" $REPO/scripts/step4/b27_dgen_sift_pack_pq96.py "$PAY" "$PQN" "$PQNJ" 128 || exit 1
[ -s "$PQN" ] && [ -s "$PQNJ" ] || { echo "=== STAGE pq32 HARD FAIL ===" >> "$M"; exit 1; }

# ---- S2b-i: 1-bit native pack (d=128: 16B codes; generates the Haar P +
#      raw norms; --prefix sift1m_native_ namespaces every output) ----
run_stage pack1 3 "$PY" $REPO/scripts/step4/pack_rabitq.py --m 1 --d 128 \
  --payload "$PAY" --outdir "$DS" --queries "$QRY" --prefix sift1m_native_ || exit 1
[ -s "$DS/sift1m_native_rabitq_P_m1.f32" ] && [ -s "$DS/sift1m_native_rabitq_norm_m1.f32" ] || { echo "=== STAGE pack1 HARD FAIL ===" >> "$M"; exit 1; }

# ---- S2b-ii: 2-bit 32B codes (champion walk codec at native d; pearson QA) ----
run_stage pack2 3 "$PY" $REPO/scripts/step4/pack_rabitq2.py \
  --payload "$PAY" --outdir "$DS" --d 128 --prefix sift1m_native_ || exit 1
for f in sift1m_native_rabitq2_codes_m1.u8 sift1m_native_rabitq2_sv_m1.f32 sift1m_native_rabitq2_rv_m1.f32 sift1m_native_rabitq2_levels.f32; do
  [ -s "$DS/$f" ] || { echo "=== STAGE pack2 HARD FAIL: $DS/$f missing ===" >> "$M"; exit 1; }
done

# ---- S3: vamana build (yahoo-champion params R=64 L=200 alpha=1.05
#      f32-prune; ~40-80 min INFERRED from the padded SIFT build) ----
if [ ! -s "$L/b27_natived_sift_stage_graph.done" ]; then
  run_stage graph 2 env YP_R=64 YP_L=200 YP_ALPHA_MILLI=1050 YP_PRUNE_MODE=f32 \
    "$TGT/release/pq_vamana" "$PQN" "$PQNJ" "$PAY" "$GRAPH" || exit 1
fi
[ -s "$GRAPH" ] || { echo "=== STAGE graph HARD FAIL: $GRAPH missing/empty ===" >> "$M"; exit 1; }
ls -la "$GRAPH" >> "$M"

# ---- S4: gorder (hardcoded output names -> rename wrapper, b22 pattern) ----
if [ ! -s "$L/b27_natived_sift_stage_gorder.done" ]; then
  run_stage gorder 2 bash -c "rm -rf $GOUT && '$TGT/release/rq2_gorder' '$GRAPH' '$DS/sift1m_native_rabitq2_codes_m1.u8' '$DS/sift1m_native_rabitq2_sv_m1.f32' '$DS/sift1m_native_rabitq2_rv_m1.f32' '$DS/sift1m_native_rabitq_norm_m1.f32' '$GOUT'" || exit 1
fi
grep -q "EDGE MULTISET INVARIANT PASS" "$M" || { echo "=== STAGE gorder HARD FAIL: edge-multiset invariant line missing ===" >> "$M"; exit 1; }
if [ ! -s "$L/b27_natived_sift_stage_rename.done" ]; then
  run_stage rename 2 bash -c "
    set -e
    ls -la $GOUT
    g=\$(ls $GOUT/*_gorder.ypfl)
    mv \$g $GGRAPH
    mv $GOUT/rq2_codes_gorder.u8 $DS/sift1m_native_rq2_codes_gorder.u8
    mv $GOUT/rabitq2_sv_gorder.f32 $DS/sift1m_native_rabitq2_sv_gorder.f32
    mv $GOUT/rabitq2_rv_gorder.f32 $DS/sift1m_native_rabitq2_rv_gorder.f32
    mv $GOUT/rabitq_norm_gorder.f32 $DS/sift1m_native_rabitq_norm_gorder.f32
    mv $GOUT/rq2_gorder_map.u32 $DS/sift1m_native_rq2_gorder_map.u32
    rmdir $GOUT
    ls -la $GGRAPH $DS/sift1m_native_rq2_codes_gorder.u8 $DS/sift1m_native_rabitq2_sv_gorder.f32 \
            $DS/sift1m_native_rabitq2_rv_gorder.f32 $DS/sift1m_native_rabitq_norm_gorder.f32 \
            $DS/sift1m_native_rq2_gorder_map.u32
  " || exit 1
fi

# ---- S5: LIGHTFOOT edges (built-in FNV tripwire, refuse-overwrite) ----
if [ ! -s "$L/b27_natived_sift_stage_lightfoot.done" ]; then
  run_stage lightfoot 3 "$TGT/release/b27_lightfoot_edges" "$GGRAPH" "$LF" 64 || exit 1
fi
[ -s "$LF" ] || { echo "=== STAGE lightfoot HARD FAIL: $LF missing ===" >> "$M"; exit 1; }
grep -q "TRIPWIRE PASS" "$M" || { echo "=== STAGE lightfoot HARD FAIL: FNV tripwire line missing ===" >> "$M"; exit 1; }
ls -la "$LF" >> "$M"

# ---- S7: gate + efEDGE coarse ladder, LF-direct layout, nq=10000, reps=2 ----
GATE_ARGS="$DS/sift1m_native_rq2_codes_gorder.u8 $DS/sift1m_native_rabitq2_sv_gorder.f32 $DS/sift1m_native_rabitq_norm_gorder.f32 $DS/sift1m_native_rabitq_P_m1.f32 $GGRAPH $PAY $GT 10000 $DS/sift1m_native_rabitq2_levels.f32 $DS/sift1m_native_rabitq2_rv_gorder.f32"
BASE_ENV="YP_LIGHTFOOT=$LF YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1"
if [ ! -s "$L/b27_natived_sift_stage_gates.done" ]; then
  run_stage gates 2 bash -c "
    echo '=== GATE argv: $BIN $GATE_ARGS ===' >> $M
    echo '--- NATIVEd SIFT warmup (tripwire: LIGHTFOOT attached + NATIVEd d=128) $(date) ---' >> $L/b27_natived_sift_gates.log
    env $BASE_ENV '$BIN' $GATE_ARGS >> $L/b27_natived_sift_gates.log 2>&1 || exit 1
    grep -q 'LIGHTFOOT flat edge array attached' $L/b27_natived_sift_gates.log || { echo '=== WARMUP HARD FAIL: LIGHTFOOT attach line missing ===' >> $M; exit 1; }
    grep -q 'NATIVEd: d=128' $L/b27_natived_sift_gates.log || { echo '=== WARMUP HARD FAIL: NATIVEd d=128 line missing ===' >> $M; exit 1; }
    for pass in 1 2; do
      for ef in 512 1024 1536 2048 3072; do
        echo \"--- NATIVEd SIFT pass\$pass ef\$ef \$(date) ---\" >> $L/b27_natived_sift_gates.log
        env $BASE_ENV YP_EFS=\$ef '$BIN' $GATE_ARGS >> $L/b27_natived_sift_gates.log 2>&1 || exit 1
      done
    done
  " || exit 1
fi

echo "=== B27 NATIVEd SIFT-1M CHAIN COMPLETE $(date) ===" >> "$M"
grep '\[gate\]' $L/b27_natived_sift_gates.log >> "$M" 2>&1 || true
touch "$L/b27_natived_sift_complete.marker"
