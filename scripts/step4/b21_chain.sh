#!/bin/bash
# B21 D1 DENSE-GRAPH CAMPAIGN — DENSE-A build + tcoloc + gates (P27 kit).
# Disk pre-flight: 14GB avail at arm time -> DENSE-A only (~7GB); DENSE-B SKIPPED
# (would need ~9.5GB more; brief: build smaller ones only if short, note it).
# All work in ~/yellow_phoenix (exclusive), commits LOCAL, no push.
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
L=~/yp_ann/logs
M=~/yp_ann/logs/b21_chain.log
D=~/yp_ann/data/step4
V=~/yp_ann/data/vibe
REPO=~/yellow_phoenix
GRAPH=$V/yahoo_dense_a_r64_a10.ypfl
TCOLOC=$D/rabitq2_ypt2_dense_a.bin
TGT=/tmp/yp_b17_target   # incremental target dir (reused sources = current tree verified by rebuild)
BIN=$TGT/release/rabitq_gate
rm -f $L/b21_stage*.done

run_stage() { # name tries cmd...
  local name=$1; shift; local tries=$1; shift
  local i
  for i in $(seq 1 $tries); do
    echo "=== STAGE $name attempt $i/$tries $(date) ===" >> "$M"
    if "$@" >> "$M" 2>&1; then
      echo "=== STAGE $name OK $(date) ===" >> "$M"
      touch $L/b21_stage_${name}.done
      return 0
    fi
    echo "=== STAGE $name FAILED attempt $i $(date) — backoff 120s ===" >> "$M"
    sleep 120
  done
  echo "=== STAGE $name HARD FAIL $(date) ===" >> "$M"
  return 1
}

echo "=== B21 CHAIN START $(date) ===" > "$M"
df -h / >> "$M" 2>&1

# ---- STAGE pre: sanity ----
for f in $V/yahoo-minilm_pq96_96.u8 $V/yahoo-minilm_pq96_96.json $V/yahoo-minilm_payload256.f32 \
         $D/rabitq2_codes_m1.u8 $D/rabitq2_sv_m1.f32 $D/rabitq_norm_m1.f32 $D/rabitq_P_m1.f32 \
         $D/rabitq2_levels.f32 $D/rabitq2_rv_m1.f32 $V/yahoo-minilm_gt100.npy; do
  [ -s "$f" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing $f ===" >> "$M"; exit 1; }
done
echo "=== PRE-FLIGHT OK $(date) ===" >> "$M"

# ---- STAGE build_gate: current-tree binaries ----
run_stage build_gate 2 bash -c "cd $REPO && CARGO_TARGET_DIR=$TGT cargo build --release --bin pq_vamana --bin rabitq_gate --bin rq2_tcoloc" || exit 1
[ -x $TGT/release/pq_vamana ] && [ -x $BIN ] && [ -x $TGT/release/rq2_tcoloc ] || { echo "=== STAGE build_gate HARD FAIL: binaries missing ===" >> "$M"; exit 1; }

# ---- STAGE graph: DENSE-A R=64 L=200 ALPHA=1.0 f32 mode ----
if [ ! -s $L/b21_stage_graph.done ]; then
  run_stage graph 2 env YP_R=64 YP_L=200 YP_ALPHA_MILLI=1000 YP_PRUNE_MODE=f32 \
    $TGT/release/pq_vamana $V/yahoo-minilm_pq96_96.u8 $V/yahoo-minilm_pq96_96.json \
    $V/yahoo-minilm_payload256.f32 $GRAPH || exit 1
fi
[ -s "$GRAPH" ] || { echo "=== STAGE graph HARD FAIL: $GRAPH missing/empty ===" >> "$M"; exit 1; }
ls -la "$GRAPH" >> "$M"

# ---- STAGE tcoloc: YPT2 blocks + tripwire happens at gate attach ----
if [ ! -s $L/b21_stage_tcoloc.done ]; then
  run_stage tcoloc 3 $TGT/release/rq2_tcoloc $D/rabitq2_codes_m1.u8 $GRAPH $TCOLOC || exit 1
fi
[ -s "$TCOLOC" ] || { echo "=== STAGE tcoloc HARD FAIL: $TCOLOC missing/empty ===" >> "$M"; exit 1; }
ls -la "$TCOLOC" >> "$M"

# ---- STAGE gates: ef {1024,1536,2048} x2 paired passes, nq200, reps2 ----
ARGS="$D/rabitq2_codes_m1.u8 $D/rabitq2_sv_m1.f32 $D/rabitq_norm_m1.f32 $D/rabitq_P_m1.f32 $GRAPH $V/yahoo-minilm_payload256.f32 $V/yahoo-minilm_gt100.npy 200 $D/rabitq2_levels.f32 $D/rabitq2_rv_m1.f32"
BASE_ENV="YP_TCOLOC=$TCOLOC YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1"
run_stage gates 2 bash -c "
  echo '--- B21 warmup \$(date) ---' >> $L/b21_gates.log
  env $BASE_ENV $BIN $ARGS >> $L/b21_gates.log 2>&1
  for pass in 1 2; do
    for ef in 1024 1536 2048; do
      echo \"--- B21 pass\$pass ef\$ef \$(date) ---\" >> $L/b21_gates.log
      env $BASE_ENV YP_EFS=\$ef $BIN $ARGS >> $L/b21_gates.log 2>&1 || exit 1
    done
  done
" || exit 1

echo "=== B21 CHAIN COMPLETE $(date) ===" >> "$M"
grep '\[gate\]' $L/b21_gates.log >> "$M" 2>&1
touch $L/b21_chain_complete.marker
