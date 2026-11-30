#!/bin/bash
# B21 DENSE-B (R=128 L=200 ALPHA=1.1 f32) build + tcoloc + gates. Disk freed to 23GB
# during DENSE-A (iCloud eviction) -> B now fits (~9.5GB). P27 kit, detached.
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
L=~/yp_ann/logs
M=~/yp_ann/logs/b21b_chain.log
D=~/yp_ann/data/step4
V=~/yp_ann/data/vibe
GRAPH=$V/yahoo_dense_b_r128_a11.ypfl
TCOLOC=$D/rabitq2_ypt2_dense_b.bin
TGT=/tmp/yp_b17_target
BIN=$TGT/release/rabitq_gate
rm -f $L/b21b_stage*.done

run_stage() {
  local name=$1; shift; local tries=$1; shift
  local i
  for i in $(seq 1 $tries); do
    echo "=== STAGE $name attempt $i/$tries $(date) ===" >> "$M"
    if "$@" >> "$M" 2>&1; then
      echo "=== STAGE $name OK $(date) ===" >> "$M"
      touch $L/b21b_stage_${name}.done
      return 0
    fi
    echo "=== STAGE $name FAILED attempt $i $(date) — backoff 120s ===" >> "$M"
    sleep 120
  done
  echo "=== STAGE $name HARD FAIL $(date) ===" >> "$M"
  return 1
}

echo "=== B21B CHAIN START $(date) ===" > "$M"
df -h / >> "$M" 2>&1
for f in $V/yahoo-minilm_pq96_96.u8 $V/yahoo-minilm_pq96_96.json $V/yahoo-minilm_payload256.f32; do
  [ -s "$f" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing $f ===" >> "$M"; exit 1; }
done
echo "=== PRE-FLIGHT OK $(date) ===" >> "$M"

if [ ! -s $L/b21b_stage_graph.done ]; then
  run_stage graph 2 env YP_R=128 YP_L=200 YP_ALPHA_MILLI=1100 YP_PRUNE_MODE=f32 \
    $TGT/release/pq_vamana $V/yahoo-minilm_pq96_96.u8 $V/yahoo-minilm_pq96_96.json \
    $V/yahoo-minilm_payload256.f32 $GRAPH || exit 1
fi
[ -s "$GRAPH" ] || { echo "=== STAGE graph HARD FAIL: $GRAPH missing/empty ===" >> "$M"; exit 1; }
ls -la "$GRAPH" >> "$M"

if [ ! -s $L/b21b_stage_tcoloc.done ]; then
  run_stage tcoloc 3 $TGT/release/rq2_tcoloc $D/rabitq2_codes_m1.u8 $GRAPH $TCOLOC || exit 1
fi
[ -s "$TCOLOC" ] || { echo "=== STAGE tcoloc HARD FAIL: $TCOLOC missing/empty ===" >> "$M"; exit 1; }
ls -la "$TCOLOC" >> "$M"

ARGS="$D/rabitq2_codes_m1.u8 $D/rabitq2_sv_m1.f32 $D/rabitq_norm_m1.f32 $D/rabitq_P_m1.f32 $GRAPH $V/yahoo-minilm_payload256.f32 $V/yahoo-minilm_gt100.npy 200 $D/rabitq2_levels.f32 $D/rabitq2_rv_m1.f32"
BASE_ENV="YP_TCOLOC=$TCOLOC YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1"
run_stage gates 2 bash -c "
  echo '--- B21B warmup \$(date) ---' >> $L/b21b_gates.log
  env $BASE_ENV $BIN $ARGS >> $L/b21b_gates.log 2>&1
  for pass in 1 2; do
    for ef in 1024 1536 2048; do
      echo \"--- B21B pass\$pass ef\$ef \$(date) ---\" >> $L/b21b_gates.log 2>&1
      env $BASE_ENV YP_EFS=\$ef $BIN $ARGS >> $L/b21b_gates.log 2>&1 || exit 1
    done
  done
" || exit 1

echo "=== B21B CHAIN COMPLETE $(date) ===" >> "$M"
grep '\[gate\]' $L/b21b_gates.log >> "$M" 2>&1
touch $L/b21b_chain_complete.marker
