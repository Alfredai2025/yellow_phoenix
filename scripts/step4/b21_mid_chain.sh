#!/bin/bash
# B21 D1 MIDDLE DIAL — R=64 L=200 ALPHA=1.05 f32 -> yahoo_dense_m_r64_a105.
# Last D1 cell: does degree ~20-25 shave pops without fattening stops?
# P27 kit: per-stage retries, loud banners, completion markers, nohup-detached.
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
L=~/yp_ann/logs
M=~/yp_ann/logs/b21_mid_chain.log
D=~/yp_ann/data/step4
V=~/yp_ann/data/vibe
REPO=~/yellow_phoenix
GRAPH=$V/yahoo_dense_m_r64_a105.ypfl
TCOLOC=$D/rabitq2_ypt2_dense_m.bin
TGT=/tmp/yp_b17_target
BIN=$TGT/release/rabitq_gate
rm -f $L/b21_mid_stage*.done $L/b21_mid_complete.marker

run_stage() {
  local name=$1; shift; local tries=$1; shift
  local i
  for i in $(seq 1 $tries); do
    echo "=== STAGE $name attempt $i/$tries $(date) ===" >> "$M"
    if "$@" >> "$M" 2>&1; then
      echo "=== STAGE $name OK $(date) ===" >> "$M"
      touch $L/b21_mid_stage_${name}.done
      return 0
    fi
    echo "=== STAGE $name FAILED attempt $i $(date) — backoff 120s ===" >> "$M"
    sleep 120
  done
  echo "=== STAGE $name HARD FAIL $(date) ===" >> "$M"
  return 1
}

echo "=== B21 MID CHAIN START $(date) ===" > "$M"
df -h / >> "$M" 2>&1
for f in $V/yahoo-minilm_pq96_96.u8 $V/yahoo-minilm_pq96_96.json $V/yahoo-minilm_payload256.f32 \
         $D/rabitq2_codes_m1.u8 $D/rabitq2_sv_m1.f32 $D/rabitq_norm_m1.f32 $D/rabitq_P_m1.f32 \
         $D/rabitq2_levels.f32 $D/rabitq2_rv_m1.f32 $V/yahoo-minilm_gt100.npy; do
  [ -s "$f" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing $f ===" >> "$M"; exit 1; }
done
AVAIL_GB=$(df -g / | awk 'NR==2{print $4}')
echo "=== PRE-FLIGHT OK avail=${AVAIL_GB}G $(date) ===" >> "$M"

run_stage build_gate 2 bash -c "cd $REPO && CARGO_TARGET_DIR=$TGT cargo build --release --bin pq_vamana --bin rabitq_gate --bin rq2_tcoloc" || exit 1

if [ ! -s $L/b21_mid_stage_graph.done ]; then
  run_stage graph 2 env YP_R=64 YP_L=200 YP_ALPHA_MILLI=1050 YP_PRUNE_MODE=f32 \
    $TGT/release/pq_vamana $V/yahoo-minilm_pq96_96.u8 $V/yahoo-minilm_pq96_96.json \
    $V/yahoo-minilm_payload256.f32 $GRAPH || exit 1
fi
[ -s "$GRAPH" ] || { echo "=== STAGE graph HARD FAIL: $GRAPH missing/empty ===" >> "$M"; exit 1; }
ls -la "$GRAPH" >> "$M"

if [ ! -s $L/b21_mid_stage_tcoloc.done ]; then
  run_stage tcoloc 3 $TGT/release/rq2_tcoloc $D/rabitq2_codes_m1.u8 $GRAPH $TCOLOC || exit 1
fi
[ -s "$TCOLOC" ] || { echo "=== STAGE tcoloc HARD FAIL: $TCOLOC missing/empty ===" >> "$M"; exit 1; }
ls -la "$TCOLOC" >> "$M"

ARGS="$D/rabitq2_codes_m1.u8 $D/rabitq2_sv_m1.f32 $D/rabitq_norm_m1.f32 $D/rabitq_P_m1.f32 $GRAPH $V/yahoo-minilm_payload256.f32 $V/yahoo-minilm_gt100.npy 200 $D/rabitq2_levels.f32 $D/rabitq2_rv_m1.f32"
BASE_ENV="YP_TCOLOC=$TCOLOC YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1"
run_stage gates 2 bash -c "
  echo '--- B21-MID warmup \$(date) ---' >> $L/b21_mid_gates.log
  env $BASE_ENV $BIN $ARGS >> $L/b21_mid_gates.log 2>&1
  for pass in 1 2; do
    for ef in 1536 2048; do
      echo \"--- B21-MID pass\$pass ef\$ef \$(date) ---\" >> $L/b21_mid_gates.log
      env $BASE_ENV YP_EFS=\$ef $BIN $ARGS >> $L/b21_mid_gates.log 2>&1 || exit 1
    done
  done
" || exit 1

echo "=== B21 MID CHAIN COMPLETE $(date) ===" >> "$M"
grep '\[gate\]' $L/b21_mid_gates.log >> "$M" 2>&1
touch $L/b21_mid_complete.marker
