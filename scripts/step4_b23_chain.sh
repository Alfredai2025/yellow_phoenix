#!/bin/bash
# B23 D2 — THE HALF-SIZE SUITCASE: code-matched 1-bit vamana (R64/L200/a1.05,
# YP_PRUNE_MODE=rabitq1) -> yahoo_dense_m_r64_a105_rabitq1.ypfl + YPT1 48B tcoloc.
# P27 kit: per-stage retries, loud banners, completion markers, nohup-detached,
# lid-close freeze-safe. Pre-registered in STEP4_STATE.md T5 (D2 HANDOFF).
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
L=~/yp_ann/logs
M=~/yp_ann/logs/b23_chain.log
D=~/yp_ann/data/step4
V=~/yp_ann/data/vibe
REPO=~/yellow_phoenix
GRAPH=$V/yahoo_dense_m_r64_a105_rabitq1.ypfl
TCOLOC=$D/rabitq1_ypt1_dense_m.bin
TGT=/tmp/yp_b23_target
BIN=$TGT/release/rabitq_gate
rm -f $L/b23_stage*.done $L/b23_complete.marker

run_stage() {
  local name=$1; shift; local tries=$1; shift
  local i
  for i in $(seq 1 $tries); do
    echo "=== STAGE $name attempt $i/$tries $(date) ===" >> "$M"
    if "$@" >> "$M" 2>&1; then
      echo "=== STAGE $name OK $(date) ===" >> "$M"
      touch $L/b23_stage_${name}.done
      return 0
    fi
    echo "=== STAGE $name FAILED attempt $i $(date) — backoff 120s ===" >> "$M"
    sleep 120
  done
  echo "=== STAGE $name HARD FAIL $(date) ===" >> "$M"
  return 1
}

echo "=== B23 D2 CHAIN START $(date) ===" > "$M"
df -h / >> "$M" 2>&1
# pre-flight: the files that ACTUALLY feed the chain (measured names, not guessed)
for f in $V/yahoo-minilm_pq96_96.u8 $V/yahoo-minilm_pq96_96.json $V/yahoo-minilm_payload256.f32 \
         $D/rabitq_codes_m1.u8 $D/rabitq_sv_m1.f32 $D/rabitq_norm_m1.f32 $D/rabitq_P_m1.f32 \
         $V/yahoo-minilm_gt100.npy $BIN; do
  [ -s "$f" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing $f ===" >> "$M"; exit 1; }
done
ls -la $D/rabitq_codes_m1.u8 $D/rabitq_sv_m1.f32 $D/rabitq_norm_m1.f32 $D/rabitq_P_m1.f32 >> "$M"
AVAIL_GB=$(df -g / | awk 'NR==2{print $4}')
echo "=== PRE-FLIGHT OK avail=${AVAIL_GB}G $(date) ===" >> "$M"
if [ "$AVAIL_GB" -lt 6 ]; then echo "=== PRE-FLIGHT HARD FAIL: <6G avail ===" >> "$M"; exit 1; fi

# code delta already committed (642ab5de, 93596f6c, a6ee0865); binaries current
run_stage build 2 bash -c "cd $REPO && CARGO_TARGET_DIR=$TGT cargo build --release --bin pq_vamana --bin rabitq_gate --bin rq1_tcoloc" || exit 1

if [ ! -s $L/b23_stage_graph.done ]; then
  run_stage graph 2 env YP_R=64 YP_L=200 YP_ALPHA_MILLI=1050 YP_PRUNE_MODE=rabitq1 \
    YP_RQ1_CODES=$D/rabitq_codes_m1.u8 YP_RQ1_SV=$D/rabitq_sv_m1.f32 \
    YP_RQ1_NORM=$D/rabitq_norm_m1.f32 YP_RQ1_P=$D/rabitq_P_m1.f32 \
    $TGT/release/pq_vamana $V/yahoo-minilm_pq96_96.u8 $V/yahoo-minilm_pq96_96.json \
    $V/yahoo-minilm_payload256.f32 $GRAPH || exit 1
fi
[ -s "$GRAPH" ] || { echo "=== STAGE graph HARD FAIL: $GRAPH missing/empty ===" >> "$M"; exit 1; }
ls -la "$GRAPH" >> "$M"

if [ ! -s $L/b23_stage_tcoloc.done ]; then
  run_stage tcoloc 3 $TGT/release/rq1_tcoloc $D/rabitq_codes_m1.u8 $GRAPH $TCOLOC || exit 1
fi
[ -s "$TCOLOC" ] || { echo "=== STAGE tcoloc HARD FAIL: $TCOLOC missing/empty ===" >> "$M"; exit 1; }
ls -la "$TCOLOC" >> "$M"

# tripwire gate: full-graph YPT1 pairing check (smoke graph verified 0 rows —
# deg-0 sampling; this is the real one)
echo "=== STAGE tripwire $(date) ===" >> "$M"
D2_ARGS="$D/rabitq_codes_m1.u8 $D/rabitq_sv_m1.f32 $D/rabitq_norm_m1.f32 $D/rabitq_P_m1.f32 $GRAPH $V/yahoo-minilm_payload256.f32 $V/yahoo-minilm_gt100.npy 5"
env YP_TCOLOC=$TCOLOC YP_EFS=128 YP_CAND=500 YP_REPS=1 YP_BAND=1 $BIN $D2_ARGS >> "$M" 2>&1 || {
  echo "=== STAGE tripwire HARD FAIL $(date) ===" >> "$M"; exit 1; }
grep "tripwire" "$M" >> "$M" 2>&1

echo "=== B23 D2 CHAIN COMPLETE $(date) ===" >> "$M"
touch $L/b23_complete.marker
