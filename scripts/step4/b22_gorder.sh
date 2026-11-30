#!/bin/bash
# B22 TASK 1 — GORDER THE MID GRAPH (yahoo_dense_m_r64_a105.ypfl) + tcoloc rebuild + tripwire.
# B3 pattern: rq2_gorder -> _gorder suffix artifacts (codes/sv/rv/norm/map/graph),
# edge-multiset FNV invariant loud in-binary; then rq2_tcoloc on the relabeled
# pair; then one gate warmup fires the built-in YPT2 tripwire (256 nodes).
# P27 kit: per-stage retries, loud banners, completion markers, nohup-detached.
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
L=~/yp_ann/logs
M=$L/b22_gorder.log
D=~/yp_ann/data/step4
V=~/yp_ann/data/vibe
TGT=/tmp/yp_b17_target
SRC_GRAPH=$V/yahoo_dense_m_r64_a105.ypfl
OUT_TMP=$D/b22_gorder_out_tmp
# renamed (B3 pattern, dense-m scoped — never clobbers the original-graph gorder set)
G_GRAPH=$V/yahoo_dense_m_r64_a105_gorder.ypfl
G_CODES=$D/rq2_codes_gorder_dense_m.u8
G_SV=$D/rabitq2_sv_gorder_dense_m.f32
G_RV=$D/rabitq2_rv_gorder_dense_m.f32
G_NORM=$D/rabitq_norm_gorder_dense_m.f32
G_MAP=$D/rq2_gorder_map_dense_m.u32
G_TCOLOC=$D/rabitq2_ypt2_dense_m_gorder.bin
rm -f $L/b22_stage*.done $L/b22_gorder_complete.marker

run_stage() {
  local name=$1; shift; local tries=$1; shift
  local i
  for i in $(seq 1 $tries); do
    echo "=== STAGE $name attempt $i/$tries $(date) ===" >> "$M"
    if "$@" >> "$M" 2>&1; then
      echo "=== STAGE $name OK $(date) ===" >> "$M"
      touch $L/b22_stage_${name}.done
      return 0
    fi
    echo "=== STAGE $name FAILED attempt $i $(date) — backoff 120s ===" >> "$M"
    sleep 120
  done
  echo "=== STAGE $name HARD FAIL $(date) ===" >> "$M"
  return 1
}

echo "=== B22 GORDER CHAIN START $(date) ===" > "$M"
df -h / >> "$M" 2>&1
for f in $SRC_GRAPH $D/rabitq2_codes_m1.u8 $D/rabitq2_sv_m1.f32 $D/rabitq2_rv_m1.f32 \
         $D/rabitq_norm_m1.f32 $TGT/release/rq2_gorder $TGT/release/rq2_tcoloc \
         $TGT/release/rabitq_gate $V/yahoo-minilm_payload256.f32 $V/yahoo-minilm_gt100.npy \
         $D/rabitq2_levels.f32; do
  [ -s "$f" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing $f ===" >> "$M"; exit 1; }
done
AVAIL_GB=$(df -g / | awk 'NR==2{print $4}')
[ "$AVAIL_GB" -ge 10 ] || { echo "=== PRE-FLIGHT HARD FAIL: only ${AVAIL_GB}G avail (need >=10) ===" >> "$M"; exit 1; }
echo "=== PRE-FLIGHT OK avail=${AVAIL_GB}G $(date) ===" >> "$M"

if [ ! -s $L/b22_stage_gorder.done ]; then
  run_stage gorder 2 bash -c "rm -rf $OUT_TMP && $TGT/release/rq2_gorder $SRC_GRAPH $D/rabitq2_codes_m1.u8 $D/rabitq2_sv_m1.f32 $D/rabitq2_rv_m1.f32 $D/rabitq_norm_m1.f32 $OUT_TMP" || exit 1
fi
grep -q "EDGE MULTISET INVARIANT PASS" "$M" || { echo "=== STAGE gorder HARD FAIL: edge-multiset invariant line missing ===" >> "$M"; exit 1; }
ls -la $OUT_TMP >> "$M"

if [ ! -s $L/b22_stage_rename.done ]; then
  run_stage rename 2 bash -c "
    set -e
    [ -s $OUT_TMP/yahoo_pq96_vamana_r64l200_f32build_gorder.ypfl ]
    [ -s $OUT_TMP/rq2_codes_gorder.u8 ]
    [ -s $OUT_TMP/rabitq2_sv_gorder.f32 ]
    [ -s $OUT_TMP/rabitq2_rv_gorder.f32 ]
    [ -s $OUT_TMP/rabitq_norm_gorder.f32 ]
    [ -s $OUT_TMP/rq2_gorder_map.u32 ]
    mv $OUT_TMP/yahoo_pq96_vamana_r64l200_f32build_gorder.ypfl $G_GRAPH
    mv $OUT_TMP/rq2_codes_gorder.u8 $G_CODES
    mv $OUT_TMP/rabitq2_sv_gorder.f32 $G_SV
    mv $OUT_TMP/rabitq2_rv_gorder.f32 $G_RV
    mv $OUT_TMP/rabitq_norm_gorder.f32 $G_NORM
    mv $OUT_TMP/rq2_gorder_map.u32 $G_MAP
    rmdir $OUT_TMP
    ls -la $G_GRAPH $G_CODES $G_SV $G_RV $G_NORM $G_MAP
  " || exit 1
fi

if [ ! -s $L/b22_stage_tcoloc.done ]; then
  run_stage tcoloc 3 $TGT/release/rq2_tcoloc $G_CODES $G_GRAPH $G_TCOLOC || exit 1
fi
[ -s "$G_TCOLOC" ] || { echo "=== STAGE tcoloc HARD FAIL: $G_TCOLOC missing/empty ===" >> "$M"; exit 1; }
ls -la "$G_TCOLOC" >> "$M"

# Tripwire: one warmup gate invocation on the relabeled pair; the gate verifies
# 256 nodes / 5746 lane-rows of the tcoloc attachment at load (tripwire PASSED line).
if [ ! -s $L/b22_stage_tripwire.done ]; then
  run_stage tripwire 2 env YP_TCOLOC=$G_TCOLOC YP_BAND=1 YP_EFS=128 YP_CAND=500 YP_REPS=1 \
    $TGT/release/rabitq_gate $G_CODES $G_SV $G_NORM $D/rabitq_P_m1.f32 $G_GRAPH \
    $V/yahoo-minilm_payload256.f32 $V/yahoo-minilm_gt100.npy 200 $D/rabitq2_levels.f32 $G_RV || exit 1
fi
grep -q "tripwire PASSED" "$M" || { echo "=== STAGE tripwire HARD FAIL: tripwire PASSED line missing ===" >> "$M"; exit 1; }

echo "=== B22 GORDER CHAIN COMPLETE $(date) ===" >> "$M"
touch $L/b22_gorder_complete.marker
