#!/bin/bash
# gf_cg_cell5.sh — GF_CG CELL #5 (PREP AUDIT) wrapper, 2026-10-26.
# Standalone prep-only micro-bench (src/bin/gf_cg_prep_bench.rs; NO graph
# load; real queries; champion's exact prep path). PRE-REG: ledger ~02:05.
# Verdict bar: prep share of e2e <=5% = no leverage; >10% = attack list;
# 5-10% = measured, listed, no attack. SILICON: M3 Pro* SCOUT (Xeon=M3/2.4).
# Usage: gf_cg_cell5.sh [reps]
set -u
REPO=/Users/mac/yellow_phoenix
DS=$REPO/data/step4_sift; GF=$REPO/data/step4/gf; V=$REPO/data/vibe
REPS=${1:-4}
BIN=/tmp/yp_cg_prep_target/release/gf_cg_prep_bench
[ -x "$BIN" ] || {
  cd "$REPO" && YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026" \
    CARGO_TARGET_DIR=/tmp/yp_cg_prep_target cargo build --release --bin gf_cg_prep_bench || exit 1
}
exec "$BIN" "$GF/gf_sift_bq8_r32_l400_h2ssg_codes.u8" \
  "$GF/gf_sift_bq8_r32_l400_h2ssg_sv.f32" "$GF/gf_sift_bq8_r32_l400_h2ssg_norm.f32" \
  "$DS/sift1m_native_rabitq_P_m1.f32" "$DS/sift1m_native_rabitq2_levels.f32" \
  "$GF/gf_sift_bq8_r32_l400_h2ssg_rv.f32" "$V/sift1m_gfsb_gtexact100.queries.f32" 10000 "$REPS"
