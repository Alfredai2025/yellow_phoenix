#!/bin/bash
# gf_elp_chain.sh — GLASSFOOT ELPIS arm (gf_elp): clustered-graph build+gate.
# (execution rules REGISTRY_GLASSFOOT_20261021.md). Namespace gf_elp*.
#
# QUESTION: does an ELPIS-VLDB'23-STYLE clustered graph (published IDEA:
# clustered insertion + inter-cluster routing at smaller effective beam;
# own-code reimplementation in pq_vamana YP_GF_CLUSTER=K, no code copying)
# beat the h2+ssg composition champion at parity recall@10 on the SAME walk
# chassis? This is the LAST architecture-class construction arm of the night.
#
# SCHEME AS BUILT (pq_vamana YP_GF_CLUSTER=256, all env-gated, OFF=bit-identical
# — verified on a 3000-node subset: edge_fnv a1e16748108f56c0 identical to the
# pre-arm binary):
#   (1) PARTITION: k-means++ + Lloyd (xorshift seed 20261022, 50k seed sample,
#       100k Lloyd sample, 8 iters, f32 L2 native-128) + FULL 1M assignment;
#       center snapped to nearest real point = cluster medoid.
#   (2) GROUPED INSERTION: vamana core passes visit nodes cluster-by-cluster
#       (shuffled cluster blocks, shuffled within).
#   (3) DEGREE SPLIT: intra prune cap R_intra = 32-8 = 24 (YP_GF_RBRIDGE=8).
#   (4) TOP-LEVEL MINI-VAMANA: dense prune of all K medoid pairs with the SAME
#       active recipe rule (h2>ssg), capped at RTOP=8 neighbor clusters.
#   (5) BRIDGES: per node, per top-level neighbor cluster: ONE directed edge
#       to the nearest of {that cluster's medoid + 32 evenly-spaced members}
#       (YP_GF_BSAMPLE=32; a full per-node scan of the neighbor cluster is
#       O(n*8*|c2|) ~ 26B evals at 1M — ruled out); dedup vs intra edges;
#       total out-degree <= 32 -> lightfoot k64 format unchanged (max_deg 64).
#
# PRE-REGISTERED (anti-circle rule 3, logged before any build):
#  PREDICTION: parity-pops@0.90@10 -2..-10% vs 56.7 (night prior: NSG 0..-1%,
#    multi-entry -1..-3%; construction saturating but clustered order is the
#    one architecture class not yet measured; intra cap 24 may COST pops, the
#    bridges must repay it).
#  KEEP (mission pre-reg): parity-pops -15%+ (<=48.2 pops at 0.90@10 parity).
#  MARGINAL: -5..-15% (report, no adoption).
#  KILL: >-5% or worse -> construction axis CLOSES with the night's full numbers.
#  Also recorded: evals at parity (floor ~1750 matters as much as pops).
#  Build-time cap: <=3x champion build (~1524s) -> kill build leg if exceeded.
#
# CHAMPION REFERENCE (composition, same-night, banked): h2ssg ef1320 =
# 0.9003@10/56.7p/1746e (the 0.90 bar); ef1484 = 0.9188/65.3p; full ladder
# ef512 0.6174/41.0/1051 | ef768 0.7806/41.8/1053 | ef1024 0.8574/49.8/1257 |
# ef1280 0.9006/64.8/1625 | ef1536 0.9285/80.4/2010 | ef2048 0.9586/113.5/2823.
#
# P27 kit: run_stage retries (build>=2, gates>=2), markers skip, LOUD
# banners, pre-flight ls of REAL files vs args, nohup-detached, chain log
# w/ timestamps, no caffeinate. Protocol v1: gate logs argv+env; raw runs
# -> gf_elp_runs/; [gate] summaries -> gf_elp_gates.log. All timings SCOUT
# (M3, Xeon=M3/2.4); counters/recall deterministic. ONE live build: this
# chain is the only builder in the repo (repo exclusivity).
#
# DISK DISCLOSURE (loud): df shows ~36GiB avail (< the 55GiB standing floor —
# the 49GiB T1+T2 deletion is a USER DECISION owed, not ours to take). This
# chain's footprint is ~1.9GiB (ypfl 772M + gorder ypfl 772M + lfed 256M +
# sidecars 44M); the pre-gorder ypfl is DELETED after the gorder stage passes
# (-772M). Proceeding under the user's explicit all-night arm order with this
# disclosure in the log.
set -u
# P27 loud-death harness (lesson from gf_x1_chain.sh: trap + loud log).
M=/Users/mac/yp_ann/logs/gf_elp_chain.log
trap 'echo "=== GF ELP CHAIN TRAP EXIT/SIGNAL (exit=$?) $(date) ===" >> "$M"' EXIT TERM INT HUP
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
REPO=/Users/mac/yellow_phoenix
G=/Users/mac/yp_ann/logs
RUNS=$G/gf_elp_runs
DS=$REPO/data/step4_sift
GF=$REPO/data/step4/gf
V=$REPO/data/vibe
TGT=/tmp/yp_gf_target
PV=$TGT/release/pq_vamana_elp
GO=$TGT/release/rq2_gorder
LF=$TGT/release/b27_lightfoot_edges
BIN=$TGT/release/rabitq_gate_x1
mkdir -p "$RUNS"

P=$DS/sift1m_native_rabitq_P_m1.f32
LVL=$DS/sift1m_native_rabitq2_levels.f32
PAY=$V/sift1m_native_payload128.f32
GT=$V/sift1m_native_gt100.npy
PQN=$V/sift1m_native_pq32_32.u8
PQNJ=$V/sift1m_native_pq32_32.json
CODES_M1=$DS/sift1m_native_rabitq2_codes_m1.u8
SV_M1=$DS/sift1m_native_rabitq2_sv_m1.f32
RV_M1=$DS/sift1m_native_rabitq2_rv_m1.f32
NORM_M1=$DS/sift1m_native_rabitq_norm_m1.f32

TAG=bq8_r32_l400_h2ssg_cl256
GRAPH=$GF/gf_sift_${TAG}.ypfl
GGRAPH=$GF/gf_sift_${TAG}_gorder.ypfl
LFED=$GF/gf_sift_${TAG}_k64.lfed
GOUT=$GF/gout_${TAG}
CODES=$GF/gf_sift_${TAG}_codes.u8
SV=$GF/gf_sift_${TAG}_sv.f32
NR=$GF/gf_sift_${TAG}_norm.f32
RV=$GF/gf_sift_${TAG}_rv.f32
MAP=$GF/gf_sift_${TAG}_map.u32

# Champion artifacts (paired same-session regate)
S_LFED=$GF/gf_sift_bq8_r32_l400_h2ssg_k64.lfed
S_COD=$GF/gf_sift_bq8_r32_l400_h2ssg_codes.u8
S_SV=$GF/gf_sift_bq8_r32_l400_h2ssg_sv.f32
S_NR=$GF/gf_sift_bq8_r32_l400_h2ssg_norm.f32
S_GR=$GF/gf_sift_bq8_r32_l400_h2ssg_gorder.ypfl
S_RV=$GF/gf_sift_bq8_r32_l400_h2ssg_rv.f32

VERIFY=$G/gf_elp_verify.log

run_stage() { local name=$1; shift; local tries=$1; shift
  [ -f "$G/gf_elp_stage_${name}.done" ] && { echo "=== STAGE $name SKIP (done marker) $(date) ===" >> "$M"; return 0; }
  local i
  for i in $(seq 1 "$tries"); do
    local out="$G/gf_elp_stage_${name}_try${i}.log"
    : > "$out"
    echo "=== STAGE $name attempt $i/$tries $(date) ===" >> "$M"
    if "$@" >> "$out" 2>&1; then
      cat "$out" >> "$M"
      cat "$out" >> "$VERIFY"
      rm -f "$out"
      echo "=== STAGE $name OK $(date) ===" >> "$M"
      touch "$G/gf_elp_stage_${name}.done"
      return 0
    fi
    cat "$out" >> "$M"
    rm -f "$out"
    echo "=== STAGE $name FAILED attempt $i $(date) — backoff 120s ===" >> "$M"
    sleep 120
  done
  echo "=== STAGE $name HARD FAIL $(date) — chain halts loud ===" >> "$M"
  return 1
}

echo "=== GF ELP CLUSTERED-GRAPH CHAIN (RE)START $(date) ===" >> "$M"
echo "=== protocol: gf-elp-v1 (gate protocol b26-class1-gate-v1, same as gf_x1b) ===" >> "$M"
echo "=== argv: $0 $* ===" >> "$M"
echo "=== PRE-REG: PREDICTION parity-pops -2..-10%; KEEP <=-15% (<=48.2 pops @0.90@10 parity); MARGINAL -5..-15%; KILL >-5% or worse -> construction axis closes; evals recorded ===" >> "$M"
echo "=== reference champion h2ssg (composition banked): ef1320 0.9003/56.7p/1746e | ef1280 0.9006/64.8p/1625e | ef1536 0.9285/80.4p/2010e ===" >> "$M"
echo "=== DISK DISCLOSURE: 36GiB avail < 55GiB floor (49GiB deletion = user decision owed); footprint ~1.9GiB disclosed above ===" >> "$M"
ps aux | grep -i fileproviderd | grep -v grep | awk '{print "=== fileproviderd cpu%:", $3, "==="}' >> "$M" 2>/dev/null || true
uptime >> "$M" 2>&1
df -h "$GF" >> "$M" 2>&1

# ---- PRE-FLIGHT: verify the files that ACTUALLY exist on disk ----
for f in "$PQN" "$PQNJ" "$PAY" "$GT" "$P" "$LVL" "$CODES_M1" "$SV_M1" "$RV_M1" "$NORM_M1" \
         "$PV" "$GO" "$LF" "$BIN" \
         "$S_GR" "$S_LFED" "$S_COD" "$S_SV" "$S_NR" "$S_RV"; do
  [ -s "$f" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing/empty $f ===" >> "$M"; exit 1; }
done
[ "$(stat -f%z "$PAY")" = "512000000" ] || { echo "=== PRE-FLIGHT HARD FAIL: payload size mismatch ===" >> "$M"; exit 1; }
[ "$(stat -f%z "$S_COD")" = '32000000' ] || { echo "=== PRE-FLIGHT HARD FAIL: champion codes size mismatch ===" >> "$M"; exit 1; }
AVAIL_GB=$(df -g "$GF" | awk 'NR==2{print $4}')
[ "$AVAIL_GB" -ge 3 ] || { echo "=== PRE-FLIGHT HARD FAIL: only ${AVAIL_GB}GiB avail (this chain needs ~2GiB) ===" >> "$M"; exit 1; }
echo "=== PRE-FLIGHT OK avail=${AVAIL_GB}GiB $(date) ===" >> "$M"

check_verify() { local pat=$1; shift
  grep -q "$pat" "$VERIFY" 2>/dev/null && return 0
  for f in "$@"; do [ -s "$f" ] || { echo "=== CHECK FAIL: '$pat' absent AND artifact $f missing ===" >> "$M"; return 1; }; done
  echo "=== CHECK note: '$pat' not in fresh verify log (marker-skipped stage) ===" >> "$M"
  return 0
}

# gate_run <tag> <ef> <lfed> <codes> <sv> <nr> <graph> <rv>
gate_run() { local tag=$1 ef=$2 lfed=$3 cod=$4 sv=$5 nr=$6 gr=$7 rv=$8
  local RAW=$RUNS/${tag}_ef${ef}.log
  echo "--- GF ELP gate ${tag} ef${ef} $(date) ---" >> $G/gf_elp_gates.log
  echo "--- argv: YP_LIGHTFOOT=$lfed YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1 YP_GF_FLAT=1 YP_EFS=$ef $BIN $cod $sv $nr $P $gr $PAY $GT 10000 $LVL $rv" >> $G/gf_elp_gates.log
  env YP_LIGHTFOOT="$lfed" YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 YP_VSKIP=1 YP_GF_FLAT=1 YP_EFS=$ef \
    "$BIN" "$cod" "$sv" "$nr" "$P" "$gr" "$PAY" "$GT" 10000 "$LVL" "$rv" > "$RAW" 2>&1 || return 1
  grep '\[gate\]' "$RAW" >> $G/gf_elp_gates.log
}
export -f gate_run
export G RUNS BIN P LVL PAY GT RV

# ---- STAGE elp_build: bq8 R32 L400 h2>ssg + ELPIS clustered graph (K=256) ----
run_stage elp_build 2 env YP_GF_BUILDQ=8 YP_R=32 YP_L=400 YP_ALPHA_MILLI=1050 YP_PRUNE_MODE=f32 \
  YP_GF_SELECT=h2 YP_GF_SSG=2 YP_GF_CLUSTER=256 YP_GF_RBRIDGE=8 YP_GF_RTOP=8 YP_GF_BSAMPLE=32 \
  "$PV" "$PQN" "$PQNJ" "$PAY" "$GRAPH" || { echo "=== GF ELP CHAIN HALTED at elp_build $(date) ===" >> "$M"; exit 1; }
[ -s "$GRAPH" ] || { echo "=== STAGE elp_build HARD FAIL: $GRAPH missing/empty ===" >> "$M"; exit 1; }
grep -q '"elp_k":256' "$G/gf_elp_verify.log" || { echo "=== STAGE elp_build HARD FAIL: elp_k!=256 in build JSON ===" >> "$M"; exit 1; }
ls -la "$GRAPH" >> "$M"

run_stage elp_gorder 2 bash -c "rm -rf '$GOUT' && '$GO' '$GRAPH' '$CODES_M1' '$SV_M1' '$RV_M1' '$NORM_M1' '$GOUT'" \
  || { echo "=== GF ELP CHAIN HALTED at elp_gorder $(date) ===" >> "$M"; exit 1; }
check_verify "EDGE MULTISET INVARIANT PASS" "$GGRAPH" "$CODES" "$MAP" || { echo "=== STAGE elp_gorder HARD FAIL ===" >> "$M"; exit 1; }
# disk disclosure follow-through: drop the pre-gorder ypfl (-772M, logged)
rm -f "$GRAPH" && echo "=== DISK: removed pre-gorder $GRAPH after gorder PASS ===" >> "$M"

run_stage elp_rename 2 bash -c "
  set -e
  [ -s '$GOUT/rq2_gorder_map.u32' ] && mv '$GOUT/rq2_gorder_map.u32' '$MAP'
  [ -s '$GOUT/rq2_codes_gorder.u8' ] && mv '$GOUT/rq2_codes_gorder.u8' '$CODES'
  [ -s '$GOUT/rabitq2_sv_gorder.f32' ] && mv '$GOUT/rabitq2_sv_gorder.f32' '$SV'
  [ -s '$GOUT/rabitq2_rv_gorder.f32' ] && mv '$GOUT/rabitq2_rv_gorder.f32' '$RV'
  [ -s '$GOUT/rabitq_norm_gorder.f32' ] && mv '$GOUT/rabitq_norm_gorder.f32' '$NR'
  g=\$(ls '$GOUT'/*_gorder.ypfl)
  mv \"\$g\" '$GGRAPH'
  rmdir '$GOUT'
  [ \"\$(stat -f%z '$CODES')\" = '32000000' ] || { echo 'codes size mismatch'; exit 1; }
  for f in '$SV' '$NR' '$RV' '$MAP'; do [ \"\$(stat -f%z \"\$f\")\" = '4000000' ] || { echo \"size mismatch \$f\"; exit 1; }; done
  ls -la '$GF'/gf_sift_${TAG}* >> '$M'
" || { echo "=== GF ELP CHAIN HALTED at elp_rename $(date) ===" >> "$M"; exit 1; }

run_stage elp_lightfoot 2 "$LF" "$GGRAPH" "$LFED" 64 \
  || { echo "=== GF ELP CHAIN HALTED at elp_lightfoot $(date) ===" >> "$M"; exit 1; }
check_verify "LIGHTFOOT BUILDER TRIPWIRE PASS" "$LFED" || { echo "=== STAGE elp_lightfoot HARD FAIL ===" >> "$M"; exit 1; }

# ---- STAGE elp_gates: fine ladder around 0.90@10 + wide anchors ----
run_stage elp_gates 2 bash -c "
  set -e
  for ef in 512 768 1024 1216 1320 1484 1536 2048; do
    gate_run ${TAG} \$ef '$LFED' '$CODES' '$SV' '$NR' '$GGRAPH' '$RV' || exit 1
  done
" || { echo "=== GF ELP CHAIN HALTED at elp_gates $(date) ===" >> "$M"; exit 1; }

# ---- STAGE champ_regate: paired same-session champion cells (ef1320, ef1536) ----
run_stage champ_regate 2 bash -c "
  set -e
  for ef in 1320 1536; do
    gate_run champ_h2ssg \$ef '$S_LFED' '$S_COD' '$S_SV' '$S_NR' '$S_GR' '$S_RV' || exit 1
  done
" || { echo "=== GF ELP CHAIN HALTED at champ_regate $(date) ===" >> "$M"; exit 1; }

echo "=== GF ELP CLUSTERED-GRAPH CHAIN COMPLETE $(date) ===" >> "$M"
grep -E 'recall@10|counters:' "$G/gf_elp_gates.log" 2>/dev/null | tail -40 >> "$M" || true
touch "$G/gf_elp_complete.marker"
