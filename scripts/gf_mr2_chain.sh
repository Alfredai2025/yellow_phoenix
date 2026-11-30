#!/bin/bash
# gf_mr2_chain.sh — MATCH-RIVALS STAGE 2 (gf_mr2): small-beam CONSTRUCTION arm
# ladder at the NEW top-ef semantics (YP_MR_TOPK=1, textbook top-ef, MR0/14041ea8).
# Council seat A arm ladder (ledger 2026-10-23 ~13:5x), Arms 1-2:
#   ARM 1: bq8 R48/L200 a1.05 f32-prune h2+SSG=2  ("their build dials", never tested)
#   ARM 2: bq8 R48/L400 a1.20 f32-prune h2+SSG=2  (alpha schedule)
# plus the standard PNS-B V0-dose shortcut pass on Arm 1 IF it shows a win.
#
# GATE (per arm, paired same-session vs the pnsb champion as reference arm):
#   YP_MR_TOPK=1, ef {64,128,256,512} + ef1280 sanity, nq10000 reps2, exact-gt
#   PRIMARY + gt100 basis for bar parity (the mission's quoted champion curve
#   0.8622/0.9449/0.9826/0.9955 is gt100-basis; per the basis law counters are
#   bit-identical across bases, only the recall strings shift ~-0.0006 exact).
#   X0 law: curve cells (ef<=500) YP_CAND=$ef; sanity ef1280 YP_CAND=500.
# PRE-REG BARS (locked, judged on gt100 basis): best-arm ef512 >= 0.997 marginal
#   (proceed Arm 2) | 0.95..0.997 win (shortcut pass + integrate) | < 0.95
#   REFUTED (proceed to Arm 2 with the lesson). FINAL KILL (after Arms 1-2):
#   best < 0.90@ef512 -> small-beam construction axis closes with numbers;
#   program banks 0.9955@ef512 as the measured ceiling.
# PRE-REG PREDICTIONS (anti-circle rule 3, locked before any arm build):
#   ARM 1 vs champion (R32/L400): ef64 0.87-0.90 | ef128 0.950-0.965 |
#   ef256 0.984-0.990 | ef512 0.9950-0.9980 (gt100) | ef512 pops 5.2-8.5M
#   (champ 5.167M; R48 denser). SURPRISE: ef512 < 0.994 gt100 (below champion
#   ceiling) or ef512 pops > 10M -> ledger check BEFORE interpreting Arm 2.
#   ARM 2: ef512 0.9950-0.9985; ef64 0.86-0.90 (a1.2 long edges may cost entry).
# GUARDS: OFF-path bit-exact anchors on THIS session's fresh binary: pnsb
#   ef1280 534943/16957358/31277 r@10 0.9017 + ef1320 555216/17588734/32667
#   0.9067 (exact basis, no MR env). ON champion anchors (exact basis):
#   ef64 709454/22487229/44890 0.8620 | ef128 1339956/42240335/103386 0.9445 |
#   ef256 2612982/82077286/268355 0.9820 | ef512 5167304/161890078/722036
#   0.9949. Build tripwires: EDGE MULTISET INVARIANT PASS (gorder),
#   LIGHTFOOT BUILDER TRIPWIRE PASS (lfed). Churn guard: ON cells abort+label
#   if pops/nq > 5M (melt-down class; healthy ON cells 71-517/q at ef<=512).
# SILICON: M3 Pro*; counters/recall deterministic; timings SCOUT (Xeon=M3/2.4).
# PROTOCOL: gf-mr2-v1 (gate protocol b26-class1-gate-v1 underneath).
# P27 kit: run_stage retries>=3 (build 3), markers skip, LOUD banners,
# pre-flight ls of REAL files, nohup-detached, chain log w/ timestamps,
# no caffeinate, disk>=14GB per arm, machine-load witness (uptime) per stage.
# CARGO_TARGET_DIR=/tmp/yp_mr2_target — DO NOT touch /tmp/yp_gf_target,
# /tmp/yp_mr0_target or /tmp/yp_mr3_target (other sessions' chains).
set -u
export YP_GENESIS_PHRASE="yellow-phoenix-ann-benchmarks-2026"
REPO=/Users/mac/yellow_phoenix
ANN=/Users/mac/yp_ann
G=$ANN/logs
M=$G/gf_mr2_chain.log
RUNS=$G/gf_mr2_runs
DS=$REPO/data/step4_sift
GF=$REPO/data/step4/gf
V=$REPO/data/vibe
TGT=/tmp/yp_mr2_target
BIN=$TGT/release/rabitq_gate
mkdir -p "$RUNS"

PQN=$V/sift1m_native_pq32_32.u8
PQNJ=$V/sift1m_native_pq32_32.json
PAY=$V/sift1m_native_payload128.f32
GT_EXACT=$V/sift1m_gfsb_gtexact100.npy
GT100=$V/sift1m_native_gt100.npy
P=$DS/sift1m_native_rabitq_P_m1.f32
LVL=$DS/sift1m_native_rabitq2_levels.f32
CODES_M1=$DS/sift1m_native_rabitq2_codes_m1.u8
SV_M1=$DS/sift1m_native_rabitq2_sv_m1.f32
RV_M1=$DS/sift1m_native_rabitq2_rv_m1.f32
NORM_M1=$DS/sift1m_native_rabitq_norm_m1.f32

# pnsb champion (paired reference arm) artifacts
C_LFED=$GF/gf_sift_bq8_r32_l400_h2ssg_pnsb_k64.lfed
C_COD=$GF/gf_sift_bq8_r32_l400_h2ssg_codes.u8
C_SV=$GF/gf_sift_bq8_r32_l400_h2ssg_sv.f32
C_NR=$GF/gf_sift_bq8_r32_l400_h2ssg_norm.f32
C_GR=$GF/gf_sift_bq8_r32_l400_h2ssg_pnsb.ypfl
C_RV=$GF/gf_sift_bq8_r32_l400_h2ssg_rv.f32

echo "=== GF MR2 STAGE-2 CONSTRUCTION CHAIN (RE)START $(date) ===" >> "$M"
echo "=== protocol: gf-mr2-v1 (arm ladder R48 L200/L400 at top-ef semantics) ===" >> "$M"
echo "=== argv: $0 $* ===" >> "$M"
echo "=== HEAD: $(cd $REPO && git rev-parse --short HEAD) (src dirty files: $(cd $REPO && git status --porcelain src/ | tr '\n' ' ')) ===" >> "$M"
echo "=== pre-reg bars: ef512 >=0.997 marginal | 0.95-0.997 win (shortcut) | <0.95 refuted; final kill <0.90 ===" >> "$M"
uptime >> "$M" 2>&1
df -h /System/Volumes/Data >> "$M" 2>&1
ps aux | sort -k3 -rn | head -3 | awk '{print "=== witness top-cpu:", $11, $3"% ==="}' >> "$M" 2>/dev/null || true

# ---- PRE-FLIGHT: files that ACTUALLY exist on disk (P27 amend) ----
for f in "$PQN" "$PQNJ" "$PAY" "$GT_EXACT" "${GT_EXACT%.npy}.queries.f32" "$GT100" "${GT100%.npy}.queries.f32" \
         "$P" "$LVL" "$CODES_M1" "$SV_M1" "$RV_M1" "$NORM_M1" \
         "$C_LFED" "$C_COD" "$C_SV" "$C_NR" "$C_GR" "$C_RV"; do
  [ -s "$f" ] || { echo "=== PRE-FLIGHT HARD FAIL: missing/empty $f ===" >> "$M"; exit 1; }
done
[ "$(stat -f%z "$PAY")" = "512000000" ] || { echo "=== PRE-FLIGHT HARD FAIL: payload size != 512000000 ===" >> "$M"; exit 1; }
[ "$(stat -f%z "$GT100")" = "8000128" ] || { echo "=== PRE-FLIGHT HARD FAIL: gt100 size != 8000128 ===" >> "$M"; exit 1; }
[ "$(stat -f%z "$GT_EXACT")" = "8000128" ] || { echo "=== PRE-FLIGHT HARD FAIL: gtexact size != 8000128 ===" >> "$M"; exit 1; }
AVAIL_GB=$(df -g /System/Volumes/Data | awk 'NR==2{print $4}')
# >=14G at chain arming (mode=all); gate_cell sub-invocations only ADD ~150MB
# raw per cell — a mid-arm 8G floor is the melt-down guard there (the arm was
# armed with the P27 >=14G check; the arm's own artifacts then consume it).
NEED=14; [ "${1:-all}" = gate_arm_only ] && NEED=8
[ "$AVAIL_GB" -ge "$NEED" ] || { echo "=== PRE-FLIGHT HARD FAIL: only ${AVAIL_GB}G avail (need >=${NEED}) ===" >> "$M"; exit 1; }
echo "=== PRE-FLIGHT OK avail=${AVAIL_GB}G need>=${NEED}G $(date) ===" >> "$M"

run_stage() { local name=$1; shift; local tries=$1; shift
  [ -f "$G/gf_mr2_stage_${name}.done" ] && { echo "=== STAGE $name SKIP (done marker) $(date) ===" >> "$M"; return 0; }
  local i
  for i in $(seq 1 "$tries"); do
    local out="$G/gf_mr2_stage_${name}_try${i}.log"
    : > "$out"
    echo "=== STAGE $name attempt $i/$tries $(date) ===" >> "$M"
    uptime >> "$M" 2>&1
    if "$@" >> "$out" 2>&1; then
      cat "$out" >> "$M"; rm -f "$out"
      echo "=== STAGE $name OK $(date) ===" >> "$M"
      touch "$G/gf_mr2_stage_${name}.done"
      return 0
    fi
    cat "$out" >> "$M"; rm -f "$out"
    echo "=== STAGE $name FAILED attempt $i $(date) — backoff 120s ===" >> "$M"
    sleep 120
  done
  echo "=== STAGE $name HARD FAIL $(date) — chain halts loud ===" >> "$M"
  return 1
}

# ---- STAGE build: fresh target dir, 4 bins (no src change planned; the
# OFF-guard below re-anchors THIS binary against the banked anchors) ----
stage_build() {
  ( cd "$REPO" && CARGO_TARGET_DIR=$TGT cargo build --release \
      --bin rabitq_gate --bin pq_vamana --bin rq2_gorder --bin b27_lightfoot_edges ) || return 1
  for b in rabitq_gate pq_vamana rq2_gorder b27_lightfoot_edges; do
    [ -s "$TGT/release/$b" ] || { echo "BUILD FAIL: $TGT/release/$b missing"; return 1; }
  done
  echo "BUILD OK: 4 bins at $TGT/release ($(date))"
}

# counters_of <rawlog> -> "pops evals vskip"
counters_of() { local raw=$1
  grep "counters:" "$raw" | tail -1 | sed -E 's/.*pops=([0-9]+) edge_evals=([0-9]+).*vskip_blocks=([0-9]+).*/\1 \2 \3/'
}
# recall10_of <rawlog> (dual-basis = basis of the GT file passed)
recall10_of() { local raw=$1
  grep "recall@10(dual-basis" "$raw" | tail -1 | sed -E 's/.*=([0-9.]+) .*/\1/'
}

# ---- STAGE guard_off: fresh-binary OFF == banked bit-exact (P1) ----
stage_guard_off() {
  local RAW=$RUNS/guard_off_ef1280.log
  env YP_LIGHTFOOT="$C_LFED" YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 \
      YP_VSKIP=1 YP_GF_FLAT=1 YP_EFS=1280 \
      "$BIN" "$C_COD" "$C_SV" "$C_NR" "$P" "$C_GR" "$PAY" "$GT_EXACT" 10000 "$LVL" "$C_RV" \
      > "$RAW" 2>&1 || return 1
  grep '\[gate\]' "$RAW" >> "$M"
  local c=$(counters_of "$RAW") r=$(recall10_of "$RAW")
  [ "$c" = "534943 16957358 31277" ] || { echo "GUARD FAIL off ef1280 counters '$c' != '534943 16957358 31277'"; return 1; }
  [ "$r" = "0.9017" ] || { echo "GUARD FAIL off ef1280 r@10 '$r' != 0.9017"; return 1; }
  echo "GUARD PASS off ef1280 counters=$c r@10=$r"
  RAW=$RUNS/guard_off_ef1320.log
  env YP_LIGHTFOOT="$C_LFED" YP_BAND=1 YP_CAND=500 YP_REPS=2 YP_COUNT_HOPS=1 \
      YP_VSKIP=1 YP_GF_FLAT=1 YP_EFS=1320 \
      "$BIN" "$C_COD" "$C_SV" "$C_NR" "$P" "$C_GR" "$PAY" "$GT_EXACT" 10000 "$LVL" "$C_RV" \
      > "$RAW" 2>&1 || return 1
  grep '\[gate\]' "$RAW" >> "$M"
  c=$(counters_of "$RAW"); r=$(recall10_of "$RAW")
  [ "$c" = "555216 17588734 32667" ] || { echo "GUARD FAIL off ef1320 counters '$c' != '555216 17588734 32667'"; return 1; }
  [ "$r" = "0.9067" ] || { echo "GUARD FAIL off ef1320 r@10 '$r' != 0.9067"; return 1; }
  echo "GUARD PASS off ef1320 counters=$c r@10=$r"
}

# gate_cell <tag> <on 0|1> <graph> <lfed> <ef> <basis exact|gt100> <nq>
# ON = YP_MR_TOPK=1 (curve semantics); OFF = guard/reference-ladder semantics
# are NOT used here — every curve cell is ON. Churn guard: pops/nq <= 5M.
gate_cell() { local tag=$1 on=$2 GRAPH=$3 LFED=$4 ef=$5 basis=$6 nq=$7
  local GTF=$GT_EXACT; [ "$basis" = gt100 ] && GTF=$GT100
  local RAW=$RUNS/${tag}_ef${ef}_${basis}.log
  [ -f "$RAW" ] && grep -q 'counters:' "$RAW" && { echo "--- GF MR2 gate ${tag} ef${ef} ${basis} SKIP (raw exists) ---"; return 0; }
  local cand=$ef; [ "$ef" -gt 500 ] && cand=500   # X0 law
  echo "--- GF MR2 gate ${tag} TOPK=$on ef${ef} cand${cand} ${basis} nq${nq} $(date) ---" >> $M
  uptime >> $M 2>&1
  # YP_MR_TOPK=0/1 both explicit: !="1" selects the banked default path.
  env YP_MR_TOPK=$on YP_LIGHTFOOT="$LFED" YP_BAND=1 YP_CAND=$cand YP_REPS=2 YP_COUNT_HOPS=1 \
      YP_VSKIP=1 YP_GF_FLAT=1 YP_EFS=$ef \
      "$BIN" "$C_COD" "$C_SV" "$C_NR" "$P" "$GRAPH" "$PAY" "$GTF" "$nq" "$LVL" "$C_RV" \
      > "$RAW" 2>&1 || return 1
  grep '\[gate\]' "$RAW" >> $M
  local pops=$(echo "$(counters_of "$RAW")" | cut -d' ' -f1)
  local ppq=$((pops / nq))
  [ "$ppq" -le 5000000 ] || { echo "=== CHURN GUARD TRIP ${tag} ef${ef} ${basis}: pops/nq=$ppq > 5M — melt-down, cell LABELLED, abort arm ===" >> "$M"; return 1; }
  return 0
}

# curve_arm <tag> <graph> <lfed> — full small-beam curve x2 bases + sanity
curve_arm() { local tag=$1 GRAPH=$2 LFED=$3
  for ef in 64 128 256 512; do
    gate_cell ${tag} 1 "$GRAPH" "$LFED" $ef exact 10000 || return 1
    gate_cell ${tag} 1 "$GRAPH" "$LFED" $ef gt100 10000 || return 1
  done
  gate_cell ${tag} 1 "$GRAPH" "$LFED" 1280 exact 10000 || return 1
  gate_cell ${tag} 1 "$GRAPH" "$LFED" 1280 gt100 10000 || return 1
}

# ---- STAGE champ_ref: pnsb champion small-beam curve, paired same-session ----
stage_champ_ref() { curve_arm champ "$C_GR" "$C_LFED"; }

# ---- arm pipeline: build -> gorder -> rename -> lightfoot ----
# build_arm <armtag> <R> <L> <alpha_milli>
build_arm() { local armtag=$1 R=$2 L=$3 AM=$4
  local GRAPH=$GF/gf_sift_${armtag}.ypfl
  local GGRAPH=$GF/gf_sift_${armtag}_gorder.ypfl
  local LFED=$GF/gf_sift_${armtag}_k64.lfed
  local GOUT=$GF/gout_${armtag}
  local CODES=$GF/gf_sift_${armtag}_codes.u8
  local SV=$GF/gf_sift_${armtag}_sv.f32
  local NR=$GF/gf_sift_${armtag}_norm.f32
  local RV=$GF/gf_sift_${armtag}_rv.f32
  local MAP=$GF/gf_sift_${armtag}_map.u32

  run_stage ${armtag}_build 3 env YP_GF_BUILDQ=8 YP_R=$R YP_L=$L YP_ALPHA_MILLI=$AM \
    YP_PRUNE_MODE=f32 YP_GF_SELECT=h2 YP_GF_SSG=2 \
    "$TGT/release/pq_vamana" "$PQN" "$PQNJ" "$PAY" "$GRAPH" || return 1
  [ -s "$GRAPH" ] || { echo "=== STAGE ${armtag}_build HARD FAIL: $GRAPH missing/empty ===" >> "$M"; return 1; }
  ls -la "$GRAPH" >> "$M"

  # tripwire verified IN-BODY: the grep runs only when the stage actually
  # executes (marker-skipped stages must not re-prove — log-position fragile)
  run_stage ${armtag}_gorder 2 bash -c "
    set -e
    rm -rf '$GOUT'
    out=\$('$TGT/release/rq2_gorder' '$GRAPH' '$CODES_M1' '$SV_M1' '$RV_M1' '$NORM_M1' '$GOUT' 2>&1)
    echo \"\$out\"
    echo \"\$out\" | grep -q 'EDGE MULTISET INVARIANT PASS' || { echo 'GORDER TRIPWIRE ABSENT/FAIL'; exit 1; }
  " || return 1

  run_stage ${armtag}_rename 2 bash -c "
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
    ls -la '$GF'/gf_sift_${armtag}* >> '$M'
  " || return 1

  run_stage ${armtag}_lfed 2 bash -c "
    set -e
    out=\$('$TGT/release/b27_lightfoot_edges' '$GGRAPH' '$LFED' 64 2>&1)
    echo \"\$out\"
    echo \"\$out\" | grep -q 'LIGHTFOOT BUILDER TRIPWIRE PASS' || { echo 'LFED TRIPWIRE ABSENT/FAIL'; exit 1; }
  " || return 1
  # mid-arm disk witness (P27)
  df -g /System/Volumes/Data | awk 'NR==2{print "=== post-build disk avail " $4 "G ==="}' >> "$M"
  return 0
}

# gate_arm <armtag> — curve on the arm's OWN artifacts (codes/sv/nr/rv are
# arm-specific; gate_cell hardcodes champion codecs, so drive directly here)
gate_arm() { local armtag=$1
  local GGRAPH=$GF/gf_sift_${armtag}_gorder.ypfl
  local LFED=$GF/gf_sift_${armtag}_k64.lfed
  local CODES=$GF/gf_sift_${armtag}_codes.u8
  local SV=$GF/gf_sift_${armtag}_sv.f32
  local NR=$GF/gf_sift_${armtag}_norm.f32
  local RV=$GF/gf_sift_${armtag}_rv.f32
  local ef basis GTF cand RAW pops ppq
  for ef in 64 128 256 512 1280; do
    cand=$ef; [ "$ef" -gt 500 ] && cand=500
    for basis in exact gt100; do
      GTF=$GT_EXACT; [ "$basis" = gt100 ] && GTF=$GT100
      RAW=$RUNS/arm_${armtag}_ef${ef}_${basis}.log
      [ -f "$RAW" ] && grep -q 'counters:' "$RAW" && continue
      echo "--- GF MR2 gate arm_${armtag} TOPK=1 ef${ef} cand${cand} ${basis} nq10000 $(date) ---" >> $M
      uptime >> $M 2>&1
      env YP_MR_TOPK=1 YP_LIGHTFOOT="$LFED" YP_BAND=1 YP_CAND=$cand YP_REPS=2 YP_COUNT_HOPS=1 \
          YP_VSKIP=1 YP_GF_FLAT=1 YP_EFS=$ef \
          "$BIN" "$CODES" "$SV" "$NR" "$P" "$GGRAPH" "$PAY" "$GTF" 10000 "$LVL" "$RV" \
          > "$RAW" 2>&1 || return 1
      grep '\[gate\]' "$RAW" >> $M
      pops=$(counters_of "$RAW" | cut -d' ' -f1); ppq=$((pops / 10000))
      [ "$ppq" -le 5000000 ] || { echo "=== CHURN GUARD TRIP arm_${armtag} ef${ef} ${basis}: pops/nq=$ppq > 5M — melt-down, LABELLED, abort ===" >> "$M"; return 1; }
    done
  done
  return 0
}

# ================= WIN-CASE SHORTCUT PASS (Arm 1 only, V0 dose) =================
# Same oracle-targeting script as gf_pnsb (~/yp_ann/scripts/gf_pnsb_build.py)
# re-aimed at Arm 1's gorder graph: identical oracle regions
# (~/yp_ann/data/gf/oracle_20261022/gf_oracle_ladder.npz — basin-entry regions
# in data space, map-independent), V0 dose = top-25% eligible by pop frequency,
# 1 additive shortcut per eligible source (v6 role=4, NO eviction), dedupe
# self/existing. Eligible basis = ARM 1's OWN walk traces (this session's
# curve cells), aggregated exactly like /tmp/pnsb_popfreq_all.txt
# ("count slot" lines; [trace] node= is the graph-internal slot — src/rabitq.rs
# poplog trace prints cidx). Runs ONLY if the Arm-1 verdict is a win
# (ef512 in 0.95..0.997+ per locked bars) — the coordinator flips
# $G/gf_mr2_arm1_win.marker; absent marker -> stages skip as NO-OP.
ARM1TAG=bq8_r48_l200_h2ssg
ARM1_GR=$GF/gf_sift_${ARM1TAG}_gorder.ypfl
ARM1_PNSB_GR=$GF/gf_sift_${ARM1TAG}_pnsb.ypfl
ARM1_PNSB_LFED=$GF/gf_sift_${ARM1TAG}_pnsb_k64.lfed
POPFREQ_ARM1=/tmp/pnsb_popfreq_arm1_mr2.txt

stage_arm1_popfreq() {
  [ -f "$G/gf_mr2_arm1_win.marker" ] || { echo "=== STAGE arm1_popfreq SKIP: no Arm-1 win marker ==="; return 0; }
  awk '/^\[trace\] pop#/ { s=$3; sub(/^node=/,"",s); c[s]++ } END { for (x in c) print c[x], x }' \
    $RUNS/arm_${ARM1TAG}_ef*_exact.log > "$POPFREQ_ARM1" || return 1
  # arms must be absent at build time (the builder refuses overwrite by name;
  # pre-check here for a loud banner instead of a python assert)
  [ ! -e "$ARM1_PNSB_GR" ] || { echo "ARM1 PNSB GRAPH ALREADY EXISTS: $ARM1_PNSB_GR — refusing"; return 1; }
  echo "popfreq arm1: $(wc -l < "$POPFREQ_ARM1" | tr -d ' ') slots from Arm-1 exact cells"
}

stage_arm1_pnsb_build() {
  [ -f "$G/gf_mr2_arm1_win.marker" ] || { echo "=== STAGE arm1_pnsb_build SKIP: no Arm-1 win marker ==="; return 0; }
  # parameterized clone of gf_pnsb_build.py (original untouched, read-only)
  GF_MR2_SRC="$ARM1_GR" GF_MR2_DST="$ARM1_PNSB_GR" \
  GF_MR2_MANIFEST="$GF/gf_sift_${ARM1TAG}_pnsb.manifest.json" \
  GF_MR2_INSTALLS=/Users/mac/yp_ann/data/gf/oracle_20261022/gf_pnsb_arm1_installs.npz \
  GF_MR2_POPFREQ="$POPFREQ_ARM1" GF_MR2_LOG=$G/gf_mr2_pnsb_build.log \
    python3 "$ANN/scripts/gf_pnsb_build_mr2.py" || return 1
  [ -s "$ARM1_PNSB_GR" ] || { echo "ARM1 PNSB BUILD FAIL: $ARM1_PNSB_GR missing"; return 1; }
  ls -la "$ARM1_PNSB_GR" >> "$M"
}

stage_arm1_pnsb_lfed() {
  [ -f "$G/gf_mr2_arm1_win.marker" ] || { echo "=== STAGE arm1_pnsb_lfed SKIP: no Arm-1 win marker ==="; return 0; }
  [ ! -e "$ARM1_PNSB_LFED" ] || { echo "ARM1 PNSB LFED ALREADY EXISTS: $ARM1_PNSB_LFED — refusing"; return 1; }
  bash -c "
    set -e
    out=\$('$TGT/release/b27_lightfoot_edges' '$ARM1_PNSB_GR' '$ARM1_PNSB_LFED' 64 2>&1)
    echo \"\$out\" >> '$M'
    echo \"\$out\" | grep -q 'LIGHTFOOT BUILDER TRIPWIRE PASS' || { echo 'ARM1 PNSB LFED TRIPWIRE ABSENT/FAIL'; exit 1; }
  " || return 1
  [ -s "$ARM1_PNSB_LFED" ] || { echo "ARM1 PNSB LFED FAIL: missing"; return 1; }
}

# paired gates: champion vs arm1+pnsb, small-beam curve both bases (arm1+pnsb
# arm uses ARM 1 codecs — graph only differs; codecs are the arm's own)
stage_arm1_pnsb_gates() {
  [ -f "$G/gf_mr2_arm1_win.marker" ] || { echo "=== STAGE arm1_pnsb_gates SKIP: no Arm-1 win marker ==="; return 0; }
  local CODES=$GF/gf_sift_${ARM1TAG}_codes.u8
  local SV=$GF/gf_sift_${ARM1TAG}_sv.f32
  local NR=$GF/gf_sift_${ARM1TAG}_norm.f32
  local RV=$GF/gf_sift_${ARM1TAG}_rv.f32
  local ef basis GTF cand RAW pops ppq
  for ef in 64 128 256 512; do
    cand=$ef
    for basis in exact gt100; do
      GTF=$GT_EXACT; [ "$basis" = gt100 ] && GTF=$GT100
      RAW=$RUNS/arm_${ARM1TAG}_pnsb_ef${ef}_${basis}.log
      [ -f "$RAW" ] && grep -q 'counters:' "$RAW" && continue
      echo "--- GF MR2 gate arm_${ARM1TAG}_pnsb TOPK=1 ef${ef} ${basis} nq10000 $(date) ---" >> $M
      uptime >> $M 2>&1
      env YP_MR_TOPK=1 YP_LIGHTFOOT="$ARM1_PNSB_LFED" YP_BAND=1 YP_CAND=$cand YP_REPS=2 \
          YP_COUNT_HOPS=1 YP_VSKIP=1 YP_GF_FLAT=1 YP_EFS=$ef \
          "$BIN" "$CODES" "$SV" "$NR" "$P" "$ARM1_PNSB_GR" "$PAY" "$GTF" 10000 "$LVL" "$RV" \
          > "$RAW" 2>&1 || return 1
      grep '\[gate\]' "$RAW" >> $M
      pops=$(counters_of "$RAW" | cut -d' ' -f1); ppq=$((pops / 10000))
      [ "$ppq" -le 5000000 ] || { echo "=== CHURN GUARD TRIP arm1_pnsb ef${ef} ${basis}: pops/nq=$ppq > 5M ===" >> "$M"; return 1; }
    done
  done
  return 0
}

# ================= ARM DISPATCH =================
# Arms run in ladder order; each arm's build+gate is marker-resumable. The
# shortcut-pass stages self-skip without the win marker (coordinator verdict
# AFTER arm1 gates complete: touch $G/gf_mr2_arm1_win.marker for win/marginal).
run_arm1() {
  build_arm bq8_r48_l200_h2ssg 48 200 1050 || return 1
  run_stage arm1_gates 2 bash -c "'$0' gate_arm_only bq8_r48_l200_h2ssg" || return 1
}
run_arm2() {
  build_arm bq8_r48_l400_h2ssg 48 400 1200 || return 1
  run_stage arm2_gates 2 bash -c "'$0' gate_arm_only bq8_r48_l400_h2ssg" || return 1
}

# ================= MAIN (watchdog: whole-chain re-runnable, <=3 attempts) ====
case "${1:-all}" in
  gate_arm_only)
    # invoked as: gf_mr2_chain.sh gate_arm_only <armtag>  (from run_stage subshells)
    gate_arm "$2" || exit 1
    exit 0 ;;
esac

WATCH=0
while [ $WATCH -lt 3 ]; do
  WATCH=$((WATCH+1))
  echo "=== MR2 WATCHDOG attempt $WATCH/3 $(date) ===" >> "$M"
  ok=1
  run_stage build 3 stage_build || ok=0
  [ $ok -eq 1 ] && run_stage guard_off 2 stage_guard_off || ok=0
  [ $ok -eq 1 ] && run_stage champ_ref 2 stage_champ_ref || ok=0
  [ $ok -eq 1 ] && { run_arm1 || ok=0; }
  [ $ok -eq 1 ] && { run_stage arm1_popfreq 2 stage_arm1_popfreq || ok=0; }
  [ $ok -eq 1 ] && { run_stage arm1_pnsb_build 2 stage_arm1_pnsb_build || ok=0; }
  [ $ok -eq 1 ] && { run_stage arm1_pnsb_lfed 2 stage_arm1_pnsb_lfed || ok=0; }
  [ $ok -eq 1 ] && { run_stage arm1_pnsb_gates 2 stage_arm1_pnsb_gates || ok=0; }
  [ $ok -eq 1 ] && { run_arm2 || ok=0; }
  if [ $ok -eq 1 ]; then break; fi
  echo "=== MR2 WATCHDOG restart in 300s $(date) ===" >> "$M"
  sleep 300
done
[ $ok -eq 1 ] || { echo "=== GF MR2 CHAIN HARD FAIL after $WATCH attempts $(date) ===" >> "$M"; exit 1; }

# ---- COMPLETENESS GATE (no silent completion) ----
MISS=0
for f in "$RUNS"/champ_ef{64,128,256,512,1280}_{exact,gt100}.log \
         "$RUNS"/arm_bq8_r48_l200_h2ssg_ef{64,128,256,512,1280}_{exact,gt100}.log \
         "$RUNS"/arm_bq8_r48_l400_h2ssg_ef{64,128,256,512,1280}_{exact,gt100}.log; do
  { [ -s "$f" ] && grep -q 'counters:' "$f"; } || { echo "=== COMPLETENESS FAIL: $f ===" >> "$M"; MISS=1; }
done
if [ -f "$G/gf_mr2_arm1_win.marker" ]; then
  for f in "$RUNS"/arm_bq8_r48_l200_h2ssg_pnsb_ef{64,128,256,512}_{exact,gt100}.log; do
    { [ -s "$f" ] && grep -q 'counters:' "$f"; } || { echo "=== COMPLETENESS FAIL (win path): $f ===" >> "$M"; MISS=1; }
  done
fi
[ $MISS -eq 0 ] && echo "=== GF MR2 CHAIN COMPLETE $(date) — all cells present ===" >> "$M" \
               || echo "=== GF MR2 CHAIN INCOMPLETE $(date) — see failures above ===" >> "$M"
exit $MISS
