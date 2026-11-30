#!/usr/bin/env python3
# B20 BURST-POPPING ANALYSIS (2026-10-18): per-arm readout for the
# locality-biased burst-popping mechanism (builder block 20).
#
# Extends b19_row.py with an ARM column: parses the sweep run log (sections
# split on "=== ARM <name> ===" markers, each section carrying that arm's
# [gate]/[prof] lines) and, when the arm's per-pop sweeper CSV exists
# (b20_sweep_<arm>.csv), computes the page-locality metrics:
#   1. same-page rate (16KB, dist-1, pop>10, per-query boundaries)
#   2. same-page vs diff-page median pop latency (within-run contrast,
#      single-block control, b13/b19 design — noise-immune)
#   3. within-W adjacency rate: fraction of pops whose block is within
#      +-W blocks of the PREVIOUS pop's block (direct burst-chaining
#      telemetry; W parsed from the arm name w<W>)
# Per-arm gate stats: recall, walk_p50, hops, edge_evals, burst_pops,
# key_ok, blk_ok (engagement evidence).
#
# PRE-REGISTERED READOUT (from the block-20 brief):
#   P1: same-page rate rises from 0.00% (B19) to >=15% at W>=32
#   P2: same-page pops >=1.3x cheaper than cross-page (median, within-run)
#   P3: paired A/B walk_p50 delta <= -10% at some W
#   KILL: recall breach (>0.001 from 0.9353) at any W, OR same-page <5% at
#         all W (bias not engaging), OR walk not faster at any W
# Usage: b20_burst.py <run_log> <csv_dir> [out]
import sys, os, math, statistics, re

LOG = sys.argv[1]
CDIR = sys.argv[2]
OUT = sys.argv[3] if len(sys.argv) > 3 else None
BLK = 3072
PAGE = 16384
WARM = 10
NEVER = 1 << 63

t_out = []
def emit(s=""):
    t_out.append(s)
    if OUT is None:
        print(s)

def med(v):  return statistics.median(v) if v else float("nan")
def mean(v): return statistics.mean(v) if v else float("nan")

# ---------- parse run log into ORDERED sections ----------
# sections: list of (name, stats) in log order (each === ARM === marker opens
# a new section — off_p1 appears 3x and each occurrence is a DISTINCT
# same-session OFF for pairing). arms keeps the last occurrence per name for
# the CSV-metrics table (1000-arms have unique names).
txt = open(LOG).read()
sections = []
cur = None
def newsec(name):
    global cur
    cur = {}
    sections.append((name, cur))
for line in txt.splitlines():
    m = re.match(r"=== ARM (\S+) ===", line)
    if m:
        newsec(m.group(1))
        continue
    if cur is None:
        continue
    g = re.search(r"\[gate\] ef=\d+ recall=([\d.]+) \(reps \[([\d., ]+)\]\) walk_p50=(\d+)us -> (\d+) QPS", line)
    if g:
        cur["recall"] = float(g.group(1))
        cur["walk_p50"] = int(g.group(3))
        cur["qps"] = int(g.group(4))
    g = re.search(r"hops=(\d+) edge_evals=(\d+)", line)
    if g:
        cur["hops"] = int(g.group(1))
        cur["evals"] = int(g.group(2))
    g = re.search(r"\[prof\] queries=(\d+) pops=(\d+).*?burst_pops=(\d+) scan_pops=(\d+) key_ok=(\d+) blk_ok=(\d+)", line)
    if g:
        cur["burst"] = int(g.group(3))
        cur["scan"] = int(g.group(4))
        cur["key_ok"] = int(g.group(5))
        cur["blk_ok"] = int(g.group(6))
    if "ARMED" in line:
        cur["armed"] = True
arms = {}
for name, st in sections:
    arms[name] = st

# ---------- per-arm CSV page metrics ----------
def page_metrics(csv, w_blocks):
    rows = []
    with open(csv) as f:
        for line in f:
            p = line.strip().split(",")
            if len(p) < 6:
                continue
            try:
                q, pop, node, o0, o1, lat = (int(x) for x in p[:6])
            except ValueError:
                continue
            if o0 >= NEVER or o1 <= o0:
                continue
            rows.append((q, pop, o0, o1, lat))
    n = len(rows)
    if n == 0:
        return None
    qs   = [r[0] for r in rows]
    pops = [r[1] for r in rows]
    offs = [r[2] for r in rows]
    lats = [r[4] for r in rows]
    pid  = [o // PAGE for o in offs]
    one_blk = [(r[3]-1)//BLK == r[2]//BLK for r in rows]
    # metric 1: same-page rate dist-1 (within query, pop>WARM)
    same = diff = 0
    for i in range(1, n):
        if qs[i] != qs[i-1] or pops[i] <= WARM:
            continue
        if pid[i] == pid[i-1]: same += 1
        else: diff += 1
    hit1 = same / (same + diff) if same + diff else float("nan")
    # metric 2: same-page vs diff-page latency (single-block control)
    sv, dv = [], []
    for i in range(1, n):
        if qs[i] != qs[i-1] or pops[i] <= WARM:
            continue
        if not (one_blk[i] and one_blk[i-1]):
            continue
        (sv if pid[i] == pid[i-1] else dv).append(lats[i])
    ratio = med(dv)/med(sv) if sv and dv else float("nan")
    # metric 3: within +-W blocks of previous pop (burst chaining)
    adj = nad = 0
    for i in range(1, n):
        if qs[i] != qs[i-1] or pops[i] <= WARM:
            continue
        d = abs(offs[i]//BLK - offs[i-1]//BLK)
        if d <= w_blocks: adj += 1
        else: nad += 1
    adjr = adj / (adj + nad) if adj + nad else float("nan")
    return dict(n=n, hit1=hit1, nsame=len(sv), ndiff=len(dv),
                same_med=med(sv) if sv else float("nan"),
                diff_med=med(dv) if dv else float("nan"),
                ratio=ratio, adjr=adjr)

# ---------- table ----------
results = {}
emit("#" + "-"*100)
emit(f"{'arm':14s} {'recall':>7s} {'walk_p50':>8s} {'QPS':>5s} {'hops':>7s} {'evals':>8s} "
     f"{'burst%':>7s} {'page_hit%':>9s} {'Wadj%':>6s} {'same_med':>9s} {'diff_med':>9s} {'diff/same':>9s}")
seen = {}
for arm, st in sections:
    seen[arm] = seen.get(arm, 0) + 1
    tag = arm if seen[arm] == 1 else f"{arm}#{seen[arm]}"
    w = 0
    m = re.search(r"w(\d+)", arm)
    if m: w = int(m.group(1))
    csv = os.path.join(CDIR, f"b20_sweep_{arm}.csv")
    pm = page_metrics(csv, w) if os.path.exists(csv) else None
    burst_pct = 100.0*st["burst"]/st["scan"] if st.get("scan") else 0.0
    results[tag] = (st, pm, arm)
    hit = f"{pm['hit1']*100:9.2f}" if pm else "     (no csv)"
    adj = f"{pm['adjr']*100:6.2f}" if pm else "   -  "
    sm  = f"{pm['same_med']:9.0f}" if pm else "     -   "
    dm  = f"{pm['diff_med']:9.0f}" if pm else "     -   "
    rt  = f"{pm['ratio']:9.2f}" if pm else "   -   "
    emit(f"{tag:14s} {st.get('recall',float('nan')):7.4f} {st.get('walk_p50',0):8d} "
         f"{st.get('qps',0):5d} {st.get('hops',0):7d} {st.get('evals',0):8d} "
         f"{burst_pct:7.2f} {hit} {adj} {sm} {dm} {rt}")

# ---------- paired A/B by LOG ORDER ----------
# OFF pairing rule: the nearest preceding section whose name starts with
# "off" is this W-run's same-session OFF (the driver interleaves them).
emit()
emit("PAIRED A/B (nearest preceding off* section = same-session OFF; delta% = (W-off)/off):")
last_off = None
pairs_by_w = {}
for arm, st in sections:
    if arm.startswith("off"):
        last_off = st; continue
    m = re.match(r"w(\d+)_p(\d+)$", arm)
    if m and last_off and "walk_p50" in st and "walk_p50" in last_off:
        w, p = int(m.group(1)), int(m.group(2))
        d = 100.0*(st["walk_p50"] - last_off["walk_p50"])/max(1, last_off["walk_p50"])
        pairs_by_w.setdefault(w, []).append((p, last_off["walk_p50"], st["walk_p50"], d))
p3 = {}
for w, pl in sorted(pairs_by_w.items()):
    for p, ow, ww, d in pl:
        emit(f"  W={w:4d} pair{p}: off={ow}us W={ww}us delta={d:+.1f}%")
    med_d = statistics.median([d for *_, d in pl])
    p3[w] = med_d
    emit(f"  W={w:4d} paired median delta = {med_d:+.1f}%  ({len(pl)} pairs)")

# ---------- pre-registered readout ----------
emit()
emit("PRE-REGISTERED READOUT:")
hit32 = None; hit_any = {}
for arm, (st, pm, _n) in results.items():
    m = re.search(r"w(\d+)_1000$", arm)
    if m and pm: hit_any[int(m.group(1))] = pm["hit1"]
    if arm == "off1000_pre" and pm: hit_any[0] = pm["hit1"]
off_hit = hit_any.get(0)
recalls = {arm: st.get("recall") for arm, (st, pm, _n) in results.items() if "w" in arm}
worst_recall = min((r for r in recalls.values() if r), default=float("nan"))
recall_breach = worst_recall < 0.9353 - 0.001
emit(f"  recall: worst armed arm = {worst_recall:.4f} (guard 0.9353 +/- 0.001) -> "
     f"{'BREACH' if recall_breach else 'PASS'}")
if off_hit is not None:
    emit(f"  same-page rate (nq1000, 16KB dist-1): OFF={off_hit*100:.2f}%  " +
         "  ".join(f"W={w}:{h*100:.2f}%" for w, h in sorted(hit_any.items()) if w))
    p1 = {w: h for w, h in hit_any.items() if w and h >= 0.15}
    emit(f"  P1 (>=15% at W>=32): {'MET ' + str({w: f'{h*100:.1f}%' for w, h in p1.items()}) if p1 else 'MISSED'}")
else:
    emit("  same-page rate: OFF nq1000 arm missing — cannot evaluate")
kill_low = (len(hit_any) > 1 and all(h < 0.05 for w, h in hit_any.items() if w))
emit(f"  KILL-low-engagement (same-page <5% at ALL W): {'TRIPPED' if kill_low else 'not tripped'}")
p2 = {}
for arm, (st, pm, _n) in results.items():
    if pm and pm["ratio"] == pm["ratio"]:
        m = re.search(r"w(\d+)_1000$", arm)
        if m: p2[int(m.group(1))] = pm["ratio"]
if p2:
    emit("  P2 (same-vs-cross page latency ratio, nq1000, single-block control): " +
         "  ".join(f"W={w}:{r:.2f}" for w, r in sorted(p2.items())))
    met2 = {w: r for w, r in p2.items() if r >= 1.3}
    emit(f"  P2 >=1.3x: {'MET ' + str(met2) if met2 else 'MISSED'}")
else:
    emit("  P2: no nq1000 armed CSVs — cannot evaluate")
if p3:
    emit("  P3 paired walk_p50 deltas (nq200 medians): " +
         "  ".join(f"W={w}:{d:+.1f}%" for w, d in sorted(p3.items())))
    met3 = {w: d for w, d in p3.items() if d <= -10.0}
    emit(f"  P3 <=-10%: {'MET ' + str(met3) if met3 else 'MISSED'}")

if OUT:
    with open(OUT, "w") as f:
        f.write("\n".join(t_out) + "\n")
    print(f"wrote {OUT} ({len(t_out)} lines)")
