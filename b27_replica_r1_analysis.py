#!/usr/bin/env python3
"""B27 LEADERS-REPLICA R1 gate analysis — paired OFF/ON grid.

Parses ~/yp_ann/logs/b27_replica_r1_gate.log into per-run records
(cell, pair, arm) with [gate] timing/counters + 2000 RESDUMP FNVs each.
Checks: (1) bit-integrity OFF vs ON per query; (2) OFF counters vs banked
champion; (3) paired walk p50 deltas vs registry bands.
"""
import re, sys, statistics as st
from collections import defaultdict

LOG = "/Users/mac/yp_ann/logs/b27_replica_r1_gate.log"

SEG_RE = re.compile(r"^--- R1 cell=(\S+) pair(\d) (off|on) attempt(\d)")
STAGE_OK_RE = re.compile(r"^=== STAGE (\S+) (off|on) (\d) OK")
GATE_RE = re.compile(
    r"\[gate\] ef=(\d+) recall=([\d.]+) \(reps \[([\d.]+), ([\d.]+)\]\) "
    r"walk_p50=(\d+)us -> (\d+) QPS M3 .*?verify_p50=(\d+)us")
CNT_RE = re.compile(
    r"\[gate\] ef=(\d+) counters: pops=(\d+) edge_evals=(\d+) pruned=(\d+) vskip_blocks=(\d+)")
PF_RE = re.compile(r"\[gate\] replica r1: pf_records=(\d+) pf_lines=(\d+)")
FNV_RE = re.compile(r"\[gate\] RESDUMP qi=(\d+) len=(\d+) fnv=([0-9a-f]+)")

runs = []
cur = None
with open(LOG) as f:
    for line in f:
        m = SEG_RE.search(line)
        if m:
            cur = {"cell": m.group(1), "pair": int(m.group(2)),
                   "arm": m.group(3), "attempt": int(m.group(4)),
                   "fnv": {}, "pf": None}
            runs.append(cur)
            continue
        if cur is None:
            continue
        m = GATE_RE.search(line)
        if m:
            cur.update(recall=float(m.group(2)), walk_p50=int(m.group(5)),
                       qps=int(m.group(6)), verify_p50=int(m.group(7)))
            continue
        m = CNT_RE.search(line)
        if m:
            cur.update(pops=int(m.group(2)), edge_evals=int(m.group(3)),
                       pruned=int(m.group(4)), vskip=int(m.group(5)))
            continue
        m = PF_RE.search(line)
        if m:
            cur["pf"] = (int(m.group(1)), int(m.group(2)))
            continue
        m = FNV_RE.search(line)
        if m:
            cur["fnv"].setdefault(int(m.group(1)), []).append(m.group(3))

# Keep only successful final attempts (a segment followed by STAGE OK).
ok = set()
with open(LOG) as f:
    for line in f:
        m = STAGE_OK_RE.search(line)
        if m:
            ok.add((m.group(1), int(m.group(3)), m.group(2)))
runs = [r for r in runs if (r["cell"], r["pair"], r["arm"]) in ok
        and r.get("walk_p50") and len(r["fnv"]) == 1000
        and all(len(v) == 2 for v in r["fnv"].values())]

by_cell = defaultdict(lambda: defaultdict(list))
for r in runs:
    by_cell[r["cell"]][r["arm"]].append(r)

cells = ["pool", "po04pl1", "po04pl2", "po04pl4", "po08pl1", "po08pl2",
         "po08pl4", "po16pl1", "po16pl2", "po16pl4", "po32pl1", "po32pl2",
         "po32pl4"]

print(f"parsed {len(runs)} successful runs")
print("=" * 100)

# ---- 1. INTEGRITY: per-query FNV OFF vs ON, per cell (all pairs) ----
integ_bad = []
for cell in cells:
    offs = sorted(by_cell[cell]["off"], key=lambda r: r["pair"])
    ons = sorted(by_cell[cell]["on"], key=lambda r: r["pair"])
    mism = 0
    rep_self_mism = 0
    for po_, pn in zip(offs, ons):
        rep_self_mism += sum(1 for v in po_["fnv"].values() if v[0] != v[1])
        rep_self_mism += sum(1 for v in pn["fnv"].values() if v[0] != v[1])
        diff = [q for q in po_["fnv"] if po_["fnv"][q] != pn["fnv"].get(q)]
        mism += len(diff)
    status = "IDENTICAL" if mism == 0 and rep_self_mism == 0 else \
        f"MISMATCH {mism}/6000 (rep-self {rep_self_mism})"
    if mism:
        integ_bad.append(cell)
    print(f"[integ] {cell:9s} OFF-vs-ON per-query FNV: {status}")

# OFF counters vs banked champion (pops=133173 edge_evals=3097184 vskip=5075 recall 0.93656)
print("=" * 100)
print("[champion-guard] OFF arm counters vs banked champion")
for cell in cells:
    offs = by_cell[cell]["off"]
    pops = sorted({r["pops"] for r in offs})
    ee = sorted({r["edge_evals"] for r in offs})
    vs = sorted({r["vskip"] for r in offs})
    rc = sorted({r["recall"] for r in offs})
    match = (pops == [133173] and ee == [3097184] and vs == [5075])
    print(f"  {cell:9s} pops={pops} edge_evals={ee} vskip={vs} recall={rc} "
          f"{'MATCH' if match else 'DIVERGED'}")

# ---- 2. TIMING: paired deltas ----
print("=" * 100)
print(f"{'cell':9s} {'pair':4s} {'OFF us':>7s} {'ON us':>7s} {'delta%':>8s}   "
      f"{'OFF QPS':>8s} {'ON QPS':>8s}")
grid = {}
for cell in cells:
    offs = {r["pair"]: r for r in by_cell[cell]["off"]}
    ons = {r["pair"]: r for r in by_cell[cell]["on"]}
    deltas = []
    for p in sorted(offs):
        o, n = offs[p], ons[p]
        d = (n["walk_p50"] - o["walk_p50"]) / o["walk_p50"] * 100
        deltas.append(d)
        print(f"{cell:9s} p{p}   {o['walk_p50']:7d} {n['walk_p50']:7d} {d:+8.2f}   "
              f"{o['qps']:8d} {n['qps']:8d}")
    med = st.median(deltas)
    grid[cell] = med
    if med <= -20:
        verdict = "PASS"
    elif med <= -10:
        verdict = "MARGINAL"
    else:
        verdict = "KILL"
    print(f"  -> {cell:9s} median paired delta {med:+.2f}%  [{verdict}]")

best = min(grid, key=grid.get)
print("=" * 100)
print(f"best cell: {best} ({grid[best]:+.2f}%)")

# ---- 3. pool-only signal (cross-session) ----
print("=" * 100)
offs_all = [r["walk_p50"] for cell in cells for r in by_cell[cell]["off"]]
ons_pool = [r["walk_p50"] for r in by_cell["pool"]["on"]]
print(f"OFF walk_p50 all runs: median {st.median(offs_all):.0f} us "
      f"(min {min(offs_all)}, max {max(offs_all)}) [heap baseline, this session]")
print(f"pool-ON walk_p50: median {st.median(ons_pool):.0f} us "
      f"(min {min(ons_pool)}, max {max(ons_pool)}) [flat pool, no prefetch]")
print("banked dial-era champion walk_p50 = 1413 us (cross-session, noisier machine now)")
