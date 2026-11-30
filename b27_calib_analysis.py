#!/usr/bin/env python3
"""B27 JOINT CALIBRATION analysis — parse the chain log into the calibration
table. Paired-only verdicts: runs of one cell block alternate with its
incumbent partner runs (pair index p1..pN in file order); paired delta =
median over pairs of (incumbent walk_p50 / cell walk_p50 - 1) => positive %
means the cell is FASTER. Replacement rule: paired QPS better AND recall
>= 0.9316 floor. Pre-registered: PASS >= +5%, MARGINAL 2..5%, KILL-boring <2%.
Usage: b27_calib_analysis.py [--stage 1|2] [--json]
"""
import re, sys, json, statistics as st
from collections import defaultdict, OrderedDict

LOG = "/Users/mac/yp_ann/logs/b27_calib_chain.log"
FLOOR = 0.9316

LINE = re.compile(
    r"\[gate\] ef=(\d+) recall=([\d.]+) \(reps \[([\d., ]+)\]\) walk_p50=(\d+)us -> (\d+) QPS"
    r" M3 \(~(\d+) Xeon-equiv\) verify_p50=(\d+)us .*?band_size p50=(\d+) p95=(\d+) p99=(\d+)"
    r" hops=(\d+) edge_evals=(\d+) pruned=(\d+)")
TAG = re.compile(r"--- CALIB RUN tag=(\S+) ")

runs = []
cur_tag = None
for line in open(LOG, errors="replace"):
    m = TAG.search(line)
    if m:
        cur_tag = m.group(1)
    m = LINE.search(line)
    if m:
        reps = [float(x) for x in m.group(3).split(",") if x.strip()]
        runs.append({"tag": cur_tag, "ef": int(m.group(1)), "recall": float(m.group(2)),
                     "reps": reps, "walk": int(m.group(4)), "qps": int(m.group(5)),
                     "verify": int(m.group(7)), "band_p50": int(m.group(8)),
                     "pops": int(m.group(11)), "evals": int(m.group(12))})

# group into cell blocks: (stage, cell) -> {pair: {"cell": run, "inc": run}}
# tags: s{stage}_[inc_]{cell}_p{p}{a,b}
blocks = OrderedDict()
pat = re.compile(r"s(\d)_(?:(inc)_)?([A-Za-z0-9,_.]+)_p(\d+)[ab]")
for r in runs:
    m = pat.match(r["tag"] or "")
    if not m:
        continue
    stage, inc, cell, pair = m.group(1), m.group(2), m.group(3), m.group(4)
    key = (int(stage), cell)
    blocks.setdefault(key, defaultdict(dict))
    blocks[key][pair]["inc" if inc else "cell"] = r

want_stage = None
if "--stage" in sys.argv:
    want_stage = int(sys.argv[sys.argv.index("--stage") + 1])

def med(v):
    return st.median(v)

rows = []
for (stage, cell), pairs in blocks.items():
    if want_stage and stage != want_stage:
        continue
    pr = []
    cell_runs, inc_runs = [], []
    for p in sorted(pairs):
        d = pairs[p]
        if "cell" in d and "inc" in d:
            pr.append(d["inc"]["walk"] / d["cell"]["walk"] - 1.0)
            cell_runs.append(d["cell"]); inc_runs.append(d["inc"])
    if not cell_runs:
        continue
    paired = st.median(pr) * 100 if pr else float("nan")
    recall = med([r["recall"] for r in cell_runs])
    walk = med([r["walk"] for r in cell_runs])
    qps = med([r["qps"] for r in cell_runs])
    verify = med([r["verify"] for r in cell_runs])
    band = med([r["band_p50"] for r in cell_runs])
    pops = med([r["pops"] for r in cell_runs])
    evals = med([r["evals"] for r in cell_runs])
    inc_walk = med([r["walk"] for r in inc_runs])
    inc_recall = med([r["recall"] for r in inc_runs])
    ok_recall = recall >= FLOOR
    if paired != paired:
        verdict = "NO-PAIR"
    elif not ok_recall:
        verdict = f"FLOOR(recall<{FLOOR})"
    elif paired >= 5.0:
        verdict = "PASS"
    elif paired >= 2.0:
        verdict = "MARGINAL"
    else:
        verdict = "KILL-boring"
    rows.append({"stage": stage, "cell": cell, "recall": recall, "walk": walk,
                 "qps": qps, "verify": verify, "band_p50": band, "pops": pops,
                 "evals": evals, "paired_pct": paired, "inc_walk": inc_walk,
                 "inc_recall": inc_recall, "npairs": len(pr), "verdict": verdict,
                 "evals_vs_inc_pct": (evals / med([r["evals"] for r in inc_runs]) - 1) * 100
                 if inc_runs else float("nan")})

hdr = (f"{'stage':>5} {'cell':>12} | {'recall':>7} | {'walk_p50':>8} | {'QPS':>5} | {'verif':>5} "
       f"| {'band50':>6} | {'pops':>7} | {'evals':>9} | {'evΔ%':>6} | {'paired%':>7} | {'inc_walk':>8} | verdict")
print(hdr)
for r in rows:
    print(f"{r['stage']:>5} {r['cell']:>12} | {r['recall']:7.4f} | {r['walk']:8.0f} | {r['qps']:5.0f} | "
          f"{r['verify']:5.0f} | {r['band_p50']:6.0f} | {r['pops']:7.0f} | {r['evals']:9.0f} | "
          f"{r['evals_vs_inc_pct']:6.1f} | {r['paired_pct']:+7.2f} | {r['inc_walk']:8.0f} | {r['verdict']}")

if "--json" in sys.argv:
    out = sys.argv[sys.argv.index("--json") + 1]
    json.dump(rows, open(out, "w"), indent=1)
    print(f"[analysis] wrote {out}", file=sys.stderr)
