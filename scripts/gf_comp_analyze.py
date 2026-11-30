#!/usr/bin/env python3
"""gf_comp_analyze.py — paired interleaved table for the composition gates."""
import re, glob, statistics as st

RUNS = "/Users/mac/yp_ann/logs/gf_comp_runs"
rows = {}
for f in glob.glob(f"{RUNS}/*.log"):
    tag = f.split("/")[-1].replace(".log", "")
    m = re.match(r"([cs])(?:3p\d|_garnish_k8)_ef(\d+)", tag)
    if not m: continue
    arm, ef = m.group(1), int(m.group(2))
    txt = open(f).read()
    g = lambda p: [float(x) for x in re.findall(p, txt)]
    rec = g(r"recall@10\(dual-basis same-walk\)=([\d.]+)")
    pops = g(r"counters: pops=(\d+)")
    ev = g(r"edge_evals=(\d+)")
    w50 = g(r"walk_p50=([\d.]+)us")
    e2e = g(r"END2END: qps=(\d+)")
    ver = g(r"verify_p50=(\d+)us")
    if not (rec and pops): continue
    rows.setdefault(ef, {}).setdefault(arm, []).append(dict(
        rec=rec[0], pops=pops[0]/10000, ev=ev[0]/10000 if ev else None,
        w50=w50[0] if w50 else None, e2e=e2e[0] if e2e else None,
        ver=ver[0] if ver else None))

print(f"{'ef':>5} | {'arm':>4} | {'recall@10':>9} | {'pops/q':>7} | {'evals/q':>8} | {'walk_p50':>8} | {'e2e_qps':>7} | n")
for ef in sorted(rows):
    for arm in "cs":
        rs = rows[ef].get(arm)
        if not rs: continue
        print(f"{ef:>5} | {arm:>4} | {st.mean(r['rec'] for r in rs):9.4f} | "
              f"{st.mean(r['pops'] for r in rs):7.2f} | "
              f"{st.mean(r['ev'] for r in rs if r['ev']):8.1f} | "
              f"{st.mean(r['w50'] for r in rs if r['w50']):7.1f}us | "
              f"{st.mean(r['e2e'] for r in rs if r['e2e']):5.0f} | {len(rs)}")
    if "c" in rows[ef] and "s" in rows[ef]:
        cw = st.mean(r["w50"] for r in rows[ef]["c"] if r["w50"])
        sw = st.mean(r["w50"] for r in rows[ef]["s"] if r["w50"])
        print(f"      paired walk delta (s - c): {sw-cw:+.1f}us ({(sw/cw-1)*100:+.1f}%)")
    print("-" * 80)
