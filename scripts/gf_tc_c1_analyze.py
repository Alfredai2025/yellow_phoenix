#!/usr/bin/env python3
# gf_tc_c1_analyze.py — TRACK C C1 table: K x ef recall/pops/deltas + verdict.
import re, glob, sys
from collections import defaultdict

RUNS = "/Users/mac/yp_ann/logs/gf_tc_c1_runs"
def get(pat, txt, cast=float):
    m = re.search(pat, txt)
    return cast(m.group(1)) if m else None

cells = defaultdict(list)
for f in glob.glob(f"{RUNS}/k*_p*_ef*.log"):
    tag = f.split("/")[-1].replace(".log","")
    k = int(tag.split("_")[0][1:]); ef = int(tag.split("_ef")[1])
    txt = open(f).read()
    pops = get(r"counters: pops=(\d+)", txt, int)
    evals = get(r"edge_evals=(\d+)", txt, int)
    rec100 = get(r"recall=([0-9.]+)", txt)
    rec10 = get(r"recall@10\(dual-basis same-walk\)=([0-9.]+)", txt)
    wp50 = get(r"walk_p50=([0-9.]+)us", txt)
    cells[(ef,k)].append(dict(pops=pops, evals=evals, rec100=rec100, rec10=rec10, wp50=wp50, tag=tag))

print("=== GF_TC C1 MULTI-ENTRY @ TOPK=1 (champion PNSB-V0, exact-gt, nq10000 reps2, 2 pairs; counters deterministic, timings SCOUT M3*) ===")
for ef in (64, 128):
    print(f"\n--- ef{ef} ---")
    print(f"{'K':>3} {'rec@100':>8} {'rec@10':>8} {'pops':>9} {'dpops%':>7} {'evals':>9} {'devals%':>7} {'walk_p50us':>10}")
    base = None
    for k in (1,4,8,16):
        cs = cells[(ef,k)]
        assert len(cs)==2, f"{ef},{k}: {len(cs)} cells"
        for c in cs:
            assert c["pops"] == cs[0]["pops"] and c["rec100"] == cs[0]["rec100"], f"pair mismatch {ef},{k}"
        c = cs[0]
        if k == 1: base = c
        print(f"{k:>3} {c['rec100']:>8.4f} {c['rec10']:>8.4f} {c['pops']:>9} "
              f"{100*(c['pops']-base['pops'])/base['pops']:>+7.2f} {c['evals']:>9} "
              f"{100*(c['evals']-base['evals'])/base['evals']:>+7.2f} {c['wp50']:>10.0f}")
    # recall-per-pop (dilution vs routing discriminator)
    print("    efficiency rec@100 per 1k pops (higher=less dilution):")
    for k in (1,4,8,16):
        c = cells[(ef,k)][0]
        print(f"      K={k}: {1000*c['rec100']/c['pops']:.4f}")
