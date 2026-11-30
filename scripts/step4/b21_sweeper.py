#!/usr/bin/env python3
# B21 D1 DENSE-GRAPH sweeper analysis (2026-10-18): volume-law check on the dense graph.
# Extends b13_sweeper.py: accepts the 7-column CSV (q,pop,node,off0,off1,lat_ns,fetched_bytes)
# or the 6-column b13 format. Adds the D1 readout:
#   - pops total (must == gate hops counter)
#   - fetched bytes total / per-pop (dense 32-lane blocks -> fetched ~2x per pop at ~2x degree)
#   - per-pop cold cost vs b13 reference (volume law: per-pop cost UNCHANGED, pops down)
# Pure stdlib. Usage: b21_sweeper.py <csv> [K]
import sys, math, statistics

CSV = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 500
BLK = 3072
NEVER = 1 << 63

BUCKETS = [(0, 10), (10, 100), (100, 500), (500, 2000), (2000, NEVER + 1)]
BUCKET_NAMES = ["0-10", "10-100", "100-500", "500-2000", "never(>2000)"]
MIDS = [5, 55, 300, 1250, 4000]

rows = []
fetched = []
with open(CSV) as f:
    for line in f:
        p = line.strip().split(",")
        if len(p) not in (6, 7):
            continue
        q, pop, node, o0, o1, lat = (int(x) for x in p[:6])
        if len(p) == 7:
            fetched.append(int(p[6]))
        if o0 >= NEVER or o1 <= o0:
            continue
        rows.append((q, pop, o0, o1, lat))

n_all = len(rows)
last_touch = {}
lat_by_bucket = [[] for _ in BUCKETS]
lat_by_bucket_late_1blk = [[] for _ in BUCKETS]
lat = []
hot = 0
work = {}
for gi, (q, pop, o0, o1, l) in enumerate(rows):
    b0, b1 = o0 // BLK, (o1 - 1) // BLK
    dmin = None
    for b in range(b0, b1 + 1):
        t = last_touch.get(b)
        if t is not None:
            d = gi - t
            if dmin is None or d < dmin:
                dmin = d
        last_touch[b] = gi
    d = dmin if dmin is not None else NEVER
    if d <= K:
        hot += 1
    lat.append(l)
    work.setdefault(b1 - b0 + 1, []).append(l)
    for bi, (lo, hi) in enumerate(BUCKETS):
        if lo <= d < hi:
            lat_by_bucket[bi].append(l)
            if pop > 10 and b1 == b0:
                lat_by_bucket_late_1blk[bi].append(l)
            break

def med(v):
    return statistics.median(v) if v else float("nan")

meds = [med(v) for v in lat_by_bucket]
n_blocks_median = med([b for v in work for b in [0]])  # placeholder unused

print(f"# B21 SWEEPER ANALYSIS  csv={CSV}")
print(f"# pops(tcoloc rows)={n_all}  K(warm window)={K}")
print(f"# overall: median={med(lat):.0f}ns mean={statistics.mean(lat):.0f}ns")
if fetched:
    tf = sum(fetched)
    print(f"# fetched_bytes total={tf}  per_pop={tf/n_all:.0f}B  per_eval_ratio_vs_b13:")
    print(f"#   (b13 reference: 178274 pops, fetched ~1.07 blocks/pop avg deg 15.8)")
print()
print(f"{'bucket':<12} {'n':>8} {'median_ns':>10} {'frac_of_pops':>12}")
for bi, name in enumerate(BUCKET_NAMES):
    v = lat_by_bucket[bi]
    print(f"{name:<12} {len(v):>8} {meds[bi]:>10.0f} {len(v)/n_all:>12.3f}")
print()
print("# DEGREE CONTROL (late-phase AND single-block pops):")
for bi, name in enumerate(BUCKET_NAMES):
    v = lat_by_bucket_late_1blk[bi]
    if v:
        print(f"#   {name:<12} n={len(v):>7} median={med(v):>8.0f}ns mean={statistics.mean(v):>8.0f}ns")
print()
print("# latency vs pop work (blocks in popped node's range):")
for nb in sorted(work):
    v = work[nb]
    print(f"#   blocks={nb}: n={len(v)} median={med(v):.0f}ns mean={statistics.mean(v):.0f}ns")
print()
print("# D1 VOLUME-LAW READOUT")
print(f"# pops={n_all} (gate hops counter must match; b13 reference=178274)")
print(f"# hot-revisit rate @K={K}: {hot/n_all:.3f} (b13 reference=0.007)")
print(f"# cold(never) median={meds[-1]:.0f}ns (b13 reference=3625ns; single-block late control below)")
v = lat_by_bucket_late_1blk[-1]
if v:
    print(f"# cold single-block late median={med(v):.0f}ns n={len(v)} (b13 reference=3625ns)")
print(f"# VERDICT BASIS: if cold medians are within ~10% of b13's, per-pop cost is UNCHANGED")
print(f"# at 2x degree -> the walk saving is pure pops (102.3 vs 178.3 = -42.6%), volume law holds.")
