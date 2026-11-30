#!/usr/bin/env python3
"""Big-n validation: 10,000 queries, strict vs independent cluster-aware.
Tightens the confidence bound on the cluster-aware claim."""
import os, sys, time, re, json
import numpy as np

ROOT = "/Users/mac/yellow_phoenix"; os.chdir(ROOT); sys.path.insert(0, ROOT)
N = int(json.load(open("data/vines_10m/config.json"))["n_docs"]); K = 200; EVAL_Q = 10_000
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.0f}s]", *a, flush=True)

POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
h1k = np.memmap("data/vines_10m/hash1024.bin", dtype=np.uint8, mode="r").reshape(N, 128)
pids = open("data/vines_10m/corpus_pids.txt").read().splitlines()
th = np.fromfile("data/vines_10m/corpus_texthash.u64", dtype=np.uint64)
strip_v = re.compile(r"v\d+$")
base = np.array([strip_v.sub("", p.split(":")[-1]) for p in pids])

parent = np.arange(N, dtype=np.int64)
def find(a):
    while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
    return a
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb: parent[ra] = rb
def union_by_key(key):
    order = np.argsort(key, kind="stable")
    ks = key[order]
    change = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    for gi in range(len(change) - 1):
        s0, s1 = change[gi], change[gi + 1]
        if s1 - s0 < 2: continue
        grp = order[s0:s1]
        for j in grp[1:]: union(grp[0], j)
union_by_key(base); union_by_key(th)
roots = np.fromiter((find(i) for i in range(N)), dtype=np.int64, count=N)
_, clu = np.unique(roots, return_inverse=True)
log("independent clusters ready")

def shortlist(pos):
    qh = np.asarray(h1k[pos])
    bd, bi = [], []
    for s in range(0, N, 500_000):
        e = min(s + 500_000, N)
        d = POP[np.bitwise_xor(np.asarray(h1k[s:e]), qh)].sum(axis=1)
        idx = np.argpartition(d, min(K, e - s - 1))[:K]
        bd.append(d[idx]); bi.append(idx + s)
    dd = np.concatenate(bd); ii = np.concatenate(bi)
    kk = min(K, len(dd) - 1)
    sel = np.argpartition(dd, kk)[:K]
    sel = sel[np.argsort(dd[sel], kind="stable")]
    return ii[sel]

rng = np.random.default_rng(31337)
eq = rng.choice(N, EVAL_Q, replace=False)
r1_s = r1_i = 0; evald = 0; misses = []
for qi, q in enumerate(eq):
    top = shortlist(q)
    if q not in set(top.tolist()): continue
    evald += 1
    best = top[0]
    if best == q: r1_s += 1; r1_i += 1
    elif clu[best] == clu[q]: r1_i += 1; misses.append((q, best, "rescued"))
    else: misses.append((q, best, "FOREIGN"))
    if (qi + 1) % 2000 == 0: log(f"eval {qi+1}/{EVAL_Q} strict {r1_s/evald*100:.1f} indep {r1_i/evald*100:.1f}")

n_miss = evald - r1_s
rescue = sum(1 for m in misses if m[2] == "rescued")
foreign = sum(1 for m in misses if m[2] == "FOREIGN")
# Wilson lower bound at 95% on rescue rate
import math
p = rescue / max(n_miss, 1); z = 1.96
den = 1 + z * z / n_miss
cent = (p + z * z / (2 * n_miss)) / den
half = z * math.sqrt(p * (1 - p) / n_miss + z * z / (4 * n_miss * n_miss)) / den
log("=" * 64)
log(f"BIG-N VALIDATION (n={evald}):")
log(f"  strict       {r1_s/evald*100:.2f}%")
log(f"  independent  {r1_i/evald*100:.2f}%")
log(f"misses={n_miss} rescued={rescue} FOREIGN={foreign}")
log(f"cluster-aware lower bound (95% CI): {100*(r1_s/evald + n_miss/evald*max(0.0,cent-half)):.2f}%")
np.save("/tmp/big_n_misses.npy", np.array(misses, dtype=object))
