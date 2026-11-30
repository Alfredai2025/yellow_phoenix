#!/usr/bin/env python3
"""Dedup-aware R@1: the honest high number.
Same protocol as the gate exams (eval seed 31337, 1000 queries, K=200,
full 5.65M corpus shortlist), scored two ways:
  strict        = true doc is top-1 (1024-bit hamming ranking)
  cluster-aware = top-1 doc shares the true doc's INDEPENDENT BDC cluster
Reads cluster IDs from data/vines_10m/cluster_ids_bdc.u32 (written by
build_bdc_sidecar.py — base-id + identical-text union-find, sources the
hash never sees). 2026-10-01: replaced the hash-derived twin_graph (circular,
rebuilt by this independent partition). SMOKE=1 validates on the 200k prefix."""
import os, sys, time, json
import numpy as np

ROOT = "/Users/mac/yellow_phoenix"; os.chdir(ROOT); sys.path.insert(0, ROOT)
cfg = json.load(open("data/vines_10m/config.json"))
N = int(cfg["n_docs"]); K = 200; EVAL_Q = 1000; SEED_EVAL = 31337
SMOKE = os.environ.get("SMOKE") == "1"
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.0f}s]", *a, flush=True)

POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
h1k = np.memmap("data/vines_10m/hash1024.bin", dtype=np.uint8, mode="r").reshape(N, 128)
clu = np.fromfile("data/vines_10m/cluster_ids_bdc.u32", dtype=np.uint32)
assert clu.shape[0] == N
log(f"independent BDC sidecar loaded: {len(np.unique(clu)):,} clusters")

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
    sel = sel[np.argsort(dd[sel], kind="stable")]   # align indices WITH their distances
    return ii[sel], dd[sel]

if SMOKE: N = 200_000; EVAL_Q = 50; h1k = h1k[:N]; clu = clu[:N]
rng = np.random.default_rng(SEED_EVAL)
eq = rng.choice(N, EVAL_Q, replace=False)
r1_strict = r1_cluster = twin_caught = 0; evald = 0
for qi, q in enumerate(eq):
    top, dsort = shortlist(q)
    order = top[np.argsort(dsort, kind="stable")]
    best = order[0]
    if q not in set(top.tolist()): continue
    evald += 1
    if best == q: r1_strict += 1
    elif clu[best] == clu[q]: twin_caught += 1
    if clu[best] == clu[q]: r1_cluster += 1
    if (qi + 1) % 250 == 0:
        log(f"eval {qi+1}/{EVAL_Q} strict {r1_strict/evald*100:.1f} cluster {r1_cluster/evald*100:.1f}")

log("=" * 64)
log(f"DEDUP-AWARE @5.65M (n={evald}): strict R@1 {r1_strict/evald*100:.1f}% | "
    f"cluster-aware {r1_cluster/evald*100:.1f}% | delta {+(r1_cluster-r1_strict)/evald*100:.1f}pp")
log(f"misses rescued by independent cluster: {twin_caught}")
label = json.load(open("data/corpus_version.json"))["label"]
res = {"corpus_version": label, "cluster_sidecar": "cluster_ids_bdc.u32",
       "ranking": "1024-bit hamming shortlist", "Q": evald,
       "r1_strict": round(r1_strict / evald * 100, 2),
       "r1_cluster": round(r1_cluster / evald * 100, 2),
       "rescued": twin_caught}
json.dump(res, open("data/vines_10m/dedup_aware_result.json", "w"), indent=1)
log(f"wrote data/vines_10m/dedup_aware_result.json ({label})")
