#!/usr/bin/env python3
"""Build the INDEPENDENT BDC cluster sidecar (spec: docs/algorithms.md,
docs/tie_aware_scoring.md). Clusters come only from sources the hash never
sees: base arXiv ID (v-suffix stripped) + identical normalized title+abstract
(md5[:8] texthash from corpus_export). NOT the hash twin graph (circular).

Writes data/vines_10m/cluster_ids_bdc.u32 — one uint32 cluster id per doc,
aligned row-for-row with corpus_pids.txt / hash1024.bin (all @ N docs)."""
import os, re, time, json
import numpy as np

ROOT = "/Users/mac/yellow_phoenix"; os.chdir(ROOT)
SRC = "data/vines_10m"
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.0f}s]", *a, flush=True)

pids = open(f"{SRC}/corpus_pids.txt").read().splitlines()
N = len(pids)
th = np.fromfile(f"{SRC}/corpus_texthash.u64", dtype=np.uint64)
assert len(th) == N, (len(th), N)
strip_v = re.compile(r"v\d+$")
base = np.array([strip_v.sub("", p.split(":")[-1]) for p in pids])
log(f"corpus N={N:,} (label {json.load(open('data/corpus_version.json'))['label']})")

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
    n_unions = 0
    for gi in range(len(change) - 1):
        s0, s1 = change[gi], change[gi + 1]
        if s1 - s0 < 2: continue
        grp = order[s0:s1]
        for j in grp[1:]: union(grp[0], j); n_unions += 1
    return n_unions

u1 = union_by_key(base)
log(f"base-id unions: {u1:,}")
u2 = union_by_key(th)
log(f"texthash unions: {u2:,}")

roots = np.fromiter((find(i) for i in range(N)), dtype=np.int64, count=N)
_, labels = np.unique(roots, return_inverse=True)
labels = labels.astype(np.uint32)
n_clu = int(labels.max()) + 1
sizes = np.bincount(labels)
multi = int((sizes > 1).sum())
log(f"clusters: {n_clu:,} total, {multi:,} multi-doc, largest {int(sizes.max())}")

labels.tofile(f"{SRC}/cluster_ids_bdc.u32")
json.dump({"file": "cluster_ids_bdc.u32", "n_docs": int(N), "n_clusters": n_clu,
           "multi_doc_clusters": multi, "largest_cluster": int(sizes.max()),
           "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "source": "independent BDC partition (base-id + texthash union-find)",
           "label": json.load(open("data/corpus_version.json"))["label"]},
          open(f"{SRC}/cluster_ids_bdc.meta.json", "w"), indent=1)
log(f"wrote {SRC}/cluster_ids_bdc.u32 ({N * 4:,} bytes)")
