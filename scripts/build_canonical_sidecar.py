#!/usr/bin/env python3
"""Canonical representative selection (policy, docs/tie_aware_scoring.md):

Given an independent BDC cluster (duplicate records of one work), pick the
ONE record the engine should display when any member is retrieved:

  1. most complete text (length of the normalized title+abstract, max 512)
  2. lowest corpus index (stability tie-break)

NOTE (2026-10-01): corpus ids carry NO version suffixes (stripped at source),
so "highest version" is not available as a signal; completeness is primary.
Earlier "version lineage" language in results = same-id duplicate rows.

Writes data/vines_10m/canonical_ids.u32 — for EVERY doc, the corpus index of
its cluster's canonical member (O(1) lookup at query time, no indirection).
Pair with cluster_ids_bdc.u32 (build_bdc_sidecar.py)."""
import os, re, json, time
import numpy as np

ROOT = "/Users/mac/yellow_phoenix"; os.chdir(ROOT)
SRC = "data/vines_10m"
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.0f}s]", *a, flush=True)

pids = open(f"{SRC}/corpus_pids.txt").read().splitlines()
N = len(pids)
clu = np.fromfile(f"{SRC}/cluster_ids_bdc.u32", dtype=np.uint32)
assert clu.shape[0] == N
label = json.load(open("data/corpus_version.json"))["label"]

# text lengths from the export (t = normalized title+abstract, <=512 chars)
ln = np.empty(N, dtype=np.uint32)
with open(f"{SRC}/corpus_texts.jsonl") as f:
    for line in f:
        r = json.loads(line)
        ln[r["i"]] = len(r["t"])
log(f"text lengths loaded")

# (kept for provenance; vN suffixes are stripped at source — see header note)
vpat = re.compile(r"v(\d+)$")
ver = np.ones(N, dtype=np.int32)
for i, p in enumerate(pids):
    tail = p.split(":")[-1]
    m = vpat.search(tail)
    if m: ver[i] = int(m.group(1))
versioned = int((ver > 1).sum())
log(f"versions parsed (vN-suffixed: {versioned:,})")

# composite sort: cluster asc, version desc, length desc, index asc
order = np.lexsort((np.arange(N), -ln.astype(np.int64), -ver.astype(np.int64), clu))
s_clu = clu[order]
first = np.r_[True, s_clu[1:] != s_clu[:-1]]
canon_of_cluster = np.empty(int(clu.max()) + 1, dtype=np.uint32)
canon_of_cluster[s_clu[first]] = order[first]
canon = canon_of_cluster[clu]

# stats for the paper
n_clu = len(canon_of_cluster)
changed = int((canon != np.arange(N, dtype=np.uint32)).sum())
stats = {
    "file": "canonical_ids.u32", "n_docs": int(N), "n_clusters": int(n_clu),
    "policy": "most complete text -> lowest index (no version suffixes in corpus ids)",
    "docs_whose_canonical_is_another_record": changed,
    "clusters_with_multiple_records": int(n_clu - (np.bincount(clu) == 1).sum()),
    "label": label, "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
}
canon.tofile(f"{SRC}/canonical_ids.u32")
json.dump(stats, open(f"{SRC}/canonical_ids.meta.json", "w"), indent=1)
log(f"canonical member differs from first record in {changed:,}/{N:,} docs "
    f"({changed/n_clu:.2f}/cluster avg)")
log(f"versioned records: {versioned:,}; wrote {SRC}/canonical_ids.u32")
