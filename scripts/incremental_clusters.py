#!/usr/bin/env python3
"""IPCM — Algorithm 2: Incremental Purity-preserving Cluster Maintenance.
First proof: absorb the 10,019 pending DB records into existing clusters
WITHOUT a full rebuild; validate against a full BDC rebuild (ground truth)
over the extended key set. Guard: big-cluster bridge merges are deferred.
Cluster-only: no index/embedding mutation (the 10k have no vectors yet)."""
import os, sys, time, re, json, hashlib, sqlite3
import numpy as np

ROOT = "/Users/mac/yellow_phoenix"; os.chdir(ROOT); sys.path.insert(0, ROOT)
N_OLD = 5_646_335; CAP_ROWID = 5_659_037; SIGMA = 4
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.0f}s]", *a, flush=True)

# ---------- load existing state ----------
pids = open("data/vines_10m/corpus_pids.txt").read().splitlines()
th_old = np.fromfile("data/vines_10m/corpus_texthash.u64", dtype=np.uint64)
clu_old = None  # built below from independent keys (BDC partition), not the hash twin graph
strip_v = re.compile(r"v\d+$")
base_old = np.array([strip_v.sub("", p.split(":")[-1]) for p in pids])
log(f"existing: {N_OLD:,} records (independent BDC partition seeded below)")

# union-find seeded from old cluster labels (same label => same root)
db = sqlite3.connect("file:data/phoenix_arxiv_1m.db?mode=ro", uri=True)
new = db.execute("SELECT id, title, abstract FROM papers WHERE rowid > ? ORDER BY rowid", (CAP_ROWID,)).fetchall()
db.close()
N_NEW = len(new); N_ALL = N_OLD + N_NEW
parent = np.arange(N_ALL, dtype=np.int64)
def find(a):
    while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
    return a
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb: parent[max(ra, rb)] = min(ra, rb)
base_seed = np.array([strip_v.sub("", p.split(":")[-1]) for p in pids])
th_seed = np.fromfile("data/vines_10m/corpus_texthash.u64", dtype=np.uint64)
for key in (base_seed, th_seed):
    order = np.argsort(key, kind="stable")
    ks = key[order]
    ch = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    for gi in range(len(ch) - 1):
        s0, s1 = ch[gi], ch[gi + 1]
        if s1 - s0 < 2: continue
        grp = order[s0:s1]
        for j in grp[1:]: union(int(grp[0]), int(j))
log("union-find seeded from INDEPENDENT base+text keys (BDC partition)")

# sorted key indexes for lookup
def build_index(key):
    order = np.argsort(key, kind="stable")
    return key[order], order
bid_s, bid_o = build_index(base_old)
th_s, th_o = build_index(th_old)
def lookup(sorted_key, order, q):
    L = np.searchsorted(sorted_key, q, side="left")
    if L < len(sorted_key) and sorted_key[L] == q:
        return order[np.searchsorted(sorted_key, q, side="left"):np.searchsorted(sorted_key, q, side="right")]
    return np.array([], dtype=np.int64)

# cluster sizes + a representative doc per cluster
roots_old = np.fromiter((find(i) for i in range(N_OLD)), dtype=np.int64, count=N_OLD)
_, lab_old = np.unique(roots_old, return_inverse=True)
sizes = np.bincount(lab_old).astype(np.int64)
rep_of = np.full(len(sizes), -1, dtype=np.int64)
for i in range(N_OLD):
    if rep_of[lab_old[i]] == -1: rep_of[lab_old[i]] = i
log("lookup indexes ready")

# ---------- batch keys + Algorithm 2 step 4: in-batch self-clustering ----------
ws = re.compile(r"\s+")
def texthash(t, a):
    text = f"{(t or '').strip()}. {(a or '').strip()}"[:512] if (a or '').strip() else (t or '').strip()
    return np.frombuffer(hashlib.md5(ws.sub(" ", text.lower()).strip().encode()).digest()[:8], dtype=np.uint64)[0]

base_new = np.array([strip_v.sub("", p.split(":")[-1]) for p, _, _ in new])
th_new = np.array([texthash(t, a) for _, t, a in new])
pb = np.arange(N_NEW, dtype=np.int64)
def findb(a):
    while pb[a] != a: pb[a] = pb[pb[a]]; a = pb[a]
    return a
def unionb(a, b):
    ra, rb = findb(a), findb(b)
    if ra != rb: pb[max(ra, rb)] = min(ra, rb)
for key in (base_new, th_new):
    order = np.argsort(key, kind="stable")
    ks = key[order]
    ch = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    for gi in range(len(ch) - 1):
        s0, s1 = ch[gi], ch[gi + 1]
        if s1 - s0 < 2: continue
        grp = order[s0:s1]
        for j in grp[1:]: unionb(int(grp[0]), int(j))
comp = np.array([findb(i) for i in range(N_NEW)])
comp_id = {}
for i, c in enumerate(comp):
    comp_id.setdefault(int(c), []).append(i)
components = list(comp_id.values())
log(f"in-batch self-clustering: {N_NEW:,} docs -> {len(components):,} components")

# ---------- IPCM absorb (per component) ----------
stats = dict(new=0, attach=0, merge=0, deferred=0)
audit = []
for comp in components:
    ds = [N_OLD + i for i in comp]
    M = set()
    for i in comp:
        for m in lookup(bid_s, bid_o, base_new[i]): M.add(int(lab_old[m]))
        for m in lookup(th_s, th_o, th_new[i]): M.add(int(lab_old[m]))
    if not M:
        lab_d = len(sizes)
        sizes = np.append(sizes, len(comp)); rep_of = np.append(rep_of, ds[0])
        for d in ds[1:]: union(d, ds[0])          # component members share one root
        stats["new"] += 1
    else:
        sizes_m = sorted((int(sizes[c]), c) for c in M)
        if len(M) == 1:
            lab_d = sizes_m[0][1]; sizes[lab_d] += len(comp)
            union(ds[0], int(rep_of[lab_d]))
            for d in ds[1:]: union(d, ds[0])
            stats["attach"] += 1
        elif sizes_m[0][0] <= SIGMA:
            lab_d = sizes_m[0][1]
            union(ds[0], int(rep_of[lab_d]))
            for d in ds[1:]: union(d, ds[0])
            for _, c in sizes_m[1:]:
                union(int(rep_of[c]), int(rep_of[lab_d]))
                sizes[lab_d] += sizes[c]; sizes[c] = 0
            sizes[lab_d] += len(comp)
            stats["merge"] += 1
            audit.append(("merge", comp[0], [c for _, c in sizes_m]))
        else:
            first_key_match = None
            for i in comp:
                mm = lookup(bid_s, bid_o, base_new[i])
                if len(mm): first_key_match = int(lab_old[mm[0]]); break
                mm = lookup(th_s, th_o, th_new[i])
                if len(mm): first_key_match = int(lab_old[mm[0]]); break
            lab_d = first_key_match
            sizes[lab_d] += len(comp)
            union(ds[0], int(rep_of[lab_d]))
            for d in ds[1:]: union(d, ds[0])
            stats["deferred"] += 1
            audit.append(("deferred", comp[0], [c for _, c in sizes_m]))
log(f"IPCM absorb done: {stats}")

# final incremental roots for ALL docs (new docs unioned in attach/merge/deferred;
# 'new' docs are singletons)
roots_inc = np.fromiter((find(i) for i in range(N_ALL)), dtype=np.int64, count=N_ALL)
_, lab_inc = np.unique(roots_inc, return_inverse=True)

# ---------- ground truth: full BDC rebuild ----------
base_all = np.concatenate([base_old, [strip_v.sub("", p.split(':')[-1]) for p, _, _ in new]])
th_all = np.concatenate([th_old, [texthash(t, a) for _, t, a in new]])
p2 = np.arange(N_ALL, dtype=np.int64)
def find2(a):
    while p2[a] != a: p2[a] = p2[p2[a]]; a = p2[a]
    return a
def union2(a, b):
    ra, rb = find2(a), find2(b)
    if ra != rb: p2[max(ra, rb)] = min(ra, rb)
def union2_by_key(key):
    order = np.argsort(key, kind="stable")
    ks = key[order]
    ch = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    for gi in range(len(ch) - 1):
        s0, s1 = ch[gi], ch[gi + 1]
        if s1 - s0 < 2: continue
        grp = order[s0:s1]
        for j in grp[1:]: union2(int(grp[0]), int(j))
union2_by_key(base_all); union2_by_key(th_all)
r2 = np.fromiter((find2(i) for i in range(N_ALL)), dtype=np.int64, count=N_ALL)
_, lab_gt = np.unique(r2, return_inverse=True)
log("ground-truth BDC rebuild done")

# ---------- validate: partition agreement via member sets ----------
def members_by_label(lab):
    order = np.argsort(lab, kind="stable")
    ls = lab[order]
    ch = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1], True])
    mem = {}
    for gi in range(len(ch) - 1):
        mem[ls[ch[gi]]] = order[ch[gi]:ch[gi + 1]]
    return mem
mem_inc = members_by_label(lab_inc)
mem_gt = members_by_label(lab_gt)
agree = disagree = 0
unexpected = []
for bi in range(N_NEW):
    d = N_OLD + bi
    si = set(mem_inc[lab_inc[d]].tolist())
    sg = set(mem_gt[lab_gt[d]].tolist())
    if si == sg: agree += 1
    else:
        disagree += 1
        my_root = find(N_OLD + bi)
        explained = any(find(N_OLD + a[1]) == my_root for a in audit)
        if not explained:
            unexpected.append(bi)
            d = N_OLD + bi
            log(f"DEV doc {d} pid={new[bi][0]!r} base={base_new[bi]!r}")
            log(f"  inc members: {sorted(si)}")
            log(f"  gt  members: {sorted(sg)}")
log("=" * 64)
log(f"IPCM vs BDC (n={N_NEW:,}): exact cluster agreement {agree:,} | deviate {disagree:,}")
log(f"guard events: {len(audit)} | deviations NOT explained by a guard event: {len(unexpected)}")
json.dump({"stats": stats, "agree": int(agree), "disagree": int(disagree),
           "n_audit": len(audit), "unexpected": unexpected[:20],
           "audit_sample": audit[:20]},
          open("/tmp/ipcm_validation.json", "w"), indent=1)
log("-> /tmp/ipcm_validation.json")
