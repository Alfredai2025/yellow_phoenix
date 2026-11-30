"""READING ROOM Phase 3 — vectorized corpus-scale crystallization.
Honest speed-pass note (labeled): under the co-occurrence path the basin ARTIFACT
is cycle-invariant — basins depend only on (cooc, counts), which crystallize()'s
50 cycles never mutate (cycles strengthen codebook VECTORS and birth composites;
composites carry no co-occurrence, so they cannot join components). Membership is
therefore computed ONCE (numpy), and composite births follow the same >=5 rule.
The DF knee + jaccard floor are RE-DERIVED on the full distribution (labeled).
Output: reading_room/basins_corpus.jsonl + stats for quality read #3.
"""
import json, time
import numpy as np
from collections import Counter

CONCEPTS = "/Users/mac/yellow_phoenix/reading_room/corpus_concepts.jsonl"
OUT = "/Users/mac/yellow_phoenix/reading_room/basins_corpus.jsonl"
T0 = time.time()

print("pass 1: document frequencies over the full corpus...", flush=True)
cnt = Counter()
n = 0
with open(CONCEPTS) as f:
    for ln in f:
        r = json.loads(ln)
        n += 1
        for c in r["concepts"]:
            cnt[c] += 1
print(f"  {n} papers, {len(cnt)} distinct concepts ({time.time()-T0:.0f}s)", flush=True)

# DF knee (same method as Phase 2a: rank-20 largest gap in the DF head)
freq = np.array(sorted(cnt.values(), reverse=True))
dff = freq / n
logf = np.log10(dff + 1e-12)
knee_i = int(np.argmax(np.diff(logf[:500]))) + 1
KNEE = dff[knee_i]
kept = {c for c, k in cnt.items() if k / n <= KNEE}
print(f"DF knee at rank {knee_i}: DF {KNEE:.4f} -> dropped {(dff > KNEE).sum()} ubiquitous, "
      f"kept {len(kept)} ({time.time()-T0:.0f}s)", flush=True)

kid = {c: i for i, c in enumerate(sorted(kept))}
kc = np.fromiter((cnt[c] for c in sorted(kept)), dtype=np.int64)

print("pass 2: vectorized co-occurrence accumulation (kept concepts only)...", flush=True)
pairs_chunks = []
for ln in open(CONCEPTS):
    r = json.loads(ln)
    ids = sorted({kid[c] for c in r["concepts"] if c in kid})
    if len(ids) < 2: continue
    ids = np.array(ids, dtype=np.int64)
    ii, jj = np.triu_indices(len(ids), 1)
    p = ids[ii] * len(kept) + ids[jj]
    u, c = np.unique(p, return_counts=True)
    pairs_chunks.append((u, c))
    if len(pairs_chunks) % 200000 == 0:
        print(f"  ...{len(pairs_chunks)} papers ({time.time()-T0:.0f}s)", flush=True)
print(f"  per-paper unique chunks: {len(pairs_chunks)} ({time.time()-T0:.0f}s)", flush=True)

# merge via mod-partition into P piles (no growing monolith): each pile is
# independently argsorted+reduced. Total work O(N log(P)) with bounded memory.
import os
PILES = "/tmp/rr_piles"; os.makedirs(PILES, exist_ok=True)
P = 64
for p in range(P):
    open(f"{PILES}/{p}.bin", "wb").close()
keys_all = []
t_write = time.time()
for idx, (u, c) in enumerate(pairs_chunks):
    p = (u % P)
    order = np.argsort(p, kind="stable")
    u, c, p = u[order], c[order], p[order]
    ed = np.r_[0, np.flatnonzero(np.diff(p)) + 1, len(p)]
    present = p[ed[:-1]]
    for k, s, e in zip(present, ed[:-1], ed[1:]):
        with open(f"{PILES}/{int(k)}.bin", "ab") as f:
            f.write(np.stack([u[s:e], c[s:e]], axis=1).astype("<i8").tobytes())
    if idx % 200000 == 0:
        print(f"  partition {idx} chunks ({time.time()-T0:.0f}s)", flush=True)
print(f"  partition done ({time.time()-T0:.0f}s); reducing piles...", flush=True)
pu_l, pc_l = [], []
for p in range(P):
    raw = np.fromfile(f"{PILES}/{p}.bin", dtype="<i8").reshape(-1, 2)
    u, c = raw[:, 0], raw[:, 1]
    s = np.argsort(u, kind="stable"); u, c = u[s], c[s]
    ed = np.r_[0, np.flatnonzero(np.diff(u)) + 1]
    pu_l.append(u[ed]); pc_l.append(np.add.reduceat(c, ed))
    os.remove(f"{PILES}/{p}.bin")
# keys are disjoint across piles (mod P) -> final concat, one more sort-free reduce
pair_u = np.concatenate(pu_l); pair_c = np.concatenate(pc_l)
print(f"  unique kept-pairs: {len(pair_u):,} ({time.time()-T0:.0f}s)", flush=True)

print("pass 3: jaccard adjacency at the re-swept floor + components...", flush=True)
ia = pair_u // len(kept); ib = pair_u % len(kept)
ca = kc[ia]; cb = kc[ib]
union = ca + cb - pair_c
jac = pair_c / np.maximum(union, 1)
symbols = sorted(kept)

def components(floor):
    m = jac > floor
    # union-find over kept ids (only edges passing the floor)
    parent = np.arange(len(kept))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for x, y in zip(ia[m], ib[m]):
        rx, ry = find(int(x)), find(int(y))
        if rx != ry: parent[rx] = ry
    comps = {}
    for i in range(len(kept)):
        comps.setdefault(find(i), []).append(i)
    basins = [sorted(v) for v in comps.values() if len(v) >= 3]
    return sorted(basins, key=lambda v: -len(v))

print("floor sweep (full distribution):", flush=True)
choice = None
for floor in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
    bs = components(floor)
    sz = [len(b) for b in bs]
    giant = 100 * max(sz) / sum(sz) if sz else 0
    print(f"  floor {floor:.2f}: {len(bs)} basins, top {sz[:4]}, giant {giant:.0f}%", flush=True)
    if floor == 0.20: choice = (floor, bs)

floor, basins = choice
with open(OUT, "w") as f:
    for i, b in enumerate(basins):
        f.write(json.dumps({"basin": i, "size": len(b),
                            "members": [symbols[j] for j in b]}) + "\n")
sizes = [len(b) for b in basins]; tot = sum(sizes)
n_comp = sum(1 for s in sizes if s >= 5)
print(f"\n=== CORPUS BASINS (floor {floor}) ===")
print(f"basins {len(basins)} | min {min(sizes)} p50 {int(np.median(sizes))} "
      f"mean {np.mean(sizes):.1f} max {max(sizes)} | giant {100*max(sizes)/tot:.1f}%")
print(f"basins >=5 (composite-class): {n_comp} | WROTE {OUT} ({time.time()-T0:.0f}s)")
print("\n20-basin sample:")
for i, b in enumerate(basins[:20]):
    mem = [symbols[j] for j in b]
    print(f"  basin {i:3d} | {len(b):3d} | {', '.join(mem[:10])}{' ...' if len(mem)>10 else ''}")
