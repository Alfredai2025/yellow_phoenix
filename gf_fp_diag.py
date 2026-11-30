#!/usr/bin/env python3
"""Diagnostic: replay cell o query 0; compare popped-node sequence vs the real
sweeper sequence; print the fill-boundary state (cd, worst, margin, qlen)."""
import sys
import numpy as np
sys.path.insert(0, "/Users/mac/yellow_phoenix")
import gf_fp_replay as R

cell = R.CELLS["o"]
edges, off, ep, nlayers, ver, ncnt = R.load_ypfl_layer0(cell["graph"])
codes, sv, nr, nr2 = R.load_cell_assets(cell)

# real q0 pop sequence from the sweeper CSV
real_seq = []
with open(cell["sweep"]) as f:
    for line in f:
        p = line.split(",")
        if int(p[0]) != 0:
            break
        real_seq.append(int(p[2]))
print(f"real q0 T={len(real_seq)}")

# replay with node-sequence tracking
import heapq
def replay_track(qi, max_pops=400):
    candidates, results = [], []
    visited = np.zeros(off.shape[0] - 1, dtype=bool)
    cache = {}
    def key(v):
        k = cache.get(v)
        if k is None:
            k = float(R.est_key_batch(qi, np.array([v]), codes, sv, nr, nr2)[0])
            cache[v] = k
        return k
    d0 = key(ep)
    heapq.heappush(candidates, (d0, ep))
    heapq.heappush(results, (-d0, ep))
    visited[ep] = True
    ef = R.EF
    seq, log = [], []
    pops = 0
    while candidates and pops < max_pops:
        cd, cidx = heapq.heappop(candidates)
        pops += 1
        worst = -results[0][0]
        seq.append(cidx)
        log.append((pops, cd, worst, len(candidates), len(results)))
        if len(results) >= ef and cd > worst:
            break
        nbrs = edges[off[cidx]:off[cidx + 1]]
        for b0 in range(0, len(nbrs), 32):
            block = nbrs[b0:b0 + 32]
            live = [int(t) for t in block if not visited[t]]
            for t in live:
                visited[t] = True
            if not live:
                continue
            rk = R.est_key_batch(qi, np.array(live), codes, sv, nr, nr2)
            order = np.argsort(rk, kind="stable")
            len0, nres = len(results), 0
            worst0 = -results[0][0]
            for oi in order:
                k = float(rk[oi]); t = int(live[oi])
                cur = len0 + nres
                res_ok = cur < ef or k < worst0
                if not res_ok:
                    break
                heapq.heappush(candidates, (k, t))
                heapq.heappush(results, (-k, t))
                nres += 1
            while len(results) > ef:
                heapq.heappop(results)
    return seq, log

seq, log = replay_track(0)
print(f"replay q0 T={len(seq)}")
# divergence point
n = min(len(seq), len(real_seq))
div = next((i for i in range(n) if seq[i] != real_seq[i]), None)
print(f"first divergence at pop index: {div} (replay T={len(seq)}, real T={len(real_seq)})")
if div is not None and div < 10:
    print("replay first 10:", seq[:10])
    print("real   first 10:", real_seq[:10])
# fill-boundary state
for (pops, cd, worst, ql, rl) in log:
    if len(real_seq) - 6 <= pops <= len(real_seq) + 6 or pops in (150, 155, 160, 178, 179, 180):
        print(f"pop {pops:4d} cd={cd:+.4f} worst={worst:+.4f} margin={cd - worst:+.5f} "
              f"qlen={ql} reslen={rl} {'TERMINAL' if rl >= R.EF and cd > worst else ''}")
