#!/usr/bin/env python3
"""R@10 CHECK for the curved max gate — same 1000-query yardstick as vines_eval."""
import os, sys, json, time
import numpy as np

ROOT = "/Users/mac/yellow_phoenix"
sys.path.insert(0, ROOT)
os.chdir(ROOT)
K = 200
PROFILE = "max"
DIR = f"data/vines_{PROFILE}"
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.0f}s]", *a, flush=True)

from yp_vines import VineReranker

vr = VineReranker(profile=PROFILE, mode="ram")   # curves read from config (True)
g = np.load(os.path.join(DIR, "gate.npz"))
w, b = g["w"].astype(np.float64), float(g["b"])
log(f"gate weights: {len(w)} (curves={'on' if len(w) > len(vr.cfg['features']) else 'OFF'})")

E = np.load("data/paper_embeddings_arxiv_1m.npy", mmap_mode="r")
N = len(E)
H512 = np.ascontiguousarray(np.load("data/itq_hashes_1m_arxiv.npy", mmap_mode="r")).view(np.uint64)

qidx = np.load("data/vines/eval_qidx.npy")
gt = np.load("data/vines/eval_qidx_gt.npy")
Q = len(qidx)

def shortlist(qi):
    ham = np.bitwise_count(H512 ^ H512[qi]).sum(axis=1)
    ham[qi] = 1 << 30
    sl = np.argpartition(ham, K)[:K]
    return sl[np.argsort(ham[sl])], ham[sl]

r1 = r10 = cand = 0
for i in range(Q):
    qi = int(qidx[i])
    sl, ham = shortlist(qi)
    cand += (gt[i, 0] in set(sl.tolist()))
    q = np.asarray(E[qi], dtype=np.float32)
    s = vr.gate_scores_with(q, sl, ham, w, b)
    full = sl[np.argsort(-s)]
    r1 += (full[0] == gt[i, 0])
    r10 += (gt[i, 0] in set(full[:10].tolist()))
    if i < 3:
        log(f"probe i={i} r1match={full[0]==gt[i,0]} r10match={gt[i,0] in set(full[:10].tolist())}")

log("=" * 70)
log(f"MAX profile (curved gate), Q={Q}:")
log(f"  R@1  {r1/Q*100:5.1f}%")
log(f"  R@10 {r10/Q*100:5.1f}%")
log(f"  cand@{K} {cand/Q*100:5.1f}%")
json.dump({"profile": PROFILE, "curves": bool(vr.curves), "Q": Q,
           "r1": r1 / Q * 100, "r10": r10 / Q * 100, "cand": cand / Q * 100},
          open(os.path.join(DIR, "r10_check.json"), "w"), indent=1)
log("saved data/vines_max/r10_check.json")
