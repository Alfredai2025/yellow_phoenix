#!/usr/bin/env python3
"""Gate refit using the PRODUCTION feature path (yp_vines.gate_scores itself).

Lesson: duplicated feature builders (train vs eval) are where corruption hides.
This refit builds training pairs THROUGH VineReranker.gate_scores, so the gate
is fit to exactly what production computes.
"""
import os, sys, json, time, argparse
import numpy as np

ROOT = "/Users/mac/yellow_phoenix"
sys.path.insert(0, ROOT)
os.chdir(ROOT)
K = 200
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.0f}s]", *a, flush=True)

ap = argparse.ArgumentParser()
ap.add_argument("--profile", required=True)
ap.add_argument("--queries", type=int, default=15000)
args = ap.parse_args()

from yp_vines import VineReranker
vr = VineReranker(profile=args.profile, mode="ram")
E = np.load("data/paper_embeddings_arxiv_1m.npy", mmap_mode="r")
En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
N = len(E)
H512 = np.ascontiguousarray(np.load("data/itq_hashes_1m_arxiv.npy", mmap_mode="r")).view(np.uint64)

def shortlist(qi):
    ham = np.bitwise_count(H512 ^ H512[qi]).sum(axis=1)
    ham[qi] = 1 << 30
    sl = np.argpartition(ham, K)[:K]
    return sl[np.argsort(ham[sl])], ham[sl]

gt_idx = np.load(f"data/vines{'' if args.profile=='standard' else '_'+args.profile}/eval_qidx.npy")
rng = np.random.default_rng(7)
excl = set(gt_idx.tolist())
cand_q = np.array([i for i in rng.choice(N, 60000, replace=False) if i not in excl])[:args.queries]

log(f"building pairs through production gate_scores ({args.queries})")
Feats, Labs = [], []
t = time.time()
for j, qi in enumerate(cand_q):
    qi = int(qi)
    sl, ham = shortlist(qi)
    best = int(np.argmax(En[sl] @ En[qi]))
    q = np.asarray(E[qi], dtype=np.float32)
    # gate_scores gives scores; we need FEATURES: recompute via its internals is
    # brittle — instead compute per-candidate scores and train a pointwise model
    # on score-vs-label is wrong. Build features by calling the private pieces:
    F = vr._features(q, sl, ham)          # same matrix production scores with
    Feats.append(F)
    Labs.append((np.arange(K) == best).astype(np.float32))
    if j == 4999:
        log(f"  5K [{time.time()-t:.0f}s]")
F = np.concatenate(Feats); Lb = np.concatenate(Labs)
log(f"matrix {F.shape} in {time.time()-t:.0f}s")

log("fitting gate")
w = np.zeros(F.shape[1]); b = 0.0
pos_w = (len(Lb) - Lb.sum()) / max(Lb.sum(), 1)
sw = np.where(Lb == 1, pos_w, 1.0)
Fd = F.astype(np.float64)
for it in range(300):
    z = Fd @ w + b
    p = 1 / (1 + np.exp(-z))
    w -= 0.5 * ((Fd.T @ ((p - Lb) * sw)) / len(Lb) + 1e-4 * w)
    b -= 0.5 * ((p - Lb) * sw).mean()

out = f"data/vines{'' if args.profile=='standard' else '_'+args.profile}"
np.savez(os.path.join(out, "gate.npz"), w=w, b=b)
log(f"gate saved: {dict(zip(vr.spec, np.round(w,2)))}")

log("eval")
gt = np.load("data/vines/eval_qidx_gt.npy")
r1h = r1v = 0
for i in range(len(gt_idx)):
    qi = int(gt_idx[i])
    sl, ham = shortlist(qi)
    oracle = int(gt_idx[i])  # own-space oracle = gt row 0
    r1h += (sl[0] == gt[i, 0])
    q = np.asarray(E[qi], dtype=np.float32)
    s = vr.gate_scores_with(q, sl, ham, w, b)
    full = sl[np.argsort(-s)]
    r1v += (full[0] == gt[i, 0])
Q = len(gt_idx)
log(f"{args.profile}: hash-only {r1h/Q*100:.1f}% -> +vines {r1v/Q*100:.1f}% (production-path refit)")
