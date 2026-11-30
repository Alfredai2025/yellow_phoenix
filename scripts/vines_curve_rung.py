#!/usr/bin/env python3
"""CURVE RUNG — theory-guided curved snake features, governor-style keep-or-revert.

Adds (opt-in, config['curves']): rho_ham, rho_1k, logit_ham_r, logit_opq_r, weave.
Refits the gate THROUGH the production _features path, evals baseline vs curved
on the SAME queries, keeps the winner (config + gate.npz), reverts otherwise.
"""
import os, sys, json, time, shutil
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

cfg_p = os.path.join(DIR, "config.json")
backup = cfg_p + ".bak"
cfg = json.load(open(cfg_p))
base_features = list(cfg["features"])

log("building training pairs through production _features (curves ON)")
vr_base = VineReranker(profile=PROFILE, mode="ram", curves=False)
vr = VineReranker(profile=PROFILE, mode="ram", curves=True)
E = np.load("data/paper_embeddings_arxiv_1m.npy", mmap_mode="r")
En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
N = len(E)
H512 = np.ascontiguousarray(np.load("data/itq_hashes_1m_arxiv.npy", mmap_mode="r")).view(np.uint64)

def shortlist(qi):
    ham = np.bitwise_count(H512 ^ H512[qi]).sum(axis=1)
    ham[qi] = 1 << 30
    sl = np.argpartition(ham, K)[:K]
    return sl[np.argsort(ham[sl])], ham[sl]

gt_idx = np.load(os.path.join(DIR, "eval_qidx.npy"))
gt = np.load("data/vines/eval_qidx_gt.npy")
rng = np.random.default_rng(7)
excl = set(gt_idx.tolist())
cand_q = np.array([i for i in rng.choice(N, 60000, replace=False) if i not in excl])[:15000]

Feats, Labs = [], []
t = time.time()
for qi in cand_q:
    qi = int(qi)
    sl, ham = shortlist(qi)
    best = int(np.argmax(En[sl] @ En[qi]))
    Feats.append(vr._features(np.asarray(E[qi], dtype=np.float32), sl, ham))
    Labs.append((np.arange(K) == best).astype(np.float32))
F = np.concatenate(Feats); Lb = np.concatenate(Labs)
log(f"matrix {F.shape} in {time.time()-t:.0f}s")

w = np.zeros(F.shape[1]); b = 0.0
pos_w = (len(Lb) - Lb.sum()) / max(Lb.sum(), 1)
sw = np.where(Lb == 1, pos_w, 1.0)
Fd = F.astype(np.float64)
for it in range(300):
    z = Fd @ w + b
    p = 1 / (1 + np.exp(-z))
    w -= 0.5 * ((Fd.T @ ((p - Lb) * sw)) / len(Lb) + 1e-4 * w)
    b -= 0.5 * ((p - Lb) * sw).mean()
log("curved gate fit (last 5 = curve weights):", np.round(w[-5:], 2))

g0 = np.load(os.path.join(DIR, "gate.npz"))     # baseline gate (11 weights, curves off)
r1_base = r1_curve = 0
for i in range(len(gt_idx)):
    qi = int(gt_idx[i])
    sl, ham = shortlist(qi)
    q = np.asarray(E[qi], dtype=np.float32)
    s0 = vr_base.gate_scores_with(q, sl, ham, g0["w"], float(g0["b"]))
    s1 = vr.gate_scores_with(q, sl, ham, w, b)
    if i < 3:
        print(f"  probe i={i} m0={sl[int(np.argmax(s0))]==gt[i,0]} m1={sl[int(np.argmax(s1))]==gt[i,0]} "
              f"s0fin={np.all(np.isfinite(s0))} s1fin={np.all(np.isfinite(s1))}", flush=True)
    r1_base += (sl[int(np.argmax(s0))] == gt[i, 0])
    r1_curve += (sl[int(np.argmax(s1))] == gt[i, 0])
Q = len(gt_idx)
r1_base = r1_base / Q * 100; r1_curve = r1_curve / Q * 100
log(f"baseline {r1_base:.1f}%  vs  curved {r1_curve:.1f}%  (delta {r1_curve - r1_base:+.1f}pp)")

KEEP = r1_curve > r1_base + 0.5   # keep only if better by >0.5pp
if KEEP:
    np.savez(os.path.join(DIR, "gate.npz"), w=w, b=b)
    cfg["curves"] = True
    json.dump(cfg, open(cfg_p, "w"), indent=1)
    log(f"KEEP: curves adopted ({r1_curve:.1f}%)")
else:
    log(f"REVERT: curves no gain ({r1_curve:.1f} vs {r1_base:.1f}); config untouched (no mid-run mutation)")
with open("data/vines/health.jsonl", "a") as f:
    f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "curve_rung": True,
                        "profile": PROFILE, "baseline": round(r1_base, 2),
                        "curved": round(r1_curve, 2), "kept": bool(KEEP)}) + "\n")
log("done")
