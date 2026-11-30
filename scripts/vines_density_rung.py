#!/usr/bin/env python3
"""DENSITY RUNG — local-calibration features for the max gate, keep-or-revert.

Adds (opt-in, config['density'], appended in yp_vines._density):
  gap_ham, dense16, dense32, rho_lonely, rho1k_lonely
Theory: calibration error is density-shaped — the empty-region study's
surviving lesson (measure the gaps; never train on them). A lonely query's
distances are noisier; the gate should know WHERE the query lives.
Refits through the production _features path (curves ON, density ON),
evals saved-gate (16w) vs density gate (21w) on the SAME 1000 queries,
keeps winner (> +0.5pp), reverts otherwise. Probes always printed.
"""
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

vr_base = VineReranker(profile=PROFILE, mode="ram", curves=True, density=False)
vr = VineReranker(profile=PROFILE, mode="ram", curves=True, density=True)
assert vr.cfg.get("curves"), "curves must be adopted on this profile first"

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

log("building training pairs through production _features (curves ON, density ON)")
Feats, Labs = [], []
t = time.time()
for qi in cand_q:
    qi = int(qi)
    sl, ham = shortlist(qi)
    best = int(np.argmax(En[sl] @ En[qi]))
    Feats.append(vr._features(np.asarray(E[qi], dtype=np.float32), sl, ham))
    Labs.append((np.arange(K) == best).astype(np.float32))
F = np.concatenate(Feats); Lb = np.concatenate(Labs)
log(f"matrix {F.shape} in {time.time()-t:.0f}s  (expect 21 cols = 16 + 5 density)")

w = np.zeros(F.shape[1]); b = 0.0
pos_w = (len(Lb) - Lb.sum()) / max(Lb.sum(), 1)
sw = np.where(Lb == 1, pos_w, 1.0)
Fd = F.astype(np.float64)
for it in range(300):
    z = Fd @ w + b
    p = 1 / (1 + np.exp(-z))
    w -= 0.5 * ((Fd.T @ ((p - Lb) * sw)) / len(Lb) + 1e-4 * w)
    b -= 0.5 * ((p - Lb) * sw).mean()
log("density gate fit (last 5 = density weights):", np.round(w[-5:], 3))

g0 = np.load(os.path.join(DIR, "gate.npz"))     # adopted gate (16 weights)
r1_base = r1_dens = 0
r10_base = r10_dens = 0
for i in range(len(gt_idx)):
    qi = int(gt_idx[i])
    sl, ham = shortlist(qi)
    q = np.asarray(E[qi], dtype=np.float32)
    s0 = vr_base.gate_scores_with(q, sl, ham, g0["w"], float(g0["b"]))
    s1 = vr.gate_scores_with(q, sl, ham, w, b)
    if i < 3:
        print(f"  probe i={i} m0={sl[int(np.argmax(s0))]==gt[i,0]} m1={sl[int(np.argmax(s1))]==gt[i,0]} "
              f"s0fin={np.all(np.isfinite(s0))} s1fin={np.all(np.isfinite(s1))}", flush=True)
    f0 = sl[np.argsort(-s0)]; f1 = sl[np.argsort(-s1)]
    r1_base += (f0[0] == gt[i, 0]); r1_dens += (f1[0] == gt[i, 0])
    r10_base += (gt[i, 0] in set(f0[:10].tolist())); r10_dens += (gt[i, 0] in set(f1[:10].tolist()))
Q = len(gt_idx)
r1_base /= Q / 100; r1_dens /= Q / 100; r10_base /= Q / 100; r10_dens /= Q / 100
log(f"R@1  baseline {r1_base:.1f}%  vs  density {r1_dens:.1f}%  (delta {r1_dens - r1_base:+.1f}pp)")
log(f"R@10 baseline {r10_base:.1f}%  vs  density {r10_dens:.1f}%")

KEEP = r1_dens > r1_base + 0.5
if KEEP:
    np.savez(os.path.join(DIR, "gate.npz"), w=w, b=b)
    cfg_p = os.path.join(DIR, "config.json")
    cfg = json.load(open(cfg_p))
    cfg["density"] = True
    json.dump(cfg, open(cfg_p, "w"), indent=1)
    log(f"KEEP: density adopted ({r1_dens:.1f}%)")
else:
    log(f"REVERT: no gain ({r1_dens:.1f} vs {r1_base:.1f}); config untouched (no mid-run mutation)")
with open("data/vines/health.jsonl", "a") as f:
    f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "density_rung": True,
                        "profile": PROFILE, "baseline": round(r1_base, 2),
                        "density": round(r1_dens, 2), "kept": bool(KEEP)}) + "\n")
log("done")
