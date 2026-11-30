#!/usr/bin/env python3
"""Hash-only gate refit for on-device use (2026-10-02).

The exam gate's 18 features include 8 that need float embeddings/codebooks —
impossible on devices. This refit trains a gate on features computable purely
from fold-512 hamming distances (9 features), matching the exam's training
protocol (15k queries, K=200 shortlist, weighted logistic, 300 iters).

Feature spec (ORDER MATTERS — Swift mirrors this):
  0 ham       = h/512
  1 ham_r     = rank(h)/K
  2 dense     = mean(h <= min+8)
  3 rho_ham   = 1 - 2h/512
  4 logit_ham = log((K-r+0.5)/(r+0.5)), r = rank clipped
  5 gap       = (h_worst - h_best)/512
  6 dense16   = mean(h <= min+16)
  7 dense32   = mean(h <= min+32)
  8 lonely    = rho_ham * (1 - dense)
"""
import json, sys, time
import numpy as np

sys.path.insert(0, "/Users/mac/yellow_phoenix")
import os
os.chdir("/Users/mac/yellow_phoenix")

N = 5_660_333
K = 200
t0 = time.time()

Hf = np.memmap("data/index_10m_hashes.bin_hashes.npy", dtype=np.uint64, mode="r", shape=(N, 8))
E = np.memmap("data/vines_10m/embeddings.bin", dtype=np.float32, mode="r", shape=(N, 384))
norms = np.linalg.norm(E, axis=1) + 1e-8
eval_q = set(np.load("data/vines_10m_max/eval_qidx.npy").tolist())

rng = np.random.default_rng(7)
cand_q = [i for i in rng.choice(N, 60_000, replace=False) if i not in eval_q][:15000]
print(f"train queries: {len(cand_q)} ({time.time()-t0:.0f}s)", flush=True)

def feats(h):
    h = np.asarray(h, dtype=np.float64)
    r = np.argsort(np.argsort(h)) / K
    d8 = (h <= h.min() + 8).mean()
    rho = 1.0 - 2.0 * h / 512.0
    rc = np.clip(r * K + 0.5, 0.5, K - 0.5)
    return np.stack([h / 512.0, r, np.full(K, d8), rho,
                     np.log((K - rc + 0.5) / rc), np.full(K, (h.max() - h.min()) / 512.0),
                     np.full(K, (h <= h.min() + 16).mean()), np.full(K, (h <= h.min() + 32).mean()),
                     rho * (1.0 - d8)], axis=1)

Feats, Labs = [], []
for j, qi in enumerate(cand_q):
    ham = np.bitwise_count(Hf ^ Hf[qi]).sum(axis=1)
    ham[qi] = 1 << 30
    sl = np.argpartition(ham, K)[:K]
    sl = sl[np.argsort(ham[sl])]
    h = ham[sl]
    qe = np.asarray(E[qi])
    sim = (np.asarray(E[sl]) @ qe) / (norms[sl] * (np.linalg.norm(qe) + 1e-8))
    best = int(np.argmax(sim))
    Feats.append(feats(h))
    Labs.append((np.arange(K) == best).astype(np.float64))
    if j and j % 3000 == 0:
        print(f"  {j}/15000 ({(time.time()-t0)/j:.2f}s/q)", flush=True)

F = np.concatenate(Feats); Lb = np.concatenate(Labs)
print(f"matrix {F.shape} in {time.time()-t0:.0f}s", flush=True)

w = np.zeros(F.shape[1]); b = 0.0
pos_w = (len(Lb) - Lb.sum()) / max(Lb.sum(), 1)
sw = np.where(Lb == 1, pos_w, 1.0)
Fd = F.astype(np.float64)
for it in range(300):
    z = Fd @ w + b
    p = 1 / (1 + np.exp(-z))
    w -= 0.5 * ((Fd.T @ ((p - Lb) * sw)) / len(Lb) + 1e-4 * w)
    b -= 0.5 * ((p - Lb) * sw).mean()
print("gate:", np.round(w, 4), "bias", round(float(b), 4), flush=True)

# ---- validate on the 1000-query yardstick (fold brute shortlist, like devices approximate)
eval_idx = np.load("data/vines_10m_max/eval_qidx.npy")
gt = np.load("data/vines_10m_max/eval_qidx_gt.npy")
r1 = r10 = r1c = 0
CLU = np.fromfile("data/vines_10m/cluster_ids_bdc.u32", dtype=np.uint32)
ties = 0
for i in range(1000):
    qi = int(eval_idx[i]); g = int(gt[i, 0])
    ham = np.bitwise_count(Hf ^ Hf[qi]).sum(axis=1); ham[qi] = 1 << 30
    sl = np.argpartition(ham, K)[:K]
    h = ham[sl]
    s = feats(h) @ w + b
    top = sl[np.argsort(-s)]
    r1 += (top[0] == g)
    r10 += (g in set(top[:10].tolist()))
    r1c += (CLU[top[0]] == CLU[g])
    if top[0] != g:
        gt_sim = float((E[g] @ E[qi]) / (norms[g] * norms[qi]))
        t_sim = float((E[top[0]] @ E[qi]) / (norms[top[0]] * norms[qi]))
        if abs(gt_sim - t_sim) < 1e-5: ties += 1
print(f"\nVALIDATION (fold brute-200 + hash-gate, 1000q):")
print(f"  R@1 strict {r1/10:.1f}%  cluster-aware {r1c/10:.1f}%  R@10 {r10/10:.1f}%")
print(f"  R@1 misses that are exact ties: {ties}")
np.savez("data/vines_10m/gate_hashonly_itq.npz", w=w, b=b,
         spec=json.dumps(["ham","ham_r","dense","rho_ham","logit_ham","gap","dense16","dense32","lonely"]))
print(f"saved gate_hashonly_itq.npz ({time.time()-t0:.0f}s total)")
