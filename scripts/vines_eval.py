#!/usr/bin/env python3
"""VINES EVAL — production-scale verdict at 1.27M.

Own-space yardstick (production basis): 1000 sampled queries (shared seed with
vines_build), gt = float cosine top-10 over all 1.27M docs, self-excluded.
Arms: 512 hash-only vs +vines gate. Reports R@1/R@10, candidate recall, and
per-phase latency (hash scan is brute-force here; production swaps in BinaryHNSW
at 185us — the vine phase cost is what this measures for wiring)."""
import os, json, time
import numpy as np

ROOT = "/Users/mac/yellow_phoenix"
V = os.path.join(ROOT, "data/vines")
K = 200
SEED = 31337
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.0f}s]", *a, flush=True)

E = np.asarray(np.load(os.path.join(ROOT, "data/paper_embeddings_arxiv_1m.npy"), mmap_mode="r"), dtype=np.float32)
N = len(E)
En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
qidx = np.load(os.path.join(V, "eval_qidx.npy"))
gt = np.load(os.path.join(V, "eval_qidx_gt.npy")) if os.path.exists(os.path.join(V, "eval_qidx_gt.npy")) else None
Q = len(qidx)

log("computing own-space gt (float top-10 over 1.27M)")
if gt is None:
    gt = np.empty((Q, 10), dtype=np.int64)
    sim = En[qidx] @ En.T
    sim[np.arange(Q), qidx] = -np.inf
    gt = np.argsort(-sim, axis=1)[:, :10].astype(np.int64)
    np.save(os.path.join(V, "eval_qidx_gt.npy"), gt)
log("gt ready")

H512 = np.ascontiguousarray(np.load(os.path.join(ROOT, "data/itq_hashes_1m_arxiv.npy"), mmap_mode="r")).view(np.uint64)
oc = np.fromfile(os.path.join(V, "prod_opq64.bin"), dtype=np.uint8).reshape(N, 64)
pc = np.fromfile(os.path.join(V, "prod_pq64.bin"), dtype=np.uint8).reshape(N, 64)
lz = np.fromfile(os.path.join(V, "prod_lad96.bin"), dtype=np.int8).reshape(N, 96)
f16 = np.fromfile(os.path.join(V, "prod_f16.bin"), dtype=np.float16).reshape(N, 16)
H1024 = np.ascontiguousarray(np.fromfile(os.path.join(V, "prod_hash1024.bin"), dtype=np.uint8).reshape(N, 128)).view(np.uint64)
z = np.load(os.path.join(V, "vines_fit.npz"))
gate = np.load(os.path.join(V, "gate.npz"))
w, b = gate["w"].astype(np.float64), float(gate["b"])
oC = z["opq_centroids"].reshape(64, 256, 6)
pC = z["pq_centroids"].reshape(64, 256, 6)

def shortlist(qi, K=K):
    ham = np.bitwise_count(H512 ^ H512[qi]).sum(axis=1)
    ham[qi] = 1 << 30
    top = np.argpartition(ham, K)[:K]
    top = top[np.argsort(ham[top])]
    return top, ham[top]

def feats_of(qi, sl, ham):
    qv = (E[qi] @ z["rotA"].T + z["rotb"]).astype(np.float32).reshape(64, 6)
    olut = ((qv[:, None, :] - oC) ** 2).sum(-1)
    do = olut[np.arange(64)[:, None], oc[sl].T].sum(0)
    qv2 = E[qi].reshape(64, 6)
    plut = ((qv2[:, None, :] - pC) ** 2).sum(-1)
    dp = plut[np.arange(64)[:, None], pc[sl].T].sum(0)
    dl = ((lz[qi].astype(np.float32)[None, :] - lz[sl].astype(np.float32)) ** 2).sum(1)
    df = ((f16[qi].astype(np.float32)[None, :] - f16[sl].astype(np.float32)) ** 2).sum(1)
    h = ham.astype(np.float64)
    ham1024 = np.bitwise_count(H1024 ^ H1024[qi]).sum(axis=1)[sl]
    cols = [h / 512.0, np.argsort(np.argsort(h)) / K, ham1024 / 1024.0, np.argsort(np.argsort(ham1024)) / K]
    for d in (do, dp, dl, df):
        dz = (d - d.mean()) / (d.std() + 1e-9)
        cols += [dz, np.argsort(np.argsort(d)) / K]
    dense = (h <= h.min() + 8).astype(np.float64).mean()
    cols.append(np.full(K, dense))
    return np.stack(cols, axis=1)

log("evaluating arms")
rA = {"r1": 0, "r10": 0, "cand": 0}; rV = {"r1": 0, "r10": 0}
t_h = t_v = 0.0
for i in range(Q):
    qi = int(qidx[i])
    t1 = time.time()
    sl, ham = shortlist(qi)
    t_h += time.time() - t1
    rA["r1"] += (sl[0] == gt[i, 0]); rA["r10"] += (gt[i, 0] in set(sl[:10].tolist()))
    rA["cand"] += (gt[i, 0] in set(sl.tolist()))
    t1 = time.time()
    f = feats_of(qi, sl, ham)
    s = f @ w + b
    t_v += time.time() - t1
    full = sl[np.argsort(-s)]
    rV["r1"] += (full[0] == gt[i, 0]); rV["r10"] += (gt[i, 0] in set(full[:10].tolist()))

log("=" * 70)
log(f"PRODUCTION 1.27M, own-space yardstick (Q={Q})")
log(f"512 hash-only:   R@1 {rA['r1']/Q*100:5.1f}%  R@10 {rA['r10']/Q*100:5.1f}%  cand@{K} {rA['cand']/Q*100:5.1f}%")
log(f"+ vines gate:    R@1 {rV['r1']/Q*100:5.1f}%  R@10 {rV['r10']/Q*100:5.1f}%")
log(f"latency: hash scan {t_h/Q*1000:.2f} ms/q (brute force; HNSW prod = 0.185 ms) | vine phase {t_v/Q*1000:.2f} ms/q")
json.dump({"hash_only": {k: v / Q * 100 for k, v in rA.items()},
           "vines": {k: v / Q * 100 for k, v in rV.items()},
           "ms_hash_bruteforce": t_h / Q * 1000, "ms_vine_phase": t_v / Q * 1000},
          open(os.path.join(V, "eval_result.json"), "w"), indent=1)
log("saved data/vines/eval_result.json")
