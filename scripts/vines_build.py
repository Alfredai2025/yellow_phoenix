#!/usr/bin/env python3
"""VINES BUILD — production vine codes + linear gate at 1.27M scale.

Fits the champion feature set on the production embedding basis
(paper_embeddings_arxiv_1m.npy, row-aligned with live itq_hashes_1m_arxiv.npy):
  vines: OPQ64 | plain PQ64 | int8-ladder-96 | f16-micro-ladder-16
  extra: 1024-bit hashes (dual-hash gate feature)
  gate:  13-weight linear, teacher = float oracle within 512 shortlist
Saves everything under data/vines/.
"""
import os, json, time
import numpy as np
import faiss

ROOT = "/Users/mac/yellow_phoenix"
OUT = os.path.join(ROOT, "data/vines")
os.makedirs(OUT, exist_ok=True)
K = 200
N_TRAIN_Q = 15_000
SEED = 31337          # eval set seed (vines_eval.py uses same)
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.0f}s]", *a, flush=True)

E = np.asarray(np.load(os.path.join(ROOT, "data/paper_embeddings_arxiv_1m.npy"), mmap_mode="r"), dtype=np.float32)
N = len(E)
log(f"production embeddings {E.shape}")

# eval query set (shared seed with eval script; excluded from gate training)
rng_eval = np.random.default_rng(SEED)
eval_q = rng_eval.choice(N, 1000, replace=False)
np.save(os.path.join(OUT, "eval_qidx.npy"), eval_q)

hashes512 = np.load(os.path.join(ROOT, "data/itq_hashes_1m_arxiv.npy"), mmap_mode="r")
H512 = np.ascontiguousarray(np.asarray(hashes512)).view(np.uint64)

def shortlist(qi, K=K):
    ham = np.bitwise_count(H512 ^ H512[qi]).sum(axis=1)
    ham[qi] = 1 << 30
    top = np.argpartition(ham, K)[:K]
    top = top[np.argsort(ham[top])]
    return top, ham[top]

log("fitting vines on production basis")
rot = faiss.OPQMatrix(384, 32); rot.train(np.ascontiguousarray(E))
rotA = faiss.vector_to_array(rot.A).reshape(384, 384).astype(np.float32)
rotb = faiss.vector_to_array(rot.b).astype(np.float32) if rot.b.size() else np.zeros(384, dtype=np.float32)
Y = rot.apply_py(np.ascontiguousarray(E)).astype(np.float32)
o64 = faiss.ProductQuantizer(384, 64, 8); o64.train(np.ascontiguousarray(Y))
oc = o64.compute_codes(np.ascontiguousarray(Y))
p64 = faiss.ProductQuantizer(384, 64, 8); p64.train(np.ascontiguousarray(E))
pc = p64.compute_codes(np.ascontiguousarray(E))
Ec = E - E.mean(0)
U, S, Vt = np.linalg.svd(Ec[:60_000], full_matrices=False)
P96 = Vt[:96].T.astype(np.float32); lp = Ec @ P96
lscale = lp.std(0, keepdims=True) + 1e-6
lz = np.clip(np.round(lp / lscale), -3, 3).astype(np.int8)
P16 = Vt[:16].T.astype(np.float32)
f16 = (Ec @ P16).astype(np.float16)
log("vines fit; encoding 1.27M docs")
m1024 = np.load(os.path.join(ROOT, "data/itq_model_1m_1024.npz"))
proj1024 = (m1024["W"].astype(np.float32) @ m1024["R"].astype(np.float32))
H1024 = np.packbits(((E - m1024["mean"].astype(np.float32)) @ proj1024 >= 0), axis=1)
H1024u = np.ascontiguousarray(H1024).view(np.uint64)
log("1024-bit hashes computed")

oc.astype(np.uint8).tofile(os.path.join(OUT, "prod_opq64.bin"))
pc.astype(np.uint8).tofile(os.path.join(OUT, "prod_pq64.bin"))
lz.tofile(os.path.join(OUT, "prod_lad96.bin"))
f16.tofile(os.path.join(OUT, "prod_f16.bin"))
H1024.tofile(os.path.join(OUT, "prod_hash1024.bin"))
np.savez(os.path.join(OUT, "vines_fit.npz"),
         P96=P96, lscale=lscale.astype(np.float32), P16=P16, mean=E.mean(0).astype(np.float32),
         opq_centroids=faiss.vector_to_array(o64.centroids), pq_centroids=faiss.vector_to_array(p64.centroids),
         rotA=rotA, rotb=rotb)
log("codes saved:", {f: os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT) if f.endswith('.bin')})

oC = faiss.vector_to_array(o64.centroids).reshape(64, 256, 6)
pC = faiss.vector_to_array(p64.centroids).reshape(64, 256, 6)
En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)

def dists(qi, sl, ham):
    q_rot = (E[qi] @ rotA.T + rotb).astype(np.float32).reshape(64, 6)
    olut = ((q_rot[:, None, :] - oC) ** 2).sum(-1)
    do = olut[np.arange(64)[:, None], oc[sl].T].sum(0)
    qv2 = E[qi].reshape(64, 6)
    plut = ((qv2[:, None, :] - pC) ** 2).sum(-1)
    dp = plut[np.arange(64)[:, None], pc[sl].T].sum(0)
    dl = ((lz[qi].astype(np.float32)[None, :] - lz[sl].astype(np.float32)) ** 2).sum(1)
    df = ((f16[qi].astype(np.float32)[None, :] - f16[sl].astype(np.float32)) ** 2).sum(1)
    return do, dp, dl, df

def feats_of(qi, sl, ham):
    do, dp, dl, df = dists(int(qi), sl, ham)
    h = ham.astype(np.float64)
    ham1024 = np.bitwise_count(H1024u ^ H1024u[qi]).sum(axis=1)[sl]
    cols = [h / 512.0, np.argsort(np.argsort(h)) / K, ham1024 / 1024.0, np.argsort(np.argsort(ham1024)) / K]
    for d in (do, dp, dl, df):
        dz = (d - d.mean()) / (d.std() + 1e-9)
        cols += [dz, np.argsort(np.argsort(d)) / K]
    dense = (h <= h.min() + 8).astype(np.float64).mean()
    cols.append(np.full(K, dense))
    return np.stack(cols, axis=1)

log(f"gate training pairs ({N_TRAIN_Q} queries, eval excluded)")
rng = np.random.default_rng(7)
excl = set(eval_q.tolist())
cand_q = np.array([i for i in rng.choice(N, 60_000, replace=False) if i not in excl])[:N_TRAIN_Q]
Feats, Labs = [], []
t = time.time()
for j, qi in enumerate(cand_q):
    sl, ham = shortlist(int(qi))
    best = int(np.argmax(En[sl] @ En[qi]))
    Feats.append(feats_of(int(qi), sl, ham))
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
log("gate:", np.round(w, 3), "bias", round(float(b), 3))
np.savez(os.path.join(OUT, "gate.npz"), w=w, b=b)
json.dump({"K": K, "n_train": N_TRAIN_Q, "seed": SEED, "n_docs": int(N)},
          open(os.path.join(OUT, "config.json"), "w"), indent=1)
log("VINES BUILD COMPLETE ->", OUT)
