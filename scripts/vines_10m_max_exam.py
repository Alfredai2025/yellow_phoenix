#!/usr/bin/env python3
"""5.65M MAX EXAM — assemble the max profile on the new corpus, refit the gate
through the production _features path, and judge on a fresh 1000-query yardstick.

Steps:
  1. symlink data/vines_10m codes into data/vines_10m_max/ (VineReranker layout)
  2. own-space gt: 1000 queries (seed 31337), chunked cosine top-10 over 5.65M
  3. gate refit: 15k training queries, teacher = float oracle in 512-brute shortlist
  4. exam: R@1 / R@10 / cand@200 on the yardstick; saves gate + eval_result.json
Curves follow the 1.27M champion (adopted); density follows the rung verdict.
"""
import os, sys, json, time
import numpy as np

ROOT = "/Users/mac/yellow_phoenix"
sys.path.insert(0, ROOT)
os.chdir(ROOT)
K = 200
SRC = "data/vines_10m"
DIR = "data/vines_10m_max"
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.0f}s]", *a, flush=True)

cfg10 = json.load(open(os.path.join(SRC, "config.json")))
N = cfg10["n_docs"]
log(f"corpus N = {N:,}")

# 1 ---- assemble profile dir ----
os.makedirs(DIR, exist_ok=True)
LINKS = {"prod_opq.bin": "opq64.bin", "prod_pq.bin": "pq64.bin", "prod_lad.bin": "lad96.bin",
         "prod_f16.bin": "f16.bin", "prod_hash1024.bin": "hash1024.bin"}
for dst, src in LINKS.items():
    p = os.path.join(DIR, dst)
    if os.path.lexists(p):
        os.remove(p)
    # DIR is data/vines_10m_max; target resolves relative to the LINK's dir
    os.symlink(os.path.join("..", "vines_10m", src), p)
if not os.path.exists(os.path.join(DIR, "vines_fit.npz")):
    os.symlink(os.path.join("..", "vines_10m", "vines_fit.npz"), os.path.join(DIR, "vines_fit.npz"))

dens_127 = json.load(open("data/vines_max/config.json")).get("density", False)
profile_cfg = {"K": K, "seed": 31337, "n_docs": int(N),
               "features": ["ham", "ham_r", "ham1k", "ham1k_r", "opq_z", "opq_r",
                            "pq_z", "pq_r", "lad_z", "lad_r", "f16_z", "f16_r", "dense"],
               "vines": {"opq": 64, "pq": 64, "lad": 96, "f16": 16},
               "hash1024": True, "profile": "max", "curves": True, "density": bool(dens_127)}
json.dump(profile_cfg, open(os.path.join(DIR, "config.json"), "w"), indent=1)
NFeat = len(profile_cfg["features"]) + 5 + (5 if dens_127 else 0)
np.savez(os.path.join(DIR, "gate.npz"), w=np.zeros(NFeat), b=0.0)  # placeholder for init
log(f"profile assembled; n_features = {NFeat} (density={'ON' if dens_127 else 'off'})")

from yp_vines import VineReranker
import yp_vines
yp_vines._PROFILE_DIRS["max10m"] = os.path.join(ROOT, DIR)
vr = VineReranker(profile="max10m", mode="ram")
assert vr.N == N and vr.curves and vr.density == dens_127

# 2 ---- corpus arrays ----
E = np.memmap(os.path.join(SRC, "embeddings.bin"), dtype=np.float32, mode="r", shape=(N, 384))
norms = np.empty(N, np.float32)
for i in range(0, N, 500_000):
    norms[i:i+500_000] = np.linalg.norm(E[i:i+500_000], axis=1) + 1e-8
log("norms ready")

# hashes: brute-force 512 shortlist needs all hashes in RAM (N x 64B = 362MB)
raw = np.fromfile("data/index_10m_hashes.bin", dtype=np.uint8, offset=14)
assert raw.size == N * 72, (raw.size, N * 72)
H512 = raw.reshape(N, 72)[:, 8:].copy().view(np.uint64)   # positional order == vine codes
del raw

def shortlist(qi, Kk=K):
    ham = np.bitwise_count(H512 ^ H512[qi]).sum(axis=1)
    ham[qi] = 1 << 30
    sl = np.argpartition(ham, Kk)[:Kk]
    return sl[np.argsort(ham[sl])], ham[sl]

# 3 ---- own-space gt (1000q, chunked top-10) ----
rng_eval = np.random.default_rng(31337)
eval_q = rng_eval.choice(N, 1000, replace=False)
np.save(os.path.join(DIR, "eval_qidx.npy"), eval_q)
gt = np.empty((1000, 10), np.int64)
qn = np.linalg.norm(E[eval_q], axis=1) + 1e-8
topv = np.full((1000, 10), -2.0, np.float32); topi = np.zeros((1000, 10), np.int64)
for i in range(0, N, 500_000):
    Ec = E[i:i+500_000]
    sim = (Ec @ E[eval_q].T).T / (norms[i:i+500_000][None, :] * qn[:, None])
    self_mask = (eval_q >= i) & (eval_q < i + 500_000)
    sim[np.arange(1000)[self_mask], eval_q[self_mask] - i] = -np.inf
    # merge chunk top-10 into running top-10
    part = np.argpartition(-sim, 10, axis=1)[:, :10]
    pv = np.take_along_axis(sim, part, 1); pi = part + i
    merged_v = np.concatenate([topv, pv], 1); merged_i = np.concatenate([topi, pi], 1)
    sel = np.argpartition(-merged_v, 10, axis=1)[:, :10]
    topv = np.take_along_axis(merged_v, sel, 1); topi = np.take_along_axis(merged_i, sel, 1)
    if (i // 500_000) % 4 == 0:
        log(f"gt chunk {i:,}/{N:,}")
gt = topi
# yardstick fix (2026-10-02): the chunked top-10 above is a correct SET but
# never sorted — argpartition leaves gt[0] as an ARBITRARY top-10 member
# (measured: only 20% == true E-argmax), capping measured R@1 at ~20%.
# Sort descending so gt[0] is the true nearest neighbor.
_ord = np.argsort(-topv, axis=1)
gt = np.take_along_axis(topi, _ord, 1)
np.save(os.path.join(DIR, "eval_qidx_gt.npy"), gt)
log("gt ready")

# 4 ---- gate refit: 15k pairs through production _features ----
rng = np.random.default_rng(7)
excl = set(eval_q.tolist())
cand_q = np.array([i for i in rng.choice(N, 60_000, replace=False) if i not in excl])[:15000]
Feats, Labs = [], []
t = time.time()
for j, qi in enumerate(cand_q):
    qi = int(qi)
    sl, ham = shortlist(qi)
    qe = np.asarray(E[qi], dtype=np.float32)
    sim_sl = (E[sl] @ qe) / (norms[sl] * (np.linalg.norm(qe) + 1e-8))
    best = int(np.argmax(sim_sl))
    Feats.append(vr._features(qe, sl, ham))
    Labs.append((np.arange(K) == best).astype(np.float32))
    if j and j % 3000 == 0:
        log(f"train pairs {j}/15000 ({(time.time()-t)/j:.2f}s/q)")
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
np.savez(os.path.join(DIR, "gate.npz"), w=w, b=b)

# 5 ---- exam (strict + cluster-aware, corpus-labelled; tie_aware_scoring.md) ----
CLU = None
_sc = os.path.join(SRC, "cluster_ids_bdc.u32")
if os.path.exists(_sc):
    CLU = np.fromfile(_sc, dtype=np.uint32)
    assert CLU.shape[0] == N
label = json.load(open("data/corpus_version.json"))["label"]
sidecar = os.path.basename(_sc) if CLU is not None else None
if CLU is not None:
    log(f"sidecar {sidecar}: {int(CLU.max())+1:,} clusters | corpus {label}")
r1 = r3 = r10 = cand = 0
r1_c = r3_c = r10_c = 0
for i in range(1000):
    qi = int(eval_q[i])
    sl, ham = shortlist(qi)
    cand += (gt[i, 0] in set(sl.tolist()))
    qe = np.asarray(E[qi], dtype=np.float32)
    s = vr.gate_scores_with(qe, sl, ham, w, b)
    full = sl[np.argsort(-s)]
    r1 += (full[0] == gt[i, 0])
    r3 += (gt[i, 0] in set(full[:3].tolist()))
    r10 += (gt[i, 0] in set(full[:10].tolist()))
    if CLU is not None:
        r1_c += (CLU[full[0]] == CLU[gt[i, 0]])
        r3_c += ((CLU[full[:3]] == CLU[gt[i, 0]]).any())
        r10_c += ((CLU[full[:10]] == CLU[gt[i, 0]]).any())
    if i < 3:
        print(f"  probe i={i} match={full[0]==gt[i,0]} sfinite={np.all(np.isfinite(s))}", flush=True)
log("=" * 70)
log(f"5.65M MAX EXAM (own-space, Q=1000, density={'ON' if dens_127 else 'off'}):")
log(f"  R@1  strict {r1/10:5.1f}%  cluster-aware {r1_c/10:5.1f}%")
log(f"  R@3  strict {r3/10:5.1f}%  cluster-aware {r3_c/10:5.1f}%")
log(f"  R@10 strict {r10/10:5.1f}%  cluster-aware {r10_c/10:5.1f}%")
log(f"  cand@{K} {cand/10:5.1f}%")
res = {"profile": "max10m", "n_docs": int(N), "curves": True, "density": bool(dens_127),
       "Q": 1000, "r1": r1 / 10, "r3": r3 / 10, "r10": r10 / 10, "cand": cand / 10,
       "r1_cluster": r1_c / 10, "r3_cluster": r3_c / 10, "r10_cluster": r10_c / 10,
       "cluster_sidecar": sidecar, "corpus_version": label}
json.dump(res, open(os.path.join(DIR, "eval_result.json"), "w"), indent=1)
with open("data/vines/health.jsonl", "a") as f:
    f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "exam_5_65m": True,
                        "corpus_version": label, "cluster_sidecar": sidecar,
                        "r1": r1 / 10, "r3": r3 / 10, "r10": r10 / 10, "cand": cand / 10,
                        "r1_cluster": r1_c / 10, "r3_cluster": r3_c / 10,
                        "r10_cluster": r10_c / 10}) + "\n")
log("done")
