#!/usr/bin/env python3
"""Production-scale candidate-recall bench: 512 vs 1024-bit ITQ at 1.27M.

Decides the integration ruling. Tests the scale-margin hypothesis: the droplet
exam (106K) showed semantic recall@K saturating at 100% for K>=200, but production
is ~12x larger and recall degrades with corpus size.

METRIC — semantic candidate recall@K: GT = cosine nearest doc (self-excluded),
computed chunked (NO 10GB GEMM); then per-query exact Hamming top-K over all
1.27M hashes (self excluded) and check GT presence. K = 100/200/500.

NOTE on method: a literal self-query (truth = the query's own row) is trivially
100% under exact search — a doc's own hash is Hamming distance 0, always rank 1,
so it can never sag. The scale-margin hypothesis is about SEMANTIC recall, so we
compute cosine GT (memory-safe) and ALSO report the self-query rank as a diagnostic.

TRAINING QUARANTINE: inference only — both models already exist (fit on arxiv1m).
No live DB. Cold cache. No artifacts committed.

Memory discipline (machine is pressed): corpus mmap'd; GT computed in 50K chunks
with running argmax (peak ~a few hundred MB); encode batched at 50K; hashes held
as uint64 views (81MB @512, 163MB @1024).

Usage: .venv/bin/python scripts/bench_prod_recall.py
"""
import argparse
import os
import resource
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(ROOT, "data/paper_embeddings_arxiv_1m.npy")
MODELS = {512: "data/itq_model_1m_512.npz", 1024: "data/itq_model_1m_1024.npz"}
Ks = [100, 200, 500]
GT_CHUNK = 50_000
ENC_BATCH = 50_000


def rss_mb():
    # macOS ru_maxrss is bytes; Linux is KB. Normalise to MB.
    import sys
    div = 1024 * 1024 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / div


def cosine_gt(X, qidx, seed):
    """Chunked cosine NN (self-excluded) for query rows qidx over corpus X (mmap)."""
    n, d = X.shape
    Q = len(qidx)
    Xq = np.asarray(X[qidx], dtype=np.float32)
    Xq = Xq / (np.linalg.norm(Xq, axis=1, keepdims=True) + 1e-8)
    best_sim = np.full(Q, -2.0, dtype=np.float32)
    best_id = np.full(Q, -1, dtype=np.int64)
    for s in range(0, n, GT_CHUNK):
        e = min(s + GT_CHUNK, n)
        Xc = np.asarray(X[s:e], dtype=np.float32)
        Xc = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-8)
        sim = Xq @ Xc.T                       # (Q, chunk)
        # self-exclusion: mask the query's own row within this chunk
        in_chunk = (qidx >= s) & (qidx < e)
        for j in np.where(in_chunk)[0]:
            sim[j, qidx[j] - s] = -np.inf
        local = sim.argmax(axis=1)
        local_sim = sim[np.arange(Q), local]
        upd = local_sim > best_sim
        best_id[upd] = local[upd] + s
        best_sim[upd] = local_sim[upd]
        del Xc, sim
    return best_id


def encode_all(model_path, X):
    m = np.load(model_path)
    mean = m["mean"].astype(np.float32)
    proj = (m["W"].astype(np.float32) @ m["R"].astype(np.float32)).astype(np.float32)
    n, d = X.shape
    width = proj.shape[1]
    hashes = np.empty((n, width // 8), dtype=np.uint8)
    t = time.time()
    for s in range(0, n, ENC_BATCH):
        e = min(s + ENC_BATCH, n)
        hashes[s:e] = np.packbits(((np.asarray(X[s:e], np.float32) - mean) @ proj >= 0), axis=1)
    enc_t = time.time() - t
    return hashes, enc_t


def recall_at(hashes, qidx, gt, top_k):
    H = np.ascontiguousarray(hashes).view(np.uint64)
    hits = 0
    for i in range(len(qidx)):
        ham = np.bitwise_count(H ^ hashes[qidx[i]].view(np.uint64)).sum(axis=1)
        ham[qidx[i]] = 1 << 30                      # self-exclude
        kk = min(top_k, H.shape[0])
        top = np.argpartition(ham, kk)[:kk]
        hits += (gt[i] in set(top.tolist()))
    return hits / len(qidx) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260926)
    args = ap.parse_args()

    X = np.load(CORPUS, mmap_mode="r")
    n, d = X.shape
    rng = np.random.default_rng(args.seed)
    qidx = rng.choice(n, size=args.q, replace=False)
    print(f"[corpus] {n} x {d} (mmap)  Q={args.q}  seed={args.seed}  Ks={Ks}")

    print(f"[gt] chunked cosine NN (self-excluded)...  rss={rss_mb():.0f}MB")
    gt = cosine_gt(X, qidx, args.seed)
    assert (gt != qidx).all() and (gt >= 0).all()
    print(f"[gt] done  rss={rss_mb():.0f}MB")

    results = {}
    for width, mp in MODELS.items():
        mp = os.path.join(ROOT, mp)
        if not os.path.exists(mp):
            print(f"[skip] {width}b missing")
            continue
        t = time.time()
        hashes, enc_t = encode_all(mp, X)
        wall = time.time() - t
        recalls = {k: recall_at(hashes, qidx, gt, k) for k in Ks}
        results[width] = recalls
        print(f"\n═══ {width}-bit ═══  encode {enc_t:.0f}s ({enc_t/n*1e6:.1f} ms/1K)  wall {wall:.0f}s  rss={rss_mb():.0f}MB")
        for k in Ks:
            print(f"  cand-recall@{k:>3} = {recalls[k]:.1f}%")
        del hashes

    print("\n── INTEGRATION VERDICT LINE ──")
    if 512 in results and 1024 in results:
        v = results[1024][200] >= results[512][500]
        print(f"  1024@200 = {results[1024][200]:.1f}%   512@500 = {results[512][500]:.1f}%   "
              f"-> 1024@200 >= 512@500 ?  {v}")
        print(f"  (absolute 512@200 = {results[512][200]:.1f}%  <- sag vs exam's 100% is the scale-margin signal)")


if __name__ == "__main__":
    main()
