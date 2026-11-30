#!/usr/bin/env python3
"""Stage 1.4/1.5 — Path D exam verdict: new-embedding 1024-bit vs the 65.5% record.

Alignment basis (verified cosine 0.999): droplet_embeddings.npy (non-aligned) row i
== droplet_papers_106298.db rowid i+1 == droplets_metadata.jsonl line i, text format
'title. abstract'. droplet_embeddings_aligned.npy (the exam corpus) is the SAME papers,
SAME order, vector-aligned — so re-embedding text in jsonl/DB order reproduces the exam
row order, and qidx/gt stay consistent.

Steps (TRAINING QUARANTINE: droplets inference-only, never trained on):
1. Re-embed a 200K arxiv1m subset (papers_arxiv_1m.db text, new encoder) -> fit ITQ-1024.
2. Re-embed the 106K droplet exam corpus (droplets_metadata.jsonl text, new encoder, inference).
3. Recompute droplet GT in the NEW space (cosine NN, self-excluded) — per GATE ruling.
4. Encode droplets with new ITQ-1024; Hamming R@1/R@10 vs NEW GT and vs OLD GT (both reported).

Usage: HF_HUB_OFFLINE=1 .venv/bin/python scripts/stage14_pathd_verdict.py
"""
import json
import os
import sqlite3
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEW_MODEL = "/tmp/pathd_minilm"
EXAM = os.path.join(ROOT, "data/frozen_exam_droplet_20260926")
DROPLET_META = os.path.join(ROOT, "data/droplets_metadata.jsonl")
ARXIV_DB = os.path.join(ROOT, "data/papers_arxiv_1m.db")
N_BITS = 1024
N_ITQ_TRAIN = 200_000
SEED = 20260926
B = 65.5          # baseline of record (old-1024 vs old-GT)
ITERS = 50


def encode_texts(model, texts, batch=2048):
    out = np.empty((len(texts), 384), dtype=np.float32)
    for s in range(0, len(texts), batch):
        e = min(s + batch, len(texts))
        out[s:e] = model.encode(texts[s:e], batch_size=256, convert_to_numpy=True,
                                normalize_embeddings=True, show_progress_bar=False)
    return out


def fit_itq(X, n_bits, iters=ITERS, seed=42):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    mean = X.mean(axis=0).astype(np.float32)
    A = rng.standard_normal((d, n_bits)); U, _, Vt = np.linalg.svd(A, full_matrices=False)
    W = (U @ Vt).astype(np.float32)
    R0 = rng.standard_normal((n_bits, n_bits)).astype(np.float32)
    U, _, Vt = np.linalg.svd(R0); R = (U @ Vt).astype(np.float32)
    Xc = X - mean
    for _ in range(iters):
        V = (Xc @ W) @ R
        B = np.sign(V); B[B == 0] = 1
        U, _, Vt = np.linalg.svd((Xc @ W).T @ B)
        R = (U @ Vt).astype(np.float32)
    return mean, W, R


def hamming_r1r10(hashes, qidx, gt):
    H = np.ascontiguousarray(hashes).view(np.uint64)
    QH = hashes[qidx].view(np.uint64)
    r1 = r10 = 0
    for i in range(len(qidx)):
        ham = np.bitwise_count(H ^ QH[i]).sum(axis=1)
        ham[qidx[i]] = 1 << 30
        o = np.argpartition(ham, 10)[:10]; o = o[np.argsort(ham[o])]
        r1 += (o[0] == gt[i, 0]); r10 += np.any(o == gt[i])
    Q = len(qidx)
    return r1 / Q * 100, r10 / Q * 100


def main():
    t_start = time.time()
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(NEW_MODEL, device="mps")
    print(f"[1.4] new encoder loaded ({NEW_MODEL})  t={time.time()-t_start:.0f}s")

    # --- 1. ITQ-1024 (resume: load if already fit) ---
    itq_path = "/tmp/pathd_itq1024.npz"
    if os.path.exists(itq_path):
        z = np.load(itq_path); mean, W, R = z["mean"], z["W"], z["R"]
        print(f"[1.4] loaded saved ITQ-{N_BITS} from {itq_path} (resume)")
    else:
        rng = np.random.default_rng(SEED)
        db = sqlite3.connect(f"file:{ARXIV_DB}?mode=ro", uri=True)
        ids = [r[0] for r in db.execute("SELECT id FROM papers")]
        sub_ids = rng.choice(ids, size=N_ITQ_TRAIN, replace=False).tolist()
        texts = []
        CH = 10000
        for s in range(0, len(sub_ids), CH):
            chunk = sub_ids[s:s + CH]
            ph = ",".join("?" * len(chunk))
            for t_, a in db.execute(f"SELECT title, abstract FROM papers WHERE id IN ({ph}) "
                                    f"AND abstract IS NOT NULL AND LENGTH(abstract) > 50", chunk):
                if t_ and len(t_) > 3:
                    texts.append(f"{t_.strip()}. {a.strip()}")
        db.close()
        print(f"[1.4] arxiv1m ITQ-fit subset: {len(texts)} docs; re-embedding on MPS...")
        t = time.time(); Xa = encode_texts(model, texts); print(f"[1.4] arxiv re-embed {Xa.shape} in {time.time()-t:.0f}s")
        del texts
        t = time.time(); mean, W, R = fit_itq(Xa, N_BITS); print(f"[1.4] ITQ-{N_BITS} fit in {time.time()-t:.0f}s")
        del Xa
        np.savez(itq_path, mean=mean, W=W, R=R)

    # --- 2. droplet exam re-embed (resume: load if already encoded), jsonl line i == exam row i ---
    drop_path = "/tmp/pathd_droplet_new.npy"
    if os.path.exists(drop_path):
        Xd = np.load(drop_path)
        print(f"[1.4] loaded saved droplet new embeddings {Xd.shape} (resume)")
    else:
        print("[1.4] re-embedding droplet exam corpus (106K, inference)...")
        dtexts = []
        with open(DROPLET_META) as f:
            for line in f:
                r = json.loads(line)
                t_ = (r.get("title") or "").strip()
                a = (r.get("abstract") or "").strip()
                dtexts.append(f"{t_}. {a}" if t_ else a)
        assert len(dtexts) == 106298, len(dtexts)
        t = time.time(); Xd = encode_texts(model, dtexts); print(f"[1.4] droplet re-embed {Xd.shape} in {time.time()-t:.0f}s")
        del dtexts
        np.save(drop_path, Xd)

    # --- 3. droplet GT in NEW space (cosine NN, self-excluded) for exam qidx ---
    qidx = np.load(os.path.join(EXAM, "qidx.npy"))
    gt_old = np.load(os.path.join(EXAM, "gt_top10_ids.npy"))
    Qn = Xd / (np.linalg.norm(Xd, axis=1, keepdims=True) + 1e-8)
    Q = Qn[qidx]
    sim = Q @ Qn.T
    sim[np.arange(len(qidx)), qidx] = -np.inf
    gt_new = np.argsort(-sim, axis=1)[:, :10].astype(np.int64)
    print(f"[1.4] droplet GT recomputed in NEW space for Q={len(qidx)}")

    # --- 4. hash droplets with new ITQ-1024; Hamming R@1/R@10 vs NEW and OLD GT ---
    proj = (W @ R).astype(np.float32)
    hashes = np.packbits(((Xd - mean) @ proj >= 0), axis=1)
    r1_new, r10_new = hamming_r1r10(hashes, qidx, gt_new)
    r1_old, r10_old = hamming_r1r10(hashes, qidx, gt_old)
    del Xd, hashes, Qn

    print(f"\n{'':30s}{'R@1':>8s}{'R@10':>8s}")
    print(f"{'vs NEW GT (fair, per ruling)':30s}{r1_new:>7.1f}%{r10_new:>7.1f}%")
    print(f"{'vs OLD GT (frozen exam ids)':30s}{r1_old:>7.1f}%{r10_old:>7.1f}%")
    print(f"\nBASELINE OF RECORD (old-1024 vs old-GT): R@1 {B}%")
    print(f"delta vs NEW GT = {r1_new - B:+.1f}pp   |   gates: >=69 confirm / +1..3.5 refine / <=+1 museum")
    print(f"[1.4] total {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
