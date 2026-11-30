#!/usr/bin/env python3
"""PRISM V2 PRE-GATE — PART B: diverse-band fusion (the v2 door).

Question: at the FIXED 1024-bit budget, do three NON-semantic band sources
(lexical / structural / spectral), each 64 bits, add recall when fused with
768 semantic bits — versus the pure 1024-bit semantic baseline?

Pre-registered verdict:
  fused >= baseline + 2pp -> full Prism v2 build proceeds
  fused <  baseline + 2pp -> v2 MUSEUM, per-band evidence quoted

TRAINING QUARANTINE: all band transforms + per-band ITQ rotations are fit on the
arxiv1m TRAIN slice only; droplets never touched. Same-split style as Path D.
GT = cosine NN in the OLD embedding space (arxiv1m). Cold cache. Measurement only.

Usage: .venv/bin/python scripts/prism_v2_pregate_b.py
"""
import os
import re
import sqlite3
import sys
import time
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DB = os.path.join(ROOT, "data/papers_arxiv_1m.db")
PIDMAP = os.path.join(ROOT, "data/arxiv1m_pid_to_emb_idx.pkl")
EMB = os.path.join(ROOT, "data/paper_embeddings_arxiv_1m.npy")
MODEL = os.path.join(ROOT, "data/itq_model_1m_1024.npz")
SEED = 20260926
N_TRAIN, N_CORPUS, N_QUERY = 100_000, 20_000, 1000
FIT_SUB = 20_000          # train subset used to fit band transforms/rotations

TOKEN_RE = re.compile(r"[a-z0-9]+")


def featurize(texts, kind):
    """ texts: list of strings -> (n, 64) float32 band features. Deterministic;
    no corpus statistics used (any standardization is fit on TRAIN upstream)."""
    n = len(texts)
    F = np.zeros((n, 64), dtype=np.float32)
    if kind == "lexical":                       # hashed token 1+2-gram fingerprint
        for i, t in enumerate(texts):
            toks = TOKEN_RE.findall(t.lower())
            for a, b in zip(toks, toks[1:] + [""]):
                h1 = (zlib.crc32(a.encode()) % 64) if a else 0
                F[i, h1] += 1.0
                if b:
                    F[i, zlib.crc32((a + " " + b).encode()) % 64] += 1.0
    elif kind == "structural":                  # length/punct/casing/shape stats
        rows = []
        for t in texts:
            L = len(t)
            ntok = max(1, len(TOKEN_RE.findall(t)))
            s = [L, ntok, L / ntok,
                 t.count(","), t.count("."), t.count("("), t.count("="),
                 sum(c.isupper() for c in t) / max(1, L),
                 sum(c.isdigit() for c in t) / max(1, L),
                 len(set(TOKEN_RE.findall(t.lower()))) / ntok,
                 t.count("-"), t.count(":")]
            rows.append(s)
        S = np.array(rows, dtype=np.float32)
        return S                                              # standardized later
    elif kind == "spectral":                    # FFT magnitude of token-hash seq
        for i, t in enumerate(texts):
            seq = [1 + (zlib.crc32(w.encode()) % 63) for w in TOKEN_RE.findall(t.lower())[:256]]
            if not seq:
                continue
            sig = np.zeros(256, dtype=np.float32)
            sig[:len(seq)] = seq
            sig -= sig.mean()
            spec = np.abs(np.fft.rfft(sig))[:64]
            F[i] = np.log1p(spec)
    return F


def main():
    t0 = time.time()
    import pickle
    from prism import PrismBlockRotations

    rng = np.random.default_rng(SEED)
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    ids = [r[0] for r in db.execute("SELECT id FROM papers")]
    perm = rng.permutation(len(ids))
    split = {"train": perm[:N_TRAIN], "corpus": perm[N_TRAIN:N_TRAIN + N_CORPUS],
             "query": perm[N_TRAIN + N_CORPUS:N_TRAIN + N_CORPUS + N_QUERY]}

    def fetch(idxs):
        out = []
        CH = 10000
        for s in range(0, len(idxs), CH):
            chunk = [ids[i] for i in idxs[s:s + CH]]
            ph = ",".join("?" * len(chunk))
            for pid, t, a in db.execute(
                    f"SELECT id, title, abstract FROM papers WHERE id IN ({ph}) "
                    f"AND abstract IS NOT NULL AND LENGTH(abstract) > 50", chunk):
                out.append((pid, f"{(t or '').strip()}. {(a or '').strip()}"))
        return out

    tr = fetch(split["train"]); co = fetch(split["corpus"]); qu = fetch(split["query"])
    print(f"[B] split seed={SEED} train={len(tr)} corpus={len(co)} query={len(qu)} [{time.time()-t0:.0f}s]")

    pid2idx = pickle.load(open(PIDMAP, "rb"))
    E = np.load(EMB, mmap_mode="r")

    def emb(rows):
        return np.stack([np.asarray(E[pid2idx[p]], dtype=np.float32) for p, _ in rows])

    Eco, Equ = emb(co), emb(qu)
    # GT: cosine NN of each query in corpus (OLD space)
    Econ = Eco / np.linalg.norm(Eco, axis=1, keepdims=True)
    Equn = Equ / np.linalg.norm(Equ, axis=1, keepdims=True)
    gt = (Equn @ Econ.T).argmax(axis=1)

    # semantic codes: ITQ-1024 on corpus embeddings
    m = np.load(MODEL)
    mean = m["mean"].astype(np.float32)
    P = (m["W"].astype(np.float32) @ m["R"].astype(np.float32)).astype(np.float32)
    sem_all = np.packbits(((Eco - mean) @ P >= 0), axis=1)          # (co,128)
    sem_q_all = np.packbits(((Equ - mean) @ P >= 0), axis=1)

    def r1(hc, hq):
        Hc = np.ascontiguousarray(hc).view(np.uint64)
        Hq = np.ascontiguousarray(hq).view(np.uint64)
        hits = 0
        for i in range(len(Hq)):
            ham = np.bitwise_count(Hc ^ Hq[i]).sum(axis=1)
            hits += (int(np.argmin(ham)) == gt[i])
        return hits / len(Hq) * 100

    r1_1024 = r1(sem_all, sem_q_all)
    print(f"[B] baseline pure 1024-bit semantic R@1 = {r1_1024:.2f}%")

    # band features (fit transforms on TRAIN subset only)
    fit_rows = tr[:FIT_SUB]
    band_bits, band_feats = {}, {}
    for kind in ("lexical", "structural", "spectral"):
        Ftr = featurize([t for _, t in fit_rows], kind)
        mu, sd = Ftr.mean(axis=0), Ftr.std(axis=0) + 1e-6
        if kind == "structural":
            A = np.random.default_rng(SEED).standard_normal((64, Ftr.shape[1]))
            q, _ = np.linalg.qr(A)                      # Q (64, k), orthonormal cols
            proj = q.T.astype(np.float32)               # (k, 64)
        else:
            proj = None
        def xform(rows):
            F = featurize([t for _, t in rows], kind)
            F = (F - mu) / sd
            if proj is not None:
                F = F @ proj
            n = np.linalg.norm(F, axis=1, keepdims=True) + 1e-8
            return (F / n).astype(np.float32)
        Xtr = xform(fit_rows)
        rot = PrismBlockRotations(n_blocks=1, block_dim=64, iters=10,
                                  init="givens45", seed=SEED).fit(Xtr)
        bc = np.packbits((rot.transform(xform(co)) > 0), axis=1)
        bq = np.packbits((rot.transform(xform(qu)) > 0), axis=1)
        band_bits[kind] = (bc, bq)
        band_feats[kind] = xform(co)
        solo = r1(bc, bq)
        bal = np.unpackbits(bc, axis=1).mean()
        print(f"[B] band {kind:10s}: solo 64-bit R@1 = {solo:5.2f}%  bit_balance = {bal:.3f}")

    # fused: 768 semantic + 3x64 bands = 960 bits; control: first 960 semantic
    sem768 = sem_all[:, :96]                   # 768 bits = 96 bytes
    sem768_q = sem_q_all[:, :96]
    fused = np.concatenate([sem768] + [band_bits[k][0] for k in ("lexical", "structural", "spectral")], axis=1)
    fused_q = np.concatenate([sem768_q] + [band_bits[k][1] for k in ("lexical", "structural", "spectral")], axis=1)
    r1_960 = r1(sem_all[:, :120], sem_q_all[:, :120])
    r1_fused = r1(fused, fused_q)
    print(f"[B] control 960-bit semantic R@1 = {r1_960:.2f}%")
    print(f"[B] FUSED 960 (768 sem + 192 band) R@1 = {r1_fused:.2f}%  | delta vs 1024 baseline = {r1_fused - r1_1024:+.2f}pp")

    # inter-band correlation (Pearson on standardized corpus band features)
    kinds = ["lexical", "structural", "spectral"]
    M = np.stack([band_feats[k] for k in kinds])          # (3, co, 64)
    corr = np.corrcoef([M[i].ravel() for i in range(3)])
    print(f"[B] inter-band feature correlation (lexical/structural/spectral):")
    for i, k in enumerate(kinds):
        print(f"    {k:10s}: " + "  ".join(f"{corr[i, j]:+.3f}" for j in range(3)))

    # pre-registered verdict
    print(f"\n═══ PART B VERDICT ═══")
    if r1_fused >= r1_1024 + 2.0:
        print(f"FUSED >= baseline + 2pp ({r1_fused:.2f} >= {r1_1024 + 2:.2f}) -> full Prism v2 build PROCEEDS")
    else:
        print(f"FUSED < baseline + 2pp ({r1_fused:.2f} < {r1_1024 + 2:.2f}) -> v2 MUSEUM, honest label")
    print(f"[B] total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
