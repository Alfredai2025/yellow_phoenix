#!/usr/bin/env python3
"""PRISM V2 PRE-GATE — PART A: near-tie spectral analysis (the learned-
binarization door). Measurement only. No training, no builds, no exam verdicts.

Question: when the 1024-bit ITQ code misses R@1 but hits R@10 (near-ties — the
wall made visible), does the true-NN vs false-argmax separation live in
LOW-variance directions that a variance-aware bit allocation could rescue?
- Concentrated in low-variance directions -> the door is REAL (learned
  binarization could help) -> report and HOLD for a separate pilot ruling.
- Isotropic -> no bit-allocation scheme can help -> door CLOSED forever.

Quarantine: inference only on the frozen exam + existing models; PCA computed on
the exam corpus itself. Cold cache.

Usage: .venv/bin/python scripts/prism_v2_pregate_a.py
"""
import os
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAM = os.path.join(ROOT, "data/frozen_exam_droplet_20260926")
DROPLET = os.path.join(ROOT, "data/droplet_embeddings_aligned.npy")
MODEL = os.path.join(ROOT, "data/itq_model_1m_1024.npz")


def main():
    t0 = time.time()
    qidx = np.load(os.path.join(EXAM, "qidx.npy"))
    gt = np.load(os.path.join(EXAM, "gt_top10_ids.npy"))
    X = np.asarray(np.load(DROPLET, mmap_mode="r"), dtype=np.float32)
    n = X.shape[0]
    m = np.load(MODEL)
    mean = m["mean"].astype(np.float32)
    P = (m["W"].astype(np.float32) @ m["R"].astype(np.float32)).astype(np.float32)

    hashes = np.packbits(((X - mean) @ P >= 0), axis=1)     # (n,128)
    H = np.ascontiguousarray(hashes).view(np.uint64)

    # --- collect near-ties: R@1 miss AND R@10 hit ---
    near = []   # (query_row, gt_id, false_id)
    for i in range(len(qidx)):
        ham = np.bitwise_count(H ^ H[qidx[i]]).sum(axis=1)
        ham[qidx[i]] = 1 << 30
        top10 = np.argpartition(ham, 10)[:10]
        top10 = top10[np.argsort(ham[top10])]
        false1 = int(top10[0])
        if false1 != gt[i, 0] and gt[i, 0] in set(top10.tolist()):
            near.append((qidx[i], int(gt[i, 0]), false1))
    print(f"[A] near-ties collected: {len(near)} (R@1 miss & R@10 hit)  [{time.time()-t0:.0f}s]")

    # --- variance-ordered bases ---
    Xc = X - X.mean(axis=0)
    # (1) corpus PCs (the natural variance ordering of the embedding space)
    C = (Xc.T @ Xc) / n
    evals, evecs = np.linalg.eigh(C)          # ascending
    pc_evals = evals[::-1]                    # descending
    U = evecs[:, ::-1]                        # columns = PCs, rank 1..384
    # (2) ITQ code directions (W@R columns), variance-ranked (note: ITQ rotation
    # equalizes bit variance by design, so this ordering is partly degenerate —
    # reported for completeness, PCA ordering is the informative one)
    V = Xc @ P                                # (n,1024)
    itq_var = V.var(axis=0)
    itq_order = np.argsort(-itq_var)

    # --- separation projections ---
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    botfrac_pc, botfrac_itq = [], []
    deciles_pc = np.zeros(10)
    seps = []
    for (q, g, f) in near:
        d = Xn[g] - Xn[f]
        seps.append(np.linalg.norm(d))
        c = (U.T @ d) ** 2                    # 384 PC components
        c = c / c.sum()
        botfrac_pc.append(c[192:].sum())      # bottom half = PCs 193..384
        deciles_pc += np.array([c[i * 38:(i + 1) * 38].sum() for i in range(10)])
        # ITQ-direction version (unnormalized metric, mass share)
        ci = (P.T @ d) ** 2
        s = ci.sum()
        if s > 0:
            ranked = ci[itq_order]
            botfrac_itq.append(ranked[512:].sum() / s)

    bf = np.array(botfrac_pc)
    se = bf.std() / np.sqrt(len(bf))
    print(f"\n═══ PART A RESULT ═══")
    print(f"near-tie pairs                 : {len(bf)}")
    print(f"mean ||E_gt - E_false|| (norm) : {np.mean(seps):.4f}")
    print(f"PCA-ordered bottom-half mass   : {bf.mean():.4f} +/- {se:.4f}   (isotropic = 0.5000)")
    print(f"ITQ-dir bottom-half mass       : {np.mean(botfrac_itq):.4f}   (degenerate ordering, see note)")
    print(f"per-decile mass (PCA deciles 1=top var .. 10=bottom var):")
    dp = deciles_pc / len(bf)
    for i in range(10):
        bar = "#" * int(dp[i] * 200)
        print(f"  decile {i+1:2d}: {dp[i]:.4f} {bar}")
    # pre-registered verdict
    m_ = bf.mean()
    if m_ > 0.55:
        verdict = "CONCENTRATED (>0.55) -> learned-binarization door is REAL -> report & HOLD for pilot ruling"
    elif m_ < 0.52:
        verdict = "ISOTROPIC (<0.52) -> door CLOSED forever; learned binarization museum'd without a training hour"
    else:
        verdict = "AMBIGUOUS (0.52-0.55) -> report both readings; no door opened"
    print(f"\nVERDICT: {verdict}")
    print(f"[A] total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
