#!/usr/bin/env python3
"""Bench an ITQ model against the frozen droplet exam.

Formalizes the 56.3% baseline method (GATE RULING Step 2) into a committed,
reusable harness. Encodes the exam corpus with an ITQ model (mean, W, R):
    V = (emb - mean) @ W @ R ; bits = (V >= 0) ; packbits MSB-first
and reports hash-space Hamming R@1 / R@10 / candidate-recall@K, self-exclusion
both sides, cold cache, exam read once per model.

TRAINING QUARANTINE: this harness only INFERS on the droplet exam. The model
must have been fit on production embeddings (paper_embeddings_arxiv_1m.npy),
never on droplet rows.

Usage:
  .venv/bin/python scripts/bench_itq_exam.py --model data/itq_model_1m_512.npz
  .venv/bin/python scripts/bench_itq_exam.py --model data/itq_model_1m_1024.npz
"""
import argparse
import os
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAM = os.path.join(ROOT, "data/frozen_exam_droplet_20260926")
EXAM_CORPUS = os.path.join(ROOT, "data/droplet_embeddings_aligned.npy")

# Baseline of record (itq_model_1m_512.npz on this exam), GATE RULING Step 2.
BASELINE = {"name": "itq_model_1m_512 (512b)", "r1": 56.3, "r10": 93.2}


def encode(model_path, X):
    m = np.load(model_path)
    mean = m["mean"].astype(np.float32)
    W = m["W"].astype(np.float32)
    R = m["R"].astype(np.float32)
    n_bits = W.shape[1]
    proj = (W @ R).astype(np.float32)    # matches production yp_bridge.py:29 + 56.3% baseline repro
    V = (X - mean) @ proj
    bits = (V >= 0)                      # matches the 56.3% baseline repro
    hashes = np.packbits(bits, axis=1)   # (n, n_bits//8) uint8, MSB-first
    return hashes, bits.mean()


def evaluate(hashes, qidx, gt, top_k=500):
    H = np.ascontiguousarray(hashes).view(np.uint64)
    QH = hashes[qidx].view(np.uint64)
    Q = len(qidx)
    r1 = r10 = cand = 0
    for i in range(Q):
        ham = np.bitwise_count(H ^ QH[i]).sum(axis=1)
        ham[qidx[i]] = 1 << 30
        # R@1/R@10 via the exact baseline-of-record method (argpartition at 10),
        # so THIS and BASELINE are apples-to-apples incl. tie-breaking.
        o10 = np.argpartition(ham, 10)[:10]
        o10 = o10[np.argsort(ham[o10])]
        r1 += (o10[0] == gt[i, 0])
        r10 += np.any(o10 == gt[i, 0])
        # candidate recall via a separate top-K sweep
        kk = min(top_k, H.shape[0])
        topk = np.argpartition(ham, kk)[:kk]
        cand += (gt[i, 0] in set(topk.tolist()))
    return r1 / Q * 100, r10 / Q * 100, cand / Q * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--top-k", type=int, default=500)
    args = ap.parse_args()

    qidx = np.load(os.path.join(EXAM, "qidx.npy"))
    gt = np.load(os.path.join(EXAM, "gt_top10_ids.npy"))
    X = np.asarray(np.load(EXAM_CORPUS, mmap_mode="r"), dtype=np.float32)
    name = os.path.basename(args.model)

    t = time.time()
    hashes, bal = encode(args.model, X)
    enc_t = time.time() - t
    r1, r10, cand = evaluate(hashes, qidx, gt, args.top_k)

    print(f"model       : {name}")
    print(f"hashes      : {hashes.shape}  bit_balance {bal:.4f}")
    print(f"encode      : {enc_t:.2f}s  ({enc_t/len(X)*1e6:.1f} ms/1K docs)")
    print(f"{'':26s}{'THIS':>9s}{'BASELINE':>10s}")
    print(f"{'Hamming R@1 (%)':26s}{r1:>9.1f}{BASELINE['r1']:>10.1f}")
    print(f"{'Hamming R@10 (%)':26s}{r10:>9.1f}{BASELINE['r10']:>10.1f}")
    print(f"{'cand-recall@' + str(args.top_k) + ' (%)':26s}{cand:>9.1f}{'—':>10s}")
    print(f"R@1 delta vs {BASELINE['name']}: {r1 - BASELINE['r1']:+.1f}pp")


if __name__ == "__main__":
    main()
