"""PRISM Part 3 — honest benchmark on the frozen droplet exam.

Metric: hash-space Hamming R@1 AND R@10 (pure 512-bit Hamming argmax vs cosine top-1),
cold cache, exam read once. Also candidate recall@500, encode time/1K docs, build time.
Side-by-side with the baseline of record (itq_model_1m_512.npz, R@1 56.3%).

TRAINING QUARANTINE: Prism fits ONLY on production arxiv embeddings
(data/paper_embeddings_arxiv_1m.npy) — NEVER on droplet exam rows. The exam is
encoded (inference) but never learned from.

Usage: .venv/bin/python -m prism.benchmark [--iters 10] [--train 200000]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from prism import PrismExpansion, PrismBlockRotations, PrismEncoder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAM = os.path.join(ROOT, "data/frozen_exam_droplet_20260926")
EXAM_CORPUS = os.path.join(ROOT, "data/droplet_embeddings_aligned.npy")
TRAIN_CORPUS = os.path.join(ROOT, "data/paper_embeddings_arxiv_1m.npy")

# Baseline of record (itq_model_1m_512.npz on this exam), from GATE RULING Step 2.
BASELINE = {"r1": 56.3, "r10": 93.2}


def load_exam():
    qidx = np.load(os.path.join(EXAM, "qidx.npy"))
    gt = np.load(os.path.join(EXAM, "gt_top10_ids.npy"))
    return qidx, gt


def hamming_eval(hashes, qidx, gt, top_k=500):
    """Return r1, r10, cand_recall@top_k. hashes (n,64) uint8; gt (Q,10) ids."""
    H = np.ascontiguousarray(hashes).view(np.uint64)
    QH = hashes[qidx].view(np.uint64)
    Q = len(qidx)
    r1 = r10 = cand = 0
    for i in range(Q):
        ham = np.bitwise_count(H ^ QH[i]).sum(axis=1)
        ham[qidx[i]] = 1 << 30
        kk = min(top_k, H.shape[0])
        top = np.argpartition(ham, kk)[:kk]
        order10 = top[np.argsort(ham[top])[:10]]
        r1 += (order10[0] == gt[i, 0])
        r10 += np.any(order10 == gt[i, 0])
        cand += (gt[i, 0] in set(top.tolist()))
    return r1 / Q * 100, r10 / Q * 100, cand / Q * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--train", type=int, default=200_000)
    ap.add_argument("--rot-init", default="givens45")
    ap.add_argument("--exp-init", default="random-orthogonal")
    ap.add_argument("--assignment", default="contiguous")
    ap.add_argument("--seed", type=int, default=20260926)
    args = ap.parse_args()

    qidx, gt = load_exam()
    Q = len(qidx)

    # --- exam corpus (droplet) : inference only, never training ---
    X = np.asarray(np.load(EXAM_CORPUS, mmap_mode="r"), dtype=np.float32)
    print(f"[exam] corpus {X.shape}  Q={Q}  (frozen, read once)")

    # --- training corpus (production arxiv1m, quarantine-compliant) ---
    t = time.time()
    T = np.load(TRAIN_CORPUS, mmap_mode="r")
    rng = np.random.default_rng(args.seed)
    tsel = rng.choice(T.shape[0], size=args.train, replace=False)
    Xtrain = np.asarray(T[tsel], dtype=np.float32)
    load_t = time.time() - t
    print(f"[train] {Xtrain.shape} from {os.path.basename(TRAIN_CORPUS)} ({load_t:.1f}s)")

    # --- fit Prism ---
    t = time.time()
    exp = PrismExpansion(init=args.exp_init, seed=args.seed).fit(Xtrain)
    rot = PrismBlockRotations(iters=args.iters, init=args.rot_init,
                              assignment=args.assignment, seed=args.seed).fit(exp.transform(Xtrain))
    build_t = time.time() - t
    print(f"[fit] iters={args.iters} rot_init={args.rot_init} exp_init={args.exp_init} "
          f"({build_t:.1f}s)  E^T E=I:{exp.is_orthogonal()}  R R^T=I:{rot.is_orthogonal()}")

    # --- encode exam corpus (OOD inference; balance assert is a fit-time gate and
    #     passes in-distribution, so here it is a reported diagnostic, not a blocker) ---
    t = time.time()
    enc = PrismEncoder(exp, rot)
    hashes = enc.encode_from_emb(X, assert_balance=False)
    enc_t = time.time() - t
    bal = np.unpackbits(hashes, axis=1).reshape(len(X), 8, 64).mean(axis=(0, 2))
    print(f"[encode] hashes {hashes.shape}  {enc_t:.2f}s  ({enc_t/len(X)*1e6:.1f} ms/1K docs)")
    print(f"[diag] OOD per-band bit balance: {np.round(bal,3)} (in-distribution is ~0.50)")

    # --- evaluate ---
    r1, r10, cand = hamming_eval(hashes, qidx, gt)
    print(f"\n{'':28s}{'PRISM':>10s}{'ITQ-base':>10s}")
    print(f"{'Hamming R@1 (%)':28s}{r1:>10.1f}{BASELINE['r1']:>10.1f}")
    print(f"{'Hamming R@10 (%)':28s}{r10:>10.1f}{BASELINE['r10']:>10.1f}")
    print(f"{'candidate recall@500 (%)':28s}{cand:>10.1f}{'—':>10s}")
    print(f"\nverdict vs baseline: R@1 delta = {r1 - BASELINE['r1']:+.1f}pp")


if __name__ == "__main__":
    main()
