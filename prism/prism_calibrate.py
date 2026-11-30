"""PRISM Part 4 — calibration. Search on a VALIDATION slice only (never the exam).

TRAINING QUARANTINE: train/validation both come from production arxiv1m
(data/paper_embeddings_arxiv_1m.npy) — NEVER droplet rows. The exam stays
out-of-distribution and is read exactly ONCE (Part 5 verdict).

Search space (R@1-affecting dims; probe radius / candidate K affect candidate
recall+latency, NOT R@1, so they are excluded from this search):
  - per-block Procrustes iters : {5, 10, 20, 30}
  - band assignment            : {contiguous, variance-sorted, interleaved}
  - expansion init             : {random-orthogonal, pca-informed}
FIXED (never tuned): equal band weights, 8x64 geometry, 512 bits.

Selection: best validation R@1 -> Part 5 runs exactly ONE exam run -> verdict.
Every config + score appended to prism_calibration_log.jsonl (append-only).

Usage: .venv/bin/python -m prism.prism_calibrate
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from prism import PrismExpansion, PrismBlockRotations, PrismEncoder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_CORPUS = os.path.join(ROOT, "data/paper_embeddings_arxiv_1m.npy")
LOG = os.path.join(ROOT, "prism_calibration_log.jsonl")

ITERS = [5, 10, 20, 30]
ASSIGNMENTS = ["contiguous", "variance-sorted", "interleaved"]
EXP_INITS = ["random-orthogonal", "pca-informed"]


def log_config(record):
    rec = {"ts": time.time(), **record}
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")


def build_validation(seed, n_train, n_corpus, n_queries):
    """Disjoint train / val-corpus / val-queries from production arxiv1m."""
    T = np.load(TRAIN_CORPUS, mmap_mode="r")
    n_total = T.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)
    itrain = perm[:n_train]
    icorpus = perm[n_train:n_train + n_corpus]
    iquery = perm[n_train + n_corpus:n_train + n_corpus + n_queries]
    Xtrain = np.asarray(T[itrain], dtype=np.float32)
    Xcorpus = np.asarray(T[icorpus], dtype=np.float32)
    Xq = np.asarray(T[iquery], dtype=np.float32)
    # validation ground truth: cosine NN of each query in the val corpus (self not in corpus)
    Cn = Xcorpus / np.linalg.norm(Xcorpus, axis=1, keepdims=True)
    Qn = Xq / np.linalg.norm(Xq, axis=1, keepdims=True)
    gt1 = np.argmax(Qn @ Cn.T, axis=1)
    return Xtrain, Xcorpus, Xq, gt1


def val_r1(enc, Xcorpus, Xq, gt1):
    hashes = enc.encode_from_emb(Xcorpus, assert_balance=False)
    H = np.ascontiguousarray(hashes).view(np.uint64)
    QH = np.ascontiguousarray(enc.encode_queries_from_emb(Xq)).view(np.uint64)
    hits = 0
    for i in range(len(QH)):
        ham = np.bitwise_count(H ^ QH[i]).sum(axis=1)
        hits += (int(np.argmin(ham)) == gt1[i])
    return hits / len(QH) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20260926)
    ap.add_argument("--n-train", type=int, default=150_000)
    ap.add_argument("--n-corpus", type=int, default=30_000)
    ap.add_argument("--n-queries", type=int, default=500)
    ap.add_argument("--iters", default=None, help="comma list, default 5,10,20,30")
    ap.add_argument("--assignments", default=None, help="comma list")
    ap.add_argument("--exp-inits", default=None, help="comma list")
    ap.add_argument("--tag", default="round", help="label written to the log")
    args = ap.parse_args()

    iters_l = [int(x) for x in args.iters.split(",")] if args.iters else ITERS
    assign_l = [x for x in args.assignments.split(",")] if args.assignments else ASSIGNMENTS
    exp_l = [x for x in args.exp_inits.split(",")] if args.exp_inits else EXP_INITS

    print(f"[val] building validation slice (production arxiv1m, quarantine-compliant)...")
    Xtrain, Xcorpus, Xq, gt1 = build_validation(args.seed, args.n_train, args.n_corpus, args.n_queries)
    print(f"[val] train {Xtrain.shape}  corpus {Xcorpus.shape}  queries {Xq.shape}")

    results = []
    for iters in iters_l:
        for assign in assign_l:
            for exp_init in exp_l:
                cfg = {"iters": iters, "assignment": assign, "exp_init": exp_init, "tag": args.tag}
                t = time.time()
                exp = PrismExpansion(init=exp_init, seed=args.seed).fit(Xtrain)
                rot = PrismBlockRotations(iters=iters, init="givens45",
                                          assignment=assign, seed=args.seed).fit(exp.transform(Xtrain))
                enc = PrismEncoder(exp, rot)
                r1 = val_r1(enc, Xcorpus, Xq, gt1)
                dt = time.time() - t
                rec = {**cfg, "val_r1": round(r1, 2), "seconds": round(dt, 1),
                       "n_train": args.n_train}
                log_config(rec)
                results.append((r1, cfg))
                print(f"  iters={iters:2d} assign={assign:15s} exp={exp_init:18s} val R@1={r1:.2f}%  ({dt:.0f}s)")

    results.sort(key=lambda x: -x[0])
    best_r1, best_cfg = results[0]
    print(f"\n═══ BEST (validation) ═══")
    print(f"val R@1 = {best_r1:.2f}%  config: {best_cfg}")
    print(f"log appended to {LOG}")


if __name__ == "__main__":
    main()
