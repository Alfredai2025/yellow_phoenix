#!/usr/bin/env python3
"""Stage 1 — Path D: domain fine-tune of MiniLM on arxiv1m (title->abstract contrastive).

Data: data/papers_arxiv_1m.db (DEDICATED arxiv1m corpus DB, 1.27M rows — NOT the live
heart). Alignment to paper_embeddings_arxiv_1m.npy via data/arxiv1m_pid_to_emb_idx.pkl.
TRAINING QUARANTINE: train/fit on arxiv1m text+embeddings + synthetic only; droplet rows
are inference-only.

Modes:
  prep     — build train/val split (fixed seed), save to /tmp (data NOT committed)
  baseline — 1.1a: current MiniLM val cosine R@1 on the val slice (the +3pp gate ref)
  train    — contrastive fine-tune (supplement: throughput checkpoint at ~100 steps)
  eval     — fine-tuned encoder val cosine R@1 (same slice -> the 1.3 gate)

Usage:
  .venv/bin/python scripts/stage1_pathd.py prep --n-train 250000 --n-val 5000
  .venv/bin/python scripts/stage1_pathd.py baseline
  .venv/bin/python scripts/stage1_pathd.py train --epochs 2 --lr 2e-5 --batch 32
  .venv/bin/python scripts/stage1_pathd.py eval --model-out /tmp/pathd_minilm
"""
import argparse
import os
import pickle
import sqlite3
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = os.path.join(ROOT, "data/papers_arxiv_1m.db")
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TRAIN_PKL = "/tmp/pathd_train.pkl"
VAL_PKL = "/tmp/pathd_val.pkl"
SEED = 20260926
LOG = os.path.join(ROOT, "stage1_pathd_log.jsonl")


def log(rec):
    import json
    with open(LOG, "a") as f:
        f.write(json.dumps({"ts": time.time(), **rec}) + "\n")


def load_pairs():
    """Return list of (pid, title, abstract) with both present, from the corpus DB."""
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = c.execute(
        "SELECT id, title, abstract FROM papers WHERE abstract IS NOT NULL "
        "AND LENGTH(abstract) > 50 AND title IS NOT NULL AND LENGTH(title) > 3"
    ).fetchall()
    c.close()
    return [(r[0], r[1].strip(), r[2].strip()) for r in rows]


def cmd_prep(args):
    pairs = load_pairs()
    print(f"[prep] {len(pairs)} (title,abstract) pairs")
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(pairs))
    n_val = args.n_val
    val = [pairs[i] for i in idx[:n_val]]
    train = [pairs[i] for i in idx[n_val:n_val + args.n_train]]
    pickle.dump(train, open(TRAIN_PKL, "wb"))
    pickle.dump(val, open(VAL_PKL, "wb"))
    log({"event": "prep", "n_train": len(train), "n_val": len(val), "seed": SEED})
    print(f"[prep] train {len(train)} -> {TRAIN_PKL}   val {len(val)} -> {VAL_PKL}")


def _encode(model, texts, batch=256):
    return model.encode(texts, batch_size=batch, convert_to_numpy=True,
                        show_progress_bar=False, normalize_embeddings=True)


def val_r1(model, val):
    """title->abstract cosine R@1 over the val slice (self-retrieval among val abstracts)."""
    titles = [v[1] for v in val]
    abstracts = [v[2] for v in val]
    t0 = time.time()
    Qt = _encode(model, titles)          # (N, d) normalized
    Ab = _encode(model, abstracts)       # (N, d) normalized
    sim = Qt @ Ab.T
    # positive for query i IS diagonal i (its own abstract) — titles vs abstracts
    # are different texts, so NO self-match to exclude (fill_diagonal here was a bug).
    r1 = (sim.argmax(axis=1) == np.arange(len(val))).mean()
    return float(r1), time.time() - t0, Qt.shape[1]


def cmd_baseline(args):
    from sentence_transformers import SentenceTransformer
    val = pickle.load(open(VAL_PKL, "rb"))
    print(f"[baseline] loading {BASE_MODEL} on MPS...")
    model = SentenceTransformer(BASE_MODEL, device="mps")
    r1, dt, d = val_r1(model, val)
    print(f"[baseline] CURRENT MiniLM val cosine R@1 = {r1*100:.2f}%  "
          f"(N={len(val)}, d={d}, {dt:.0f}s)")
    log({"event": "baseline", "val_r1": round(r1 * 100, 2), "n_val": len(val), "d": d})
    print("[baseline] this is the +3pp gate reference.")


def cmd_eval(args):
    from sentence_transformers import SentenceTransformer
    val = pickle.load(open(VAL_PKL, "rb"))
    model = SentenceTransformer(args.model_out, device="mps")
    r1, dt, d = val_r1(model, val)
    print(f"[eval] fine-tuned encoder val cosine R@1 = {r1*100:.2f}%  (N={len(val)}, {dt:.0f}s)")
    log({"event": "eval", "model": args.model_out, "val_r1": round(r1 * 100, 2)})


def _train_v5(model, pairs, args, out_path):
    """sentence-transformers v5 trainer path (MultipleNegativesRankingLoss)."""
    import torch
    from datasets import Dataset
    from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments
    from sentence_transformers.losses import MultipleNegativesRankingLoss
    ds = Dataset.from_dict({
        "sentence1": [t[1] for t in pairs],
        "sentence2": [t[2] for t in pairs],
    })
    loss = MultipleNegativesRankingLoss(model)
    targs = SentenceTransformerTrainingArguments(
        output_dir=out_path,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        logging_steps=20,
        save_strategy="epoch" if args.max_steps <= 0 else "no",
        report_to=[],
        use_mps_device=True,
    )
    trainer = SentenceTransformerTrainer(model=model, args=targs, train_dataset=ds, loss=loss)
    t0 = time.time()
    trainer.train()
    return time.time() - t0


def cmd_train(args):
    import torch
    from sentence_transformers import SentenceTransformer
    print(f"[train] torch {torch.__version__}  mps available: {torch.backends.mps.is_available()}  "
          f"device={'mps' if torch.backends.mps.is_available() else 'cpu'}")
    train = pickle.load(open(TRAIN_PKL, "rb"))
    real_n = len(train)
    if args.smoke:
        train = train[: args.smoke_n]
        print(f"[train] SMOKE: {len(train)} pairs, max_steps={args.max_steps} (real train set = {real_n})")
    else:
        print(f"[train] {len(train)} pairs, epochs={args.epochs}, lr={args.lr}, batch={args.batch}")
    model = SentenceTransformer(BASE_MODEL, device="mps")
    dt = _train_v5(model, train, args, args.model_out)
    if args.max_steps > 0:
        sps = args.max_steps / dt
        spe_real = real_n // args.batch
        eta_real = spe_real / max(sps, 1e-9)            # seconds for ONE epoch over the FULL train set
        print(f"[train] THROUGHPUT: {sps:.3f} steps/s  |  full epoch = {spe_real} steps  |  "
              f"ONE-epoch ETA ({real_n} pairs) = {eta_real/3600:.2f} h  |  "
              f"{args.epochs}-epoch ETA = {eta_real*args.epochs/3600:.2f} h")
        log({"event": "throughput", "steps_per_s": round(sps, 3),
             "steps_per_epoch_full": spe_real, "epoch_eta_hours": round(eta_real / 3600, 2),
             "n_train_full": real_n, "device": "mps" if torch.backends.mps.is_available() else "cpu"})
    if not args.smoke and args.max_steps <= 0:
        model.save(args.model_out)
        print(f"[train] done in {dt:.0f}s -> {args.model_out}")
        log({"event": "train_done", "seconds": round(dt, 1), "model_out": args.model_out, "n_train": len(train)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prep", "baseline", "train", "eval"])
    ap.add_argument("--n-train", type=int, default=250_000)
    ap.add_argument("--n-val", type=int, default=5000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--model-out", default="/tmp/pathd_minilm")
    ap.add_argument("--smoke", action="store_true", help="train on a tiny subset to validate API + measure throughput")
    ap.add_argument("--smoke-n", type=int, default=200)
    ap.add_argument("--max-steps", type=int, default=0, help=">0 = limit steps (throughput probe)")
    args = ap.parse_args()
    {"prep": cmd_prep, "baseline": cmd_baseline, "train": cmd_train, "eval": cmd_eval}[args.mode](args)


if __name__ == "__main__":
    main()
