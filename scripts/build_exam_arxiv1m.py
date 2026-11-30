#!/usr/bin/env python3
"""Build the frozen arxiv1m exam — ONE TIME, then NEVER rebuilt/altered.

GT = exact cosine top-10 (excluding self) for 1000 seeded query row-indices,
computed directly on the same L2-normalized embeddings the ScaleEngine loads
(graph-independent). Labels in this engine ARE embedding row indices
(hnswlib add_items in row order, no remap), so GT and knn_query share id space.

Artifacts: data/frozen_exam_arxiv1m_20260923/
  qidx.npy          (1000,) int64   query row-indices (seed 20260923)
  gt_top10_ids.npy  (1000, 10) int64 exact-cosine top-10 per query, self excluded
  meta.json         seed, date, git HEAD, source sha1s, corpus stats, note
"""
import hashlib, json, subprocess, time
from pathlib import Path
import numpy as np

ROOT = Path("/Users/mac/yellow_phoenix")
SRC_NPY = ROOT / "data/paper_embeddings_arxiv_1m.npy"
SRC_PY = ROOT / "scripts/phoenix_bench_api.py"
OUT = ROOT / "data/frozen_exam_arxiv1m_20260923"
SEED = 20260923
N_Q = 1000
K = 10

def sha1(p: Path):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("[exam] loading embeddings (replicating bench-api normalization)...")
    embs = np.load(SRC_NPY).astype(np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs = embs / np.maximum(norms, 1e-10)  # EXACTLY as phoenix_bench_api.py
    n, dim = embs.shape
    print(f"[exam] {n:,} vectors, dim={dim}")

    rng = np.random.default_rng(SEED)
    qidx = rng.choice(n, size=N_Q, replace=False).astype(np.int64)

    print("[exam] computing exact-cosine GT (batched)...")
    t0 = time.time()
    gt = np.empty((N_Q, K), dtype=np.int64)
    for i, qi in enumerate(qidx):
        sims = embs @ embs[qi]
        sims[qi] = -np.inf  # exclude self
        gt[i] = np.argpartition(-sims, K - 1)[:K][np.argsort(-sims[np.argpartition(-sims, K - 1)[:K]])]
        if (i + 1) % 200 == 0:
            print(f"[exam]   {i+1}/{N_Q} ({time.time()-t0:.0f}s)", flush=True)
    print(f"[exam] GT done in {time.time()-t0:.0f}s")

    np.save(OUT / "qidx.npy", qidx)
    np.save(OUT / "gt_top10_ids.npy", gt)
    meta = {
        "seed": SEED, "date": "2026-09-23",
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                   capture_output=True, text=True).stdout.strip(),
        "source_sha1": {"embeddings": sha1(SRC_NPY), "bench_api_py": sha1(SRC_PY)},
        "n_corpus": int(n), "dim": int(dim), "n_queries": N_Q, "k": K,
        "normalization": "L2: embs / max(norm, 1e-10) (identical to phoenix_bench_api.py)",
        "note": "GT is exact cosine on embeddings, graph-independent. Labels are "
                "embedding row indices (hnswlib add_items in row order). FROZEN: "
                "do not rebuild, re-embed, or alter.",
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print("[exam] wrote", sorted(p.name for p in OUT.iterdir()))
    print("[exam] sample gt[0]:", gt[0][:5].tolist(), "qidx[0]:", int(qidx[0]))

if __name__ == "__main__":
    main()
