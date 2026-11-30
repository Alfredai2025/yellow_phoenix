#!/usr/bin/env python3
"""
Standalone worker for benchmarking one rival backend.
Reads embeddings, query vectors, and ground truth from disk;
writes JSON result to stdout.

Usage:
    python3 bench_rival_worker.py --backend faiss --emb path.npy --qvecs q.npy --gt gt.npy --top_k 10
    python3 bench_rival_worker.py --backend hnswlib --emb path.npy --qvecs q.npy --gt gt.npy --top_k 10
"""
import argparse
import json
import numpy as np
import time


def compute_recall(pred, truth, k=10):
    return len(set(pred[:k]) & set(truth[:k])) / k


def run_faiss(emb_path, qvecs_path, gt_path, top_k):
    import faiss
    embs = np.load(emb_path).astype('float32')
    qvecs = np.load(qvecs_path).astype('float32')
    gt = np.load(gt_path)
    n, dim = embs.shape

    index = faiss.IndexHNSWFlat(dim, 16)
    index.hnsw.efConstruction = 200
    print(f"[faiss] adding {n} vectors...", flush=True)
    t0 = time.perf_counter()
    index.add(embs)
    build_s = time.perf_counter() - t0
    print(f"[faiss] added in {build_s:.1f}s", flush=True)
    index.hnsw.efSearch = 128

    latencies, recalls = [], []
    for qv, g in zip(qvecs, gt):
        t0 = time.perf_counter()
        _, I = index.search(qv.reshape(1, -1), top_k)
        latencies.append((time.perf_counter() - t0) * 1000)
        recalls.append(compute_recall(I[0], g, k=top_k))

    return {
        "backend": "faiss_hnsw",
        "build_s": float(build_s),
        "latencies_ms": [float(x) for x in latencies],
        "recalls": [float(x) for x in recalls],
    }


def run_hnswlib(emb_path, qvecs_path, gt_path, top_k):
    import hnswlib
    embs = np.load(emb_path).astype('float32')
    qvecs = np.load(qvecs_path).astype('float32')
    gt = np.load(gt_path)
    n, dim = embs.shape

    index = hnswlib.Index(space='cosine', dim=dim)
    index.init_index(max_elements=n + 10000, ef_construction=200, M=16)
    print(f"[hnswlib] adding {n} vectors...", flush=True)
    t0 = time.perf_counter()
    index.add_items(embs)
    build_s = time.perf_counter() - t0
    print(f"[hnswlib] added in {build_s:.1f}s", flush=True)
    index.set_ef(128)

    latencies, recalls = [], []
    for qv, g in zip(qvecs, gt):
        t0 = time.perf_counter()
        labels, _ = index.knn_query(qv, k=top_k)
        latencies.append((time.perf_counter() - t0) * 1000)
        recalls.append(compute_recall(labels[0], g, k=top_k))

    return {
        "backend": "hnswlib",
        "build_s": float(build_s),
        "latencies_ms": [float(x) for x in latencies],
        "recalls": [float(x) for x in recalls],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["faiss", "hnswlib"], required=True)
    parser.add_argument("--emb", required=True)
    parser.add_argument("--qvecs", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--top_k", type=int, default=10)
    args = parser.parse_args()

    if args.backend == "faiss":
        result = run_faiss(args.emb, args.qvecs, args.gt, args.top_k)
    else:
        result = run_hnswlib(args.emb, args.qvecs, args.gt, args.top_k)

    print("JSON_RESULT_START", flush=True)
    print(json.dumps(result), flush=True)
    print("JSON_RESULT_END", flush=True)


if __name__ == "__main__":
    main()
