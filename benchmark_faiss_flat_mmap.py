# benchmark_faiss_flat_mmap.py
# FAISS IndexFlatIP benchmark using memory-mapped vector files.
# Keeps peak Python RAM low; FAISS still allocates its own index copy.
import argparse
import faiss
import numpy as np
import os
import time
import json


def benchmark_mmap(N, D=384, nq=1000):
    print(f"\n=== FAISS Flat mmap: {N:,} vectors ===")

    mmap_path = f"/tmp/faiss_vectors_{N}.npy"
    if not os.path.exists(mmap_path):
        print("Generating vectors to mmap file...")
        t0 = time.time()
        fp = np.memmap(mmap_path, dtype="float32", mode="w+", shape=(N, D))
        chunk = 10_000
        for i in range(0, N, chunk):
            end = min(i + chunk, N)
            fp[i:end] = np.random.randn(end - i, D).astype("float32")
            fp.flush()
        print(f"  File created: {os.path.getsize(mmap_path) / (1024**3):.2f} GB in {time.time() - t0:.1f}s")
    else:
        print(f"  Reusing existing mmap file: {mmap_path}")

    print("Loading vectors via mmap...")
    vectors = np.memmap(mmap_path, dtype="float32", mode="r", shape=(N, D))

    print("Building FAISS IndexFlatIP...")
    t0 = time.time()
    index = faiss.IndexFlatIP(D)
    chunk = 100_000
    for i in range(0, N, chunk):
        end = min(i + chunk, N)
        index.add(vectors[i:end])
    build_s = time.time() - t0
    print(f"  Build: {build_s:.2f}s")

    print(f"Running {nq} queries...")
    queries = np.array(vectors[:nq]).astype("float32")
    # Warmup
    index.search(queries[:10], 1)
    t0 = time.time()
    distances, indices = index.search(queries, 1)
    query_s = time.time() - t0
    p50 = (query_s / nq) * 1e6
    qps = nq / query_s
    recall = sum(indices[i][0] == i for i in range(nq)) / nq

    print(f"  P50 latency: {p50:.2f} µs")
    print(f"  QPS: {qps:.0f}")
    print(f"  Recall@1 (self-query): {recall:.3f}")

    result = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_vectors": N,
        "dim": D,
        "n_queries": nq,
        "build_s": round(build_s, 3),
        "p50_us": round(p50, 3),
        "qps": round(qps, 1),
        "recall": round(recall, 3),
        "mmap_gb": round(os.path.getsize(mmap_path) / (1024**3), 3),
    }
    os.makedirs("benchmark_results", exist_ok=True)
    out_path = f"benchmark_results/faiss_flat_mmap_{N}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Receipt saved: {out_path}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=int, default=1_000_000, help="Number of vectors")
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--nq", type=int, default=1000)
    args = parser.parse_args()
    benchmark_mmap(args.scale, args.dim, args.nq)
