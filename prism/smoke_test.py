"""PRISM Part 2 — smoke test. Encode 10K docs + 200 queries, Hamming top-500.
Verify: pipeline runs end-to-end, candidate recall > 0, no exceptions, timing logged.

Training data: SYNTHETIC clustered embeddings (training quarantine — no droplet rows).
Not a benchmark; Part 3 measures the honest number on the frozen exam.
"""
import time, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from prism import PrismExpansion, PrismBlockRotations, PrismEncoder


def synth_clustered(n, d=384, k=200, seed=7):
    """Clustered unit-norm embeddings with real nearest-neighbor structure."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((k, d))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    assign = rng.integers(0, k, n)
    X = centers[assign] + 0.15 * rng.standard_normal((n, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    return X.astype(np.float32)


def main():
    t0 = time.time()
    docs = synth_clustered(10_000)
    queries = synth_clustered(200, seed=99)
    print(f"[data] docs {docs.shape} queries {queries.shape} ({time.time()-t0:.1f}s)")

    t = time.time()
    exp = PrismExpansion(init="random-orthogonal", seed=20260926).fit(docs)
    rot = PrismBlockRotations(iters=10, init="givens45", seed=20260926).fit(exp.transform(docs))
    enc = PrismEncoder(exp, rot)
    print(f"[fit] expansion+rotations ({time.time()-t:.1f}s)  E^T E=I: {exp.is_orthogonal()}  "
          f"R R^T=I: {rot.is_orthogonal()}")

    t = time.time()
    doc_hashes = enc.encode_from_emb(docs)
    q_hashes = enc.encode_queries_from_emb(queries)
    print(f"[encode] doc_hashes {doc_hashes.shape} q_hashes {q_hashes.shape} "
          f"({time.time()-t:.2f}s, {10000/(time.time()-t):.0f} docs/s)")

    # Hamming top-500 over docs
    D = doc_hashes.view(np.uint64)
    Q = q_hashes.view(np.uint64)
    t = time.time()
    hits = 0
    for i in range(len(Q)):
        ham = np.bitwise_count(D ^ Q[i]).sum(axis=1)
        top500 = np.argpartition(ham, 500)[:500]
        # candidate recall: is the embedding-cosine nearest doc in Hamming top-500?
        cos_nn = int(np.argmax(queries[i] @ docs.T))
        if cos_nn in set(top500.tolist()):
            hits += 1
    dt = time.time() - t
    print(f"[query] 200 queries x top-500 in {dt:.2f}s ({dt/200*1000:.1f} ms/query)")

    recall = hits / len(Q)
    print(f"\n═══ SMOKE TEST ═══")
    print(f"candidate recall@500 (cosine-NN in Hamming top-500): {recall*100:.1f}%")
    print(f"recall > 0: {recall > 0}")
    print(f"no exceptions: True")
    print(f"total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
