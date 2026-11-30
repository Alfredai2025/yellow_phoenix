#!/usr/bin/env python3
"""
YP Hash Candidate Depth Diagnostic — FIXED
Tests R@10 at different HNSW candidate pool sizes.
"""
import numpy as np, time, random, sys
sys.path.insert(0, '/Users/mac/yellow_phoenix')
from yp_bridge import YPEngine
from sentence_transformers import SentenceTransformer

print("=" * 70)
print("YP CANDIDATE DEPTH DIAGNOSTIC (FIXED)")
print("=" * 70)

# 1. Load embeddings
print("\n[1] Loading embeddings...")
embs = np.load("data/paper_embeddings_unified.npy").astype('float32')
n, dim = embs.shape
print(f"    {n:,} x {dim}")

# 2. Build 100 mixed queries
print("\n[2] Encoding queries...")
rng = random.Random(42)
short = ["transformer","attention","optimization","embedding","clustering",
         "regularization","backpropagation","dropout","batchnorm","resnet",
         "bert","gpt","lstm","gru","adam","sgd","relu","softmax","crossentropy","overfitting"]
medium = ["neural network optimization","deep reinforcement learning",
          "attention mechanism survey","graph neural networks",
          "computer vision transformer","natural language understanding",
          "federated learning privacy","meta learning algorithms",
          "self supervised learning","knowledge distillation",
          "transformer architecture","generative modeling",
          "adversarial robustness","causal inference methods",
          "multimodal learning","continual learning",
          "neural architecture search","sparse neural networks",
          "contrastive learning","explainable ai"]
long = ["large language model scaling laws and emergent abilities",
        "efficient attention mechanisms for long sequence modeling",
        "diffusion models for text to image generation survey",
        "reinforcement learning from human feedback alignment",
        "neural network interpretability via activation patching",
        "foundation models for scientific discovery applications",
        "parameter efficient fine tuning of pretrained transformers",
        "out of distribution generalization in deep learning",
        "retrieval augmented generation for knowledge intensive nlp",
        "mixture of experts scaling for large language models",
        "vision language models for multimodal understanding",
        "test time compute scaling for reasoning improvement",
        "autonomous agent frameworks with tool use capabilities",
        "biological sequence modeling with protein language models",
        "quantization aware training for edge deployment",
        "graph transformer networks for molecular property prediction",
        "uncertainty quantification in Bayesian deep learning",
        "causal representation learning from observational data",
        "neural radiance fields for novel view synthesis",
        "symbolic reasoning integration with neural networks"]

queries = (rng.choices(short, k=33) + rng.choices(medium, k=33) +
           rng.choices(long, k=34))
rng.shuffle(queries)
queries = queries[:100]

enc = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',
                          device='cpu', local_files_only=True)
qvecs = enc.encode(queries, convert_to_numpy=True, show_progress_bar=False)
qvecs = qvecs.astype('float32')
qvecs = qvecs / (np.linalg.norm(qvecs, axis=1, keepdims=True) + 1e-10)

# 3. Ground truth
print("\n[3] Computing exact ground truth...")
gt = [np.argsort(-(embs @ qv))[:10] for qv in qvecs]
print("    Done")

# 4. Load YP engine
print("\n[4] Loading YP engine...")
e = YPEngine()

# Mapping chain: rust_id -> pid -> embedding_row
rust_id_map = getattr(e, 'rust_id_map', {})
pid_to_idx = getattr(e, '_paper_embed_pid_map', {})
if not pid_to_idx:
    id_map = getattr(e, 'id_map', {})
    pid_to_idx = {pid: idx for idx, pid in id_map.items()}

print(f"    rust_id_map: {len(rust_id_map)} entries")
print(f"    pid_to_idx: {len(pid_to_idx)} entries")

hasher = getattr(e, '_hnsw_hasher', None)
if hasher is None:
    print("    ❌ No HNSW hasher found")
    sys.exit(1)

# Helper: re-rank candidates by cosine similarity
def rerank_candidates(candidate_indices, qv, emb_matrix, top_k=10):
    if not candidate_indices:
        return []
    cand_embs = emb_matrix[candidate_indices]
    sims = cand_embs @ qv
    top_local = np.argsort(-sims)[:top_k]
    return [candidate_indices[i] for i in top_local]

# Helper: compute R@10
def recall_at_k(pred_indices, truth_indices, k=10):
    return len(set(pred_indices[:k]) & set(truth_indices[:k])) / k

# 5. Test different candidate depths
print("\n[5] Testing HNSW candidate depths...")
print("-" * 70)
print(f"{'Candidates (k)':<18} {'P50 (ms)':<12} {'R@10':<10} {'Notes'}")
print("-" * 70)

for k in [10, 50, 100, 500, 1000]:
    latencies = []
    recalls = []
    missing_maps = 0

    for q_text, qv, g in zip(queries, qvecs, gt):
        t0 = time.perf_counter()

        # Encode to hash
        q_bits = hasher.encode(q_text)
        q_hash = np.packbits(q_bits).tobytes()

        # HNSW search with candidate depth k
        hnsw_results = e._hnsw.search(q_hash, k=k)

        # Extract candidate indices via rust_id -> pid -> row
        cand_indices = []
        for r in hnsw_results:
            # r is (rust_id, hamming_distance)
            if isinstance(r, tuple) and len(r) >= 2:
                rust_id = r[0]
                pid = rust_id_map.get(rust_id)
                if pid is not None:
                    idx = pid_to_idx.get(pid)
                    if idx is not None:
                        cand_indices.append(idx)
                    else:
                        missing_maps += 1
                else:
                    missing_maps += 1

        # Re-rank candidates by cosine similarity, take top 10
        pred = rerank_candidates(cand_indices, qv, embs, top_k=10)

        latencies.append((time.perf_counter() - t0) * 1000)
        recalls.append(recall_at_k(pred, g, k=10))

    p50 = np.median(latencies)
    r10 = np.mean(recalls) * 100
    note = ""
    if k == 100:
        note = "<- current default"
    elif k == 500:
        note = "<- old build used ~500"

    print(f"{k:<18} {p50:<12.2f} {r10:<10.1f} {note}")
    if missing_maps > 0:
        print(f"    (warning: {missing_maps} candidates had missing rust_id/pid mappings)")

print("-" * 70)

# 6. hnswlib baseline
print("\n[6] hnswlib baseline (float HNSW on raw embeddings)...")
import hnswlib
index = hnswlib.Index(space='cosine', dim=dim)
index.init_index(max_elements=n+10000, ef_construction=100, M=16)
index.add_items(embs)
index.set_ef(64)

hnsw_lat, hnsw_rec = [], []
for qv, g in zip(qvecs, gt):
    t0 = time.perf_counter()
    labels, _ = index.knn_query(qv, k=10)
    hnsw_lat.append((time.perf_counter()-t0)*1000)
    hnsw_rec.append(len(set(labels[0]) & set(g)) / 10)

print(f"{'hnswlib (float)':<18} {np.median(hnsw_lat):<12.2f} {np.mean(hnsw_rec)*100:<10.1f} {'<- gold standard'}")

print("\n" + "=" * 70)
print("INTERPRETATION")
print("=" * 70)
print("""
If R@10 climbs from ~66% (k=100) to ~90%+ (k=500), the bottleneck is:
    CANDIDATE POOL SIZE — the hash space needs more candidates to
    compensate for ITQ hash/embedding misalignment.

If R@10 stays flat (~66%) even at k=1000, the bottleneck is:
    HASH QUALITY — the ITQ 512-bit hash fundamentally misaligns with
    the 384-d embedding space, and no candidate pool can fix it.
""")
