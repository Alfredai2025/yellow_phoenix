#!/usr/bin/env python3
"""Build Rust FloatHNSW on the full 1M arXiv corpus and benchmark R@10."""
import numpy as np, time, random, sys, os
sys.path.insert(0, '/Users/mac/yellow_phoenix')
from yp_bridge import RustBridge, FloatHNSW
from sentence_transformers import SentenceTransformer

SAVE_PATH = "data/float_hnsw_arxiv1m_m16.bin"

print("Loading embeddings...")
embs = np.load("data/paper_embeddings_unified.npy", mmap_mode='r').astype(np.float32)
n_total, dim = embs.shape
print(f"  {n_total:,} x {dim}")

rust = RustBridge()

# Try to load existing index, else build.
if os.path.exists(SAVE_PATH):
    print(f"Loading existing index from {SAVE_PATH}...")
    h = FloatHNSW(rust, path=SAVE_PATH)
    print(f"  loaded {h.count():,} nodes")
else:
    print("Building Rust FloatHNSW (m=16, ef_construction=200, ef_search=128)...")
    h = FloatHNSW(rust, m=16, ef_construction=200, ef_search=128)
    t0 = time.time()
    for i in range(n_total):
        h.insert(i, embs[i])
        if i % 50000 == 0:
            print(f"  {i}/{n_total}  ({time.time()-t0:.1f}s)")
    build_time = time.time() - t0
    print(f"Built {h.count()} nodes in {build_time:.1f}s")
    print(f"Saving to {SAVE_PATH}...")
    h.save(SAVE_PATH)
    print("  saved")

# Generate 100 mixed queries
print("Encoding queries...")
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
queries = (rng.choices(short, k=33) + rng.choices(medium, k=33) + rng.choices(long, k=34))
rng.shuffle(queries)
queries = queries[:100]

enc = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',
                          device='cpu', local_files_only=True)
qvecs = enc.encode(queries, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
qvecs /= np.linalg.norm(qvecs, axis=1, keepdims=True) + 1e-10

print("Computing exact ground truth (brute force on 1M)...")
gt = [np.argsort(-(embs @ qv))[:10] for qv in qvecs]

print("Benchmarking Rust FloatHNSW...")
recalls = []
latencies = []
for qv, g in zip(qvecs, gt):
    t0 = time.perf_counter()
    res = h.search(qv, k=10)
    latencies.append((time.perf_counter()-t0)*1000)
    pred = [int(r[0]) for r in res]
    recalls.append(len(set(pred) & set(g)) / 10)

print(f"\nRust FloatHNSW (1M):")
print(f"  P50 latency: {np.median(latencies):.2f}ms")
print(f"  P99 latency: {np.percentile(latencies, 99):.2f}ms")
print(f"  R@10: {np.mean(recalls)*100:.1f}%")
