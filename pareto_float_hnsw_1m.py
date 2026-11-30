#!/usr/bin/env python3
"""Pareto sweep of Rust FloatHNSW on 1M corpus at different ef values."""
import numpy as np, time, random, sys, json
sys.path.insert(0, '/Users/mac/yellow_phoenix')
from yp_bridge import RustBridge, FloatHNSW
from sentence_transformers import SentenceTransformer

SAVE_PATH = "data/float_hnsw_arxiv1m_m16.bin"

print("Loading embeddings...")
embs = np.load("data/paper_embeddings_unified.npy", mmap_mode='r').astype(np.float32)
n_total, dim = embs.shape

print("Loading FloatHNSW index...")
rust = RustBridge()
h = FloatHNSW(rust, path=SAVE_PATH)
print(f"  {h.count():,} nodes")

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

print("Computing exact ground truth...")
gt = [np.argsort(-(embs @ qv))[:10] for qv in qvecs]

results = []
print("\nSweeping ef...")
print(f"{'ef':<8} {'P50 (ms)':<12} {'P99 (ms)':<12} {'R@10':<10}")
print("-" * 50)
for ef in [32, 64, 128, 256, 512, 1024]:
    h.set_ef(ef)
    latencies = []
    recalls = []
    for qv, g in zip(qvecs, gt):
        t0 = time.perf_counter()
        res = h.search(qv, k=10)
        latencies.append((time.perf_counter() - t0) * 1000)
        pred = [int(r[0]) for r in res]
        recalls.append(len(set(pred) & set(g)) / 10)
    p50 = np.median(latencies)
    p99 = np.percentile(latencies, 99)
    r10 = np.mean(recalls) * 100
    results.append({"ef": ef, "p50_ms": float(p50), "p99_ms": float(p99), "r10": float(r10)})
    print(f"{ef:<8} {p50:<12.2f} {p99:<12.2f} {r10:<10.1f}")

with open("float_hnsw_1m_pareto.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved to float_hnsw_1m_pareto.json")
