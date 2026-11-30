#!/usr/bin/env python3
"""
Benchmark UniversalEncoder providers vs PyTorch on this machine.

Usage:
    python3 benchmark_encoder_providers.py
"""
import time
import numpy as np
from sentence_transformers import SentenceTransformer
from universal_encoder import UniversalEncoder


def benchmark_encoder(encoder, name: str, n: int = 20):
    """Benchmark single-query encoding latency."""
    queries = [
        "machine learning",
        "neural networks",
        "deep learning",
        "natural language processing",
        "computer vision",
    ]

    # Warm-up
    if name == "PyTorch":
        _ = encoder.encode("warm up", normalize_embeddings=True)
    else:
        _ = encoder.encode_single("warm up")

    times = []
    for i in range(n):
        q = queries[i % len(queries)]
        t0 = time.perf_counter()
        if name == "PyTorch":
            _ = encoder.encode(q, normalize_embeddings=True)
        else:
            _ = encoder.encode_single(q)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    times.sort()
    return {
        "p50": times[int(n * 0.50)],
        "p95": times[int(n * 0.95)],
        "p99": times[int(n * 0.99)],
        "min": times[0],
        "max": times[-1],
    }


def main():
    print("[+] Loading PyTorch baseline...")
    torch_enc = SentenceTransformer("models/all-MiniLM-L6-v2")

    print("[+] Loading ONNX CoreML...")
    onnx_coreml = UniversalEncoder("models/minilm_onnx_fp32", providers=["CoreMLExecutionProvider", "CPUExecutionProvider"])

    print("[+] Loading ONNX CPU-only...")
    onnx_cpu = UniversalEncoder("models/minilm_onnx_fp32", providers=["CPUExecutionProvider"])

    configs = [
        (torch_enc, "PyTorch"),
        (onnx_coreml, "ONNX CoreML"),
        (onnx_cpu, "ONNX CPU"),
    ]

    print("\n" + "=" * 60)
    print("ENCODER PROVIDER BENCHMARK")
    print("=" * 60)
    for encoder, name in configs:
        stats = benchmark_encoder(encoder, name, n=20)
        print(f"\n{name}:")
        for k, v in stats.items():
            print(f"  {k:6s}: {v:6.2f} ms")

    # Accuracy check
    torch_emb = torch_enc.encode("machine learning", normalize_embeddings=True)
    coreml_emb = onnx_coreml.encode_single("machine learning")
    cpu_emb = onnx_cpu.encode_single("machine learning")
    print("\n" + "=" * 60)
    print(f"Accuracy vs PyTorch:")
    print(f"  CoreML max diff: {abs(torch_emb - coreml_emb).max():.2e}")
    print(f"  CPU    max diff: {abs(torch_emb - cpu_emb).max():.2e}")
    print("=" * 60)


if __name__ == "__main__":
    main()
