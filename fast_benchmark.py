#!/usr/bin/env python3
"""
FAST PATH BENCHMARK — ITQ Hamming Scan
Measures the actual ~49µs path:
  1. Load ITQ hashes via mmap (instant)
  2. Encode query with MiniLM (~50-100ms — NOT the 49µs part)
  3. Hamming distance scan via numpy POPCNT (~49µs for 1M vectors)
"""
import sys
import time
import json
import os

YP_ROOT = os.path.expanduser("~/yellow_phoenix")
os.chdir(YP_ROOT)
sys.path.insert(0, YP_ROOT)

def benchmark_itq_fast_path():
    import numpy as np
    import yp_bridge
    from sentence_transformers import SentenceTransformer
    
    # Step 1: Load ITQ data (mmap, should be instant)
    t0 = time.perf_counter()
    yp_bridge._load_itq_search()
    t_load = time.perf_counter()
    
    itq_hashes = yp_bridge._ITQ_HASHES
    itq_pids = yp_bridge._ITQ_PIDS
    itq_titles = yp_bridge._ITQ_TITLES
    itq_proj = yp_bridge._ITQ_PROJ
    itq_mean = yp_bridge._ITQ_MEAN
    minilm_path = yp_bridge.MINILM_PATH
    
    n_hashes = len(itq_hashes) if itq_hashes is not None else 0
    print(f"[ITQ] Loaded {n_hashes:,} hashes in {(t_load-t0)*1000:.2f} ms")
    
    if n_hashes == 0:
        print("ERROR: No ITQ hashes loaded.")
        return
    
    queries = [
        "attention mechanism in neural networks",
        "graph neural networks",
        "transformer architecture",
        "reinforcement learning",
        "diffusion models",
    ]
    
    # Load MiniLM once
    t_minilm0 = time.perf_counter()
    model = SentenceTransformer(minilm_path, device='cpu', local_files_only=True)
    t_minilm1 = time.perf_counter()
    print(f"[MiniLM] Loaded in {(t_minilm1-t_minilm0)*1000:.2f} ms")
    
    print()
    print("=" * 70)
    print("COLD-START QUERY BENCHMARK (fresh encode + Hamming scan)")
    print("=" * 70)
    
    results = []
    for q in queries:
        t_start = time.perf_counter()
        
        # Encode query (MiniLM) — THIS is the slow part (~50-100ms)
        emb = model.encode([q], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)[0].astype(np.float32)
        emb = emb / (np.linalg.norm(emb) + 1e-8)
        t_encode = time.perf_counter()
        
        # ITQ hash
        X = emb - itq_mean
        h = np.packbits((X @ itq_proj) >= 0, axis=0)
        t_hash = time.perf_counter()
        
        # Hamming distance scan — THIS is the fast part (~49µs)
        dists = np.unpackbits(h ^ itq_hashes, axis=1).sum(axis=1)
        t_scan = time.perf_counter()
        
        # Get top-10
        top_idx = np.argsort(dists)[:10]
        t_sort = time.perf_counter()
        
        encode_ms = (t_encode - t_start) * 1000
        hash_ms = (t_hash - t_encode) * 1000
        scan_ms = (t_scan - t_hash) * 1000
        sort_ms = (t_sort - t_scan) * 1000
        total_ms = (t_sort - t_start) * 1000
        
        results.append({
            "query": q,
            "encode_ms": encode_ms,
            "hash_ms": hash_ms,
            "scan_ms": scan_ms,
            "sort_ms": sort_ms,
            "total_ms": total_ms,
        })
        
        print(f"Query: {q[:50]}")
        print(f"  MiniLM encode: {encode_ms:>8.3f} ms")
        print(f"  ITQ hash:      {hash_ms:>8.3f} ms")
        print(f"  Hamming scan:  {scan_ms:>8.3f} ms  <-- THE FAST PART")
        print(f"  argsort top-10:{sort_ms:>8.3f} ms")
        print(f"  TOTAL:         {total_ms:>8.3f} ms")
        print()
    
    scans = [r["scan_ms"] for r in results]
    totals = [r["total_ms"] for r in results]
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Hamming scan (1M vectors): mean={sum(scans)/len(scans):.3f}ms, P50={sorted(scans)[len(scans)//2]:.3f}ms, min={min(scans):.3f}ms")
    print(f"End-to-end (with MiniLM):  mean={sum(totals)/len(totals):.3f}ms, P50={sorted(totals)[len(totals)//2]:.3f}ms")
    print()
    print("NOTE: The 49µs claim refers to the Hamming scan ONLY.")
    print("      MiniLM encoding adds ~50-100ms per query.")
    
    with open("/Users/mac/Desktop/YP_ITQ_BENCHMARK.json", "w") as f:
        json.dump({
            "n_hashes": int(n_hashes),
            "queries": results,
            "summary": {
                "scan_mean_ms": sum(scans)/len(scans),
                "scan_p50_ms": sorted(scans)[len(scans)//2],
                "total_mean_ms": sum(totals)/len(totals),
            }
        }, f, indent=2)
    print("Results saved to /Users/mac/Desktop/YP_ITQ_BENCHMARK.json")

if __name__ == "__main__":
    benchmark_itq_fast_path()
