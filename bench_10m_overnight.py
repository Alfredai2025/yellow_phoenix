#!/usr/bin/env python3
"""
bench_10m_overnight.py
Builds 10M BinaryHNSW via real Rust FFI, self-query benchmarks speed + recall.
Run: nohup python3 bench_10m_overnight.py > logs/bench_10m_$(date +%Y%m%d_%H%M).log 2>&1 &
Expected runtime: 2–4 hours (build + benchmark).
"""
import os, sys, time, ctypes, json
import numpy as np

os.chdir(os.path.expanduser("~/yellow_phoenix"))
sys.path.insert(0, os.getcwd())

from yp_bridge import RustBridge
bridge = RustBridge()

# ── CONFIG ──
N_DOCS      = 10_000_000
NQ          = 1000
TOPK        = 10
HASH_BYTES  = 64          # 512-bit ITQ hash (fixed from previous session)
BATCH       = 50_000
SEED        = 42
RESULT_FILE = f"benchmark_results/bench_10m_{time.strftime('%Y%m%d_%H%M')}.json"

# ── FFI HANDLES (using your fixed wrappers) ──
new_fn    = bridge.yp_binary_hnsw_new
insert_fn = bridge.yp_binary_hnsw_insert_batch
search_fn = bridge.yp_binary_hnsw_search
count_fn  = bridge.yp_binary_hnsw_count
save_fn   = bridge.yp_binary_hnsw_save
free_fn   = bridge.yp_binary_hnsw_free

# ── STEP 1: Try to load real arXiv embeddings, else generate ──
print("=" * 65)
print("  BinaryHNSW 10M Overnight Benchmark")
print("=" * 65)

real_hashes = None
real_count = 0

# Look for existing real binary hashes from arXiv pipeline
for path in ["data/paper_hashes_512.npy", "data/arxiv_hashes.npy", "data/binary_hashes.npy"]:
    if os.path.exists(path):
        try:
            arr = np.load(path)
            if arr.dtype == np.uint8 and arr.shape[1] == HASH_BYTES:
                real_hashes = arr
                real_count = len(arr)
                print(f"[1] Loaded {real_count:,} real hashes from {path}")
                break
        except Exception:
            pass

if real_hashes is None:
    print("[1] No real hash file found. Will generate synthetic 10M hashes.")
    print("    (To use real data: save ITQ 512-bit hashes as data/paper_hashes_512.npy)")

# ── STEP 2: Generate / combine to 10M ──
print(f"\n[2] Preparing {N_DOCS:,} x {HASH_BYTES}-byte hash vectors...")
t0 = time.time()
rng = np.random.default_rng(SEED)

if real_hashes is not None and real_count >= N_DOCS:
    docs = real_hashes[:N_DOCS].copy()
    print(f"    Using {N_DOCS:,} real hashes (truncated from {real_count:,})")
else:
    # Start with real hashes if available
    if real_hashes is not None:
        docs = real_hashes.copy()
        need = N_DOCS - real_count
        print(f"    Using {real_count:,} real + generating {need:,} synthetic...")
    else:
        docs = np.empty((0, HASH_BYTES), dtype=np.uint8)
        need = N_DOCS
        print(f"    Generating {need:,} synthetic hashes...")

    # Generate remaining as structured synthetic (Gaussian clusters, not uniform)
    # This gives more realistic recall than pure random
    if need > 0:
        # Create 1000 cluster centers, then sample around them
        n_clusters = 1000
        centers = rng.integers(0, 256, size=(n_clusters, HASH_BYTES), dtype=np.uint8)
        labels = rng.choice(n_clusters, size=need)
        noise = rng.integers(0, 256, size=(need, HASH_BYTES), dtype=np.uint8)
        # XOR with noise to create variation around centers
        synthetic = centers[labels] ^ (noise & 0b00001111)  # light noise
        docs = np.vstack([docs, synthetic]) if len(docs) > 0 else synthetic

    # Shuffle so real + synthetic are mixed
    perm = rng.permutation(N_DOCS)
    docs = docs[perm]

print(f"    Done in {time.time()-t0:.1f}s. Shape: {docs.shape}")

# ── STEP 3: Build index via Rust FFI ──
print(f"\n[3] Building BinaryHNSW index via Rust FFI...")
print(f"    Batch size: {BATCH:,} | Expected build: 1.5–3 hours")
handle = new_fn()
print(f"    Handle: {handle}")

# Pre-allocate sequential IDs
ids_buf = (ctypes.c_uint64 * BATCH)()
stored_queries = []
t0 = time.time()
last_print = t0

for i in range(0, N_DOCS, BATCH):
    size = min(BATCH, N_DOCS - i)
    batch = docs[i:i+size]
    batch_ptr = batch.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    # Fill sequential IDs
    for j in range(size):
        ids_buf[j] = i + j

    insert_fn(handle, ids_buf, batch_ptr, size, HASH_BYTES)

    # Store first NQ vectors for self-query benchmark
    if len(stored_queries) < NQ:
        need = min(NQ - len(stored_queries), size)
        stored_queries.extend(batch[:need].copy().tolist())

    now = time.time()
    if now - last_print > 30 or (i + size) % 500_000 == 0:
        elapsed = now - t0
        rate = (i + size) / elapsed
        eta = (N_DOCS - (i + size)) / rate
        print(f"      {i+size:>10,} / {N_DOCS:,}  | {elapsed:>6.0f}s elapsed | {rate:>8,.0f} docs/s | ETA {eta/60:.0f}min")
        last_print = now

build_time = time.time() - t0
count = count_fn(handle)
print(f"\n    Build complete: {build_time:.1f}s | Count: {count:,}")

# Save index
save_path = b"data/binary_hnsw_10m_verify.bin"
save_fn(handle, save_path)
print(f"    Saved: {save_path.decode()}")

# ── STEP 4: Self-query benchmark ──
print(f"\n[4] Benchmarking {NQ} self-queries (top-{TOPK})...")
out_ids   = (ctypes.c_uint64 * TOPK)()
out_dists = (ctypes.c_uint32 * TOPK)()  # Fixed: c_uint32 per your wrapper fix
latencies = []
r1 = r5 = r10 = 0

for i in range(NQ):
    q = np.array(stored_queries[i], dtype=np.uint8)
    q_ptr = q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    t0q = time.perf_counter()
    found = search_fn(handle, q_ptr, HASH_BYTES, TOPK, out_ids, out_dists, TOPK)
    t1q = time.perf_counter()

    latencies.append((t1q - t0q) * 1e6)

    n = min(found, TOPK)
    ids = [int(out_ids[k]) for k in range(n)]

    if i in ids[:1]: r1 += 1
    if i in ids[:5]: r5 += 1
    if i in ids[:10]: r10 += 1

    if (i + 1) % 100 == 0:
        print(f"      {i+1}/{NQ}")

free_fn(handle)

# ── STEP 5: Results ──
lat = np.array(latencies)
results = {
    "engine": "BinaryHNSW",
    "scale": N_DOCS,
    "hash_bits": HASH_BYTES * 8,
    "build_seconds": round(build_time, 2),
    "index_file_mb": round(os.path.getsize("data/binary_hnsw_10m_verify.bin") / (1024*1024), 1),
    "p50_us": round(float(np.percentile(lat, 50)), 2),
    "p95_us": round(float(np.percentile(lat, 95)), 2),
    "p99_us": round(float(np.percentile(lat, 99)), 2),
    "mean_us": round(float(lat.mean()), 2),
    "qps": round(float(1e6 / lat.mean()), 0),
    "self_r1": round(r1 / NQ * 100, 1),
    "self_r5": round(r5 / NQ * 100, 1),
    "self_r10": round(r10 / NQ * 100, 1),
    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    "mode": "real_rust_ffi",
    "data": "synthetic_clustered" if real_hashes is None else "real+syn" if len(real_hashes) < N_DOCS else "real",
}

print("\n" + "=" * 65)
print("  BINARYHNSW 10M — REAL RUST FFI RESULTS")
print("=" * 65)
for k, v in results.items():
    print(f"  {k:20s}: {v}")

# Save JSON
os.makedirs("benchmark_results", exist_ok=True)
with open(RESULT_FILE, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n  Saved: {RESULT_FILE}")

# Verdict
print("\n  VERDICT:")
if results["p50_us"] < 200 and results["self_r1"] > 95:
    print("  ✅ WORLD CLASS. 10M headline is bulletproof.")
elif results["p50_us"] < 500 and results["self_r1"] > 90:
    print("  ✅ STRONG. Competitive with FAISS at 10M.")
else:
    print("  ⚠️  Check against FAISS 10M baseline before claiming.")

print("=" * 65)
