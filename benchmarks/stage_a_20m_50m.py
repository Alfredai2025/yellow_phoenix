#!/usr/bin/env python3
"""
Stage A benchmark: 20M FULL_RAM, then 50M HYBRID.

Live reporting every 10% during generation/load and every 100 queries.
Uses the existing yp_unified_mesh path (512-bit PAPs) so the numbers reflect
what the full engine actually does.
"""
import argparse
import ctypes
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
YP = str(ROOT)
sys.path.insert(0, YP)

import yp_guardian

BATCH_SIZE = 1000
N_QUERY = 1000
PAP_BYTES = 32  # 256-bit PAP used by yp_unified_mesh


def find_dylib():
    for p in [
        f"{YP}/target/release/libpams.dylib",
        f"{YP}/target/debug/libpams.dylib",
    ]:
        if os.path.exists(p):
            return p
    found = glob.glob(f"{YP}/**/libpams.dylib", recursive=True)
    return found[0] if found else None


def load_lib():
    dylib = find_dylib()
    if not dylib:
        print("❌ libpams.dylib not found")
        sys.exit(1)
    print(f"✅ dylib: {dylib}")
    return ctypes.CDLL(dylib)


def guardian_status_line():
    try:
        s = yp_guardian.status()
        return (
            f"mode={s.get('mode', '?')} "
            f"budget={s.get('budget_gb', 0):.2f}GB "
            f"avail_ram={s.get('available_ram_gb', 0):.1f}GB "
            f"thermal={s.get('thermal', '?')}"
        )
    except Exception as exc:
        return f"guardian unavailable: {exc}"


def generate_paps(path: Path, count: int):
    print(f"\n🔄 Generating {count:,} synthetic PAPs ({count * PAP_BYTES / 1e9:.2f} GB) → {path}")
    rng = np.random.default_rng(seed=42)
    chunk = 1_000_000
    start = time.perf_counter()
    with open(path, "wb") as f:
        written = 0
        while written < count:
            batch_count = min(chunk, count - written)
            data = rng.integers(0, 256, size=(batch_count, PAP_BYTES), dtype=np.uint8)
            f.write(data.tobytes())
            written += batch_count
            elapsed = time.perf_counter() - start
            pct = written / count * 100
            mbps = (written * PAP_BYTES / 1e6) / elapsed if elapsed > 0 else 0
            eta = (count - written) / (written / elapsed) if elapsed > 0 and written > 0 else 0
            print(
                f"  Generated {written:,}/{count:,} ({pct:.0f}%) | "
                f"elapsed {elapsed:.1f}s | ETA {eta:.1f}s | {mbps:.1f} MB/s | {guardian_status_line()}",
                flush=True,
            )
    elapsed = time.perf_counter() - start
    print(f"✅ Generation done in {elapsed:.1f}s ({count * PAP_BYTES / elapsed / 1e6:.1f} MB/s)")
    return elapsed


def load_stage(lib, handle, path: Path, count: int):
    print(f"\n🔄 Loading {count:,} papers into yp_unified_mesh...")
    insert = lib.yp_unified_mesh_insert_batch
    insert.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_size_t,
    ]
    insert.restype = ctypes.c_int

    build_start = time.perf_counter()
    inserted = 0

    with open(path, "rb") as f:
        while inserted < count:
            batch_count = min(BATCH_SIZE, count - inserted)
            raw = f.read(batch_count * PAP_BYTES)
            if len(raw) < batch_count * PAP_BYTES:
                print(f"  ⚠️ short read at {inserted}")
                break
            titles = []
            hashes = []
            for i in range(batch_count):
                pap = raw[i * PAP_BYTES : (i + 1) * PAP_BYTES]
                titles.append(f"pap_{inserted + i}".encode("utf-8"))
                hashes.append(pap.hex().encode("utf-8"))
            t_ptrs = (ctypes.c_char_p * batch_count)(*titles)
            h_ptrs = (ctypes.c_char_p * batch_count)(*hashes)
            rc = insert(handle, t_ptrs, h_ptrs, batch_count)
            if rc != 0:
                print(f"  ❌ Insert failed at {inserted}: rc={rc}")
                break
            inserted += batch_count
            if inserted % max(1, count // 10) == 0 or inserted == count:
                elapsed = time.perf_counter() - build_start
                pct = inserted / count * 100
                print(
                    f"  Loaded {inserted:,}/{count:,} ({pct:.0f}%) | "
                    f"elapsed {elapsed:.1f}s | {guardian_status_line()}",
                    flush=True,
                )

    build_time = time.perf_counter() - build_start
    print(f"✅ Loaded {inserted:,} papers in {build_time:.1f}s ({inserted/build_time:,.0f}/s)")
    return inserted, build_time


def sample_query_hashes(path: Path, count: int, n_query: int):
    rng = np.random.default_rng(seed=123)
    indices = rng.choice(count, size=n_query, replace=False)
    hashes = []
    with open(path, "rb") as f:
        for idx in sorted(indices):
            f.seek(idx * PAP_BYTES)
            pap = f.read(PAP_BYTES)
            hashes.append(pap.hex().encode("utf-8"))
    return hashes


def benchmark_stage(lib, handle, query_hashes):
    print(f"\n🔄 Benchmarking {len(query_hashes)} queries...")
    query_fn = lib.yp_unified_mesh_query_direct
    query_fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32]
    # Use c_void_p so ctypes does NOT auto-convert to Python bytes and lose the
    # original Rust pointer. We must cast manually and free the raw pointer.
    query_fn.restype = ctypes.c_void_p

    free_s = lib.yp_free_string
    free_s.argtypes = [ctypes.c_void_p]
    free_s.restype = None

    latencies = []
    mode_changes = []
    last_mode = None
    start = time.perf_counter()
    for i, h in enumerate(query_hashes, 1):
        t0 = time.perf_counter()
        ptr = query_fn(handle, h, len(h), 1)
        t1 = time.perf_counter()
        if ptr:
            val = ctypes.cast(ptr, ctypes.c_char_p).value
            # We do not parse the JSON here; we only measure end-to-end latency.
            _ = val
            free_s(ptr)
        latencies.append((t1 - t0) * 1e6)

        if i % 100 == 0 or i == len(query_hashes):
            arr = np.array(latencies)
            p50 = np.percentile(arr, 50)
            p99 = np.percentile(arr, 99)
            try:
                mode = yp_guardian.status().get("mode", "?")
                metrics = yp_guardian.metrics()
            except Exception as exc:
                mode = "?"
                metrics = {}
            if mode != last_mode:
                mode_changes.append((i, mode))
                last_mode = mode
            print(
                f"  Query {i}/{len(query_hashes)} | P50={p50:.2f}μs | P99={p99:.2f}μs | "
                f"mode={mode} | hits={metrics.get('cache_hits', 0)} misses={metrics.get('cache_misses', 0)}",
                flush=True,
            )

    elapsed = time.perf_counter() - start
    arr = np.array(latencies)
    result = {
        "n_queries": len(latencies),
        "total_time_s": round(elapsed, 3),
        "mean_us": round(float(arr.mean()), 2),
        "p50_us": round(float(np.percentile(arr, 50)), 2),
        "p95_us": round(float(np.percentile(arr, 95)), 2),
        "p99_us": round(float(np.percentile(arr, 99)), 2),
        "mode_changes": mode_changes,
    }
    return result


def run_stage(lib, n_papers: int, outdir: Path):
    # Tell the guardian how large the working set is so its recommended mode
    # reflects the actual benchmark scale rather than defaulting to FULL_RAM.
    os.environ["YP_GUARDIAN_DATA_SIZE_BYTES"] = str(n_papers * PAP_BYTES)
    bin_path = outdir / f"yellow_{n_papers // 1_000_000}m_paps.bin"
    gen_time = generate_paps(bin_path, n_papers)

    new = lib.yp_unified_mesh_new
    new.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    new.restype = ctypes.c_void_p

    capacity = n_papers
    handle = new(capacity, capacity)
    print(f"✅ Mesh handle created (capacity={capacity:,})")

    inserted, build_time = load_stage(lib, handle, bin_path, n_papers)
    query_hashes = sample_query_hashes(bin_path, inserted, N_QUERY)
    bench = benchmark_stage(lib, handle, query_hashes)

    free_h = lib.yp_unified_mesh_free
    free_h.argtypes = [ctypes.c_void_p]
    free_h(handle)
    print(f"✅ Freed mesh handle for {n_papers:,} stage")

    # Unload data file to reclaim disk/RAM before next stage.
    try:
        bin_path.unlink()
        print(f"✅ Removed {bin_path}")
    except OSError as exc:
        print(f"⚠️ Could not remove {bin_path}: {exc}")

    return {
        "n_papers": inserted,
        "generation_time_s": round(gen_time, 2),
        "build_time_s": round(build_time, 2),
        **bench,
    }


def parse_count(s: str) -> int:
    s = s.strip().upper()
    if s.endswith("M"):
        return int(float(s[:-1]) * 1_000_000)
    if s.endswith("K"):
        return int(float(s[:-1]) * 1_000)
    return int(s)


def fmt_count(n: int) -> str:
    if n >= 1_000_000:
        return f"{n // 1_000_000}M"
    if n >= 1_000:
        return f"{n // 1_000}K"
    return str(n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default=str(ROOT / "data" / "stage_a"))
    parser.add_argument(
        "--counts",
        default="20M,50M",
        help="Comma-separated paper counts, e.g. '20M,50M,100M'",
    )
    args = parser.parse_args()

    counts = [parse_count(c) for c in args.counts.split(",")]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("STAGE SCALING: " + " → ".join(fmt_count(c) for c in counts))
    print("=" * 70)
    print(f"Initial guardian status: {guardian_status_line()}")

    lib = load_lib()

    results = {}
    for n in counts:
        label = fmt_count(n)
        results[label] = run_stage(lib, n, outdir)
        print("\n" + "=" * 70)
        print(f"STAGE: {label} results")
        print(json.dumps(results[label], indent=2))
        print("=" * 70)

    summary_path = outdir / "stage_scaling_results.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ Summary saved: {summary_path}")

    print("\n📊 Final comparison")
    print("-" * 60)
    print(f"{'Papers':>8} | {'Mode':>10} | {'P50 (μs)':>10} | {'P99 (μs)':>10} | {'Build (s)':>10}")
    print("-" * 60)
    for label, r in results.items():
        mode = r.get("mode_changes", [[None, "?"]])[-1][1] if r.get("mode_changes") else "?"
        print(
            f"{r['n_papers']:>8,} | {mode:>10} | {r['p50_us']:>10.2f} | {r['p99_us']:>10.2f} | {r['build_time_s']:>10.1f}"
        )
    print("-" * 60)


if __name__ == "__main__":
    main()
