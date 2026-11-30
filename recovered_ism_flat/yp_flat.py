#!/usr/bin/env python3
"""Python wrapper for Flat Array v0.4 — O(1) query by sequential cell ID."""

import array
import ctypes
import json
import os
import random
import time
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent
DYLIB = ROOT / "target" / "release" / "libpams.dylib"

_LIB = ctypes.CDLL(str(DYLIB))

_LIB.yp_flat_init.argtypes = []
_LIB.yp_flat_init.restype = ctypes.c_int

_LIB.yp_flat_build_from_file.argtypes = [ctypes.c_char_p, ctypes.c_uint]
_LIB.yp_flat_build_from_file.restype = ctypes.c_int

_LIB.yp_flat_query.argtypes = [ctypes.c_uint64]
_LIB.yp_flat_query.restype = ctypes.c_void_p

_LIB.yp_flat_query_batch.argtypes = [
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_uint,
]
_LIB.yp_flat_query_batch.restype = ctypes.c_void_p

_LIB.yp_flat_stats.argtypes = []
_LIB.yp_flat_stats.restype = ctypes.c_void_p

_LIB.yp_flat_health.argtypes = []
_LIB.yp_flat_health.restype = ctypes.c_void_p

_LIB.yp_flat_persist.argtypes = [ctypes.c_char_p]
_LIB.yp_flat_persist.restype = ctypes.c_int

_LIB.yp_flat_free_string.argtypes = [ctypes.c_void_p]
_LIB.yp_flat_free_string.restype = None


def _free_string(ptr):
    if ptr:
        _LIB.yp_flat_free_string(ptr)


def _read_string_ptr(ptr):
    try:
        val = ctypes.cast(ptr, ctypes.c_char_p).value
        return val.decode("utf-8") if val else None
    finally:
        _free_string(ptr)


def _read_json_ptr(ptr):
    s = _read_string_ptr(ptr)
    return json.loads(s) if s else None


def _as_u64_array(ids):
    n = len(ids)
    if isinstance(ids, array.array) and ids.typecode == "Q":
        return (ctypes.c_uint64 * n).from_buffer(ids)
    return (ctypes.c_uint64 * n)(*ids)


print("📊 Flat Array v0.4 loaded")
print(f"   dylib: {DYLIB}")


def init():
    """Initialise (or reset) the global flat array singleton."""
    rc = _LIB.yp_flat_init()
    if rc != 0:
        raise RuntimeError(f"yp_flat_init failed: {rc}")
    return True


def build_from_file(path: str, n: int):
    """Build the flat array from a file of fixed-size records."""
    c_path = ctypes.c_char_p(os.fsencode(path))
    rc = _LIB.yp_flat_build_from_file(c_path, n)
    if rc != 0:
        raise RuntimeError(f"yp_flat_build_from_file failed with code {rc}")
    return True


def query(cell_id: int) -> Optional[str]:
    """Query a single cell id; returns hex hash or None."""
    ptr = _LIB.yp_flat_query(cell_id)
    s = _read_string_ptr(ptr)
    if s is None or s == "null":
        return None
    return s


def query_batch(cell_ids: List[int]) -> List[Optional[str]]:
    """Query a batch of cell ids."""
    arr = _as_u64_array(cell_ids)
    ptr = _LIB.yp_flat_query_batch(arr, len(cell_ids))
    return _read_json_ptr(ptr)


def stats():
    """Return query stats and memory usage."""
    ptr = _LIB.yp_flat_stats()
    return _read_json_ptr(ptr)


def health():
    """Return health report."""
    ptr = _LIB.yp_flat_health()
    return _read_json_ptr(ptr)


def persist(path: str):
    """Atomically persist the current flat array to disk."""
    c_path = ctypes.c_char_p(os.fsencode(path))
    rc = _LIB.yp_flat_persist(c_path)
    if rc != 0:
        raise RuntimeError(f"yp_flat_persist failed with code {rc}")
    return True


def status():
    """Combined status (stats + health)."""
    return {"stats": stats(), "health": health()}


def metrics():
    """Return Prometheus-compatible metrics text."""
    s = stats()
    if not s or "error" in s:
        return ""
    lines = [
        "# TYPE yp_flat_queries_total counter",
        f"yp_flat_queries_total {s.get('hits', 0) + s.get('misses', 0)}",
        "# TYPE yp_flat_hits_total counter",
        f"yp_flat_hits_total {s.get('hits', 0)}",
        "# TYPE yp_flat_misses_total counter",
        f"yp_flat_misses_total {s.get('misses', 0)}",
        "# TYPE yp_flat_query_latency_seconds gauge",
        f"yp_flat_query_latency_seconds {s.get('avg_time_ns', 0) / 1e9:.9f}",
        "# TYPE yp_flat_memory_bytes gauge",
        f"yp_flat_memory_bytes {s.get('memory_bytes', 0)}",
    ]
    return "\n".join(lines)


def _write_flat_records_file(n: int, path: Path, chunk: int = 1_000_000, hash_len: int = 32):
    """Write n deterministic (id, hash) records to `path` in chunks."""
    rng = random.Random(42)
    written = 0
    with path.open("wb") as f:
        while written < n:
            end = min(written + chunk, n)
            count = end - written
            ids = array.array("Q", range(written, end))
            f.write(ids.tobytes())
            f.write(rng.randbytes(count * hash_len))
            written = end
    return path


def benchmark(n_papers: int, n_queries: int = 1000, tmp_path: Optional[str] = None):
    """Benchmark build + query for n papers.

    Records are streamed to a temp file and built via the memory-mapped
    file path to keep RAM usage low.
    """
    print(f"\n🔄 Flat Array benchmark: {n_papers:,} papers, {n_queries} queries")
    path = Path(tmp_path) if tmp_path else Path(f"/tmp/yp_flat_benchmark_{n_papers}.bin")
    print(f"   streaming records to {path}")
    _write_flat_records_file(n_papers, path)

    init()
    t0 = time.perf_counter()
    try:
        build_from_file(str(path), n_papers)
    except RuntimeError as e:
        print(str(e))
        return {"error": str(e)}
    build_s = time.perf_counter() - t0

    rng = random.Random(7)
    sample_ids = [rng.randint(0, n_papers - 1) for _ in range(n_queries)]
    latencies = []
    for cid in sample_ids:
        tq0 = time.perf_counter()
        query(cid)
        latencies.append((time.perf_counter() - tq0) * 1_000_000)

    latencies.sort()
    p50 = latencies[len(latencies) // 2]
    p99 = latencies[int(len(latencies) * 0.99)]

    result = {
        "n_papers": n_papers,
        "build_s": round(build_s, 2),
        "insert_rate": round(n_papers / build_s, 0) if build_s > 0 else 0,
        "n_queries": n_queries,
        "p50_us": round(p50, 2),
        "p99_us": round(p99, 2),
    }
    print(json.dumps(result, indent=2))
    print("health:", health())
    cgt_log_benchmark(result, conjecture_id="baseline")
    return result


def cgt_log_benchmark(result: dict, conjecture_id: str = "baseline"):
    """Auto-write benchmark results to CGT log directory for daemon pickup."""
    from datetime import datetime

    log_dir = Path("logs/cgt")
    log_dir.mkdir(parents=True, exist_ok=True)

    entry = {
        "timestamp": datetime.now().isoformat(),
        "conjecture_id": conjecture_id,
        "component": "flat_array_v04",
        "baseline": result.get("n_papers") == 200_000_000,
        **result
    }

    # Write to daily log
    date_str = datetime.now().strftime("%Y%m%d")
    log_file = log_dir / f"flat_array_{date_str}.jsonl"
    with open(log_file, "a") as f:
        f.write(json.dumps(entry) + "\n")

    # Update baseline if this IS the baseline
    if conjecture_id == "baseline":
        baseline_file = log_dir / "flat_array_baseline.json"
        with open(baseline_file, "w") as f:
            json.dump(entry, f, indent=2)

    print(f"   [CGT] logged to {log_file}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--benchmark":
        scale = sys.argv[2] if len(sys.argv) > 2 else "1M"
        n = {
            "1M": 1_000_000,
            "10M": 10_000_000,
            "50M": 50_000_000,
            "100M": 100_000_000,
            "200M": 200_000_000,
        }.get(scale, 1_000_000)
        benchmark(n)
    else:
        # Small smoke test: build from a temp file of 10k records.
        init()
        path = Path("/tmp/yp_flat_smoke.bin")
        _write_flat_records_file(10_000, path)
        build_from_file(str(path), 10_000)
        print("status:", status())
        print("query 42:", query(42))
