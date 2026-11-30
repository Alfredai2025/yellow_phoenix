#!/usr/bin/env python3
"""Python wrapper for the Intelligent Shard Manager (ISM) v0.3."""

import array
import ctypes
import json
import os
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DYLIB = ROOT / "target" / "release" / "libpams.dylib"
LEARNED_PATH = ROOT / "data" / "ism_learned.json"

_LIB = ctypes.CDLL(str(DYLIB))

_LIB.yp_ism_init.argtypes = []
_LIB.yp_ism_init.restype = ctypes.c_int

_LIB.yp_ism_build.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_uint,
]
_LIB.yp_ism_build.restype = ctypes.c_int

_LIB.yp_ism_build_flat.argtypes = [
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_uint,
]
_LIB.yp_ism_build_flat.restype = ctypes.c_int

_LIB.yp_ism_build_with_watchdog_flat.argtypes = [
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_uint,
]
_LIB.yp_ism_build_with_watchdog_flat.restype = ctypes.c_int

_LIB.yp_ism_build_from_file.argtypes = [
    ctypes.c_char_p,
    ctypes.c_uint,
    ctypes.c_uint,
    ctypes.c_int,
]
_LIB.yp_ism_build_from_file.restype = ctypes.c_int

_LIB.yp_ism_watchdog_status.argtypes = []
_LIB.yp_ism_watchdog_status.restype = ctypes.c_void_p

_LIB.yp_ism_query.argtypes = [ctypes.c_uint64]
_LIB.yp_ism_query.restype = ctypes.c_void_p

_LIB.yp_ism_status.argtypes = []
_LIB.yp_ism_status.restype = ctypes.c_void_p

_LIB.yp_ism_free_string.argtypes = [ctypes.c_void_p]
_LIB.yp_ism_free_string.restype = None


def _free_string(ptr):
    if ptr:
        _LIB.yp_ism_free_string(ptr)


def _read_json_ptr(ptr):
    try:
        val = ctypes.cast(ptr, ctypes.c_char_p).value
        return json.loads(val.decode("utf-8")) if val else None
    finally:
        _free_string(ptr)


def _load_learned():
    if LEARNED_PATH.exists():
        try:
            return json.loads(LEARNED_PATH.read_text())
        except Exception:
            pass
    return None


print("🧩 Intelligent Shard Manager (ISM) v0.3 loaded")
print(f"   dylib: {DYLIB}")
_learnt = _load_learned()
if _learnt:
    print(f"   learned params: {_learnt}")


def _as_u64_array(ids):
    """Return a ctypes uint64 array backed by the input if possible."""
    n = len(ids)
    if isinstance(ids, array.array) and ids.typecode == "Q":
        return (ctypes.c_uint64 * n).from_buffer(ids)
    if isinstance(ids, bytearray) and len(ids) == n * 8:
        return (ctypes.c_uint64 * n).from_buffer(ids)
    return (ctypes.c_uint64 * n)(*ids)


def _as_u8_buffer(buf):
    """Return a ctypes uint8 array backed by the input bytes/bytearray."""
    if isinstance(buf, (bytes, bytearray)):
        return (ctypes.c_uint8 * len(buf)).from_buffer_copy(buf)
    return (ctypes.c_uint8 * len(buf))(*buf)


def pack_records(ids, hashes):
    """Pack (id, 32-byte hash) pairs into the FFI byte layout."""
    if len(ids) != len(hashes):
        raise ValueError("ids and hashes must have same length")
    buf = bytearray()
    for cid, h in zip(ids, hashes):
        if len(h) != 32:
            raise ValueError("each hash must be 32 bytes")
        buf.extend(cid.to_bytes(8, "little"))
        buf.extend(h)
    return bytes(buf)


def init():
    """Initialise (or reset) the global ISM singleton."""
    rc = _LIB.yp_ism_init()
    if rc != 0:
        raise RuntimeError(f"yp_ism_init failed: {rc}")
    return True


def _do_build(ids, hashes, use_watchdog=False):
    n = len(ids)
    flat = isinstance(hashes, (bytes, bytearray, memoryview)) and len(hashes) == n * 32
    if flat:
        ids_arr = _as_u64_array(ids)
        hash_arr = _as_u8_buffer(hashes)
        if use_watchdog:
            rc = _LIB.yp_ism_build_with_watchdog_flat(ids_arr, hash_arr, n)
        else:
            rc = _LIB.yp_ism_build_flat(ids_arr, hash_arr, n)
    else:
        packed = pack_records(ids, hashes)
        arr = _as_u8_buffer(packed)
        if use_watchdog:
            # Watchdog path only supports flat arrays.
            raise ValueError("watchdog build requires a flat bytes/bytearray of hashes")
        rc = _LIB.yp_ism_build(arr, n)
    if rc == -3:
        advice = watchdog_status().get("advice", "")
        raise RuntimeError(f"Build killed by watchdog.\n{advice}")
    if rc != 0:
        raise RuntimeError(f"yp_ism_build failed: {rc}")


def build(ids, hashes):
    """Build ISM from ids and 32-byte hashes.

    `hashes` may be either a list of 32-byte objects or a flat bytes/bytearray
    of length len(ids)*32. The flat path is memory-efficient and recommended
    for large corpora.
    """
    _do_build(ids, hashes, use_watchdog=False)
    status()
    return True


def build_with_watchdog(ids, hashes):
    """Build ISM with the intelligent watchdog monitoring for stalls."""
    _do_build(ids, hashes, use_watchdog=True)
    status()
    return True


def build_from_file(path, hash_len=32, sequential=True):
    """Build ISM from a memory-mapped file of fixed-size records.

    Each record is 8 bytes little-endian id + `hash_len` hash bytes.
    The file size must be an exact multiple of the record size.
    For RAM-constrained 100M+ builds, set `sequential=True` to avoid
    concurrent allocation pressure.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    record_size = 8 + hash_len
    file_size = path.stat().st_size
    if file_size % record_size != 0:
        raise ValueError(
            f"file size {file_size} is not a multiple of record size {record_size}"
        )
    n = file_size // record_size
    c_path = ctypes.c_char_p(os.fsencode(path))
    rc = _LIB.yp_ism_build_from_file(c_path, n, hash_len, 1 if sequential else 0)
    if rc != 0:
        raise RuntimeError(f"yp_ism_build_from_file failed: {rc}")
    status()
    return True


def watchdog_status():
    """Return the last watchdog advice, if any."""
    ptr = _LIB.yp_ism_watchdog_status()
    return _read_json_ptr(ptr)


def build_from_pairs(pairs):
    """Build from a list of (id, hash_bytes) tuples."""
    ids, hashes = zip(*pairs) if pairs else ([], [])
    return build(list(ids), list(hashes))


def query(cell_id):
    """Query by cell id; returns a list of match dicts."""
    ptr = _LIB.yp_ism_query(cell_id)
    return _read_json_ptr(ptr)


def status():
    """Return JSON status dict and persist learned params."""
    ptr = _LIB.yp_ism_status()
    info = _read_json_ptr(ptr)
    if info and "learned" in info:
        LEARNED_PATH.parent.mkdir(parents=True, exist_ok=True)
        LEARNED_PATH.write_text(json.dumps(info["learned"], indent=2))
    return info


def _generate_flat_paps(n):
    """Generate n sequential ids and a flat bytearray of 32-byte hashes."""
    ids = array.array("Q", range(n))
    rng = random.Random(42)
    hashes = bytearray(rng.randbytes(n * 32))
    return ids, hashes


def _write_flat_records_file(n, path, chunk=1_000_000, hash_len=32):
    """Write n deterministic (id, hash) records to `path` in chunks."""
    path = Path(path)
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


def benchmark(n_papers, n_queries=1000, file_threshold=50_000_000):
    """Benchmark build + query for n papers.

    Builds below `file_threshold` use the in-memory watchdog path.
    Builds at or above the threshold stream records through a temporary
    memory-mapped file to stay inside the 19 GB Mac RAM budget.
    """
    print(f"\n🔄 ISM benchmark: {n_papers:,} papers, {n_queries} queries")
    use_file = n_papers >= file_threshold
    tmp_path = None
    if use_file:
        tmp_path = Path(f"/tmp/yp_ism_benchmark_{n_papers}.bin")
        print(f"   large-scale build → streaming to {tmp_path}")
        _write_flat_records_file(n_papers, tmp_path)
    else:
        ids, hashes = _generate_flat_paps(n_papers)

    init()
    t0 = time.perf_counter()
    try:
        if use_file:
            # Sequential file build avoids the concurrent allocation pressure
            # that pushes the Python in-memory path into swap on a 19 GB Mac.
            build_from_file(tmp_path, hash_len=32, sequential=True)
        else:
            build_with_watchdog(ids, hashes)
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
    return result


if __name__ == "__main__":
    import sys

    init()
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
        # Small smoke test.
        ids, hashes = _generate_flat_paps(1000)
        build(ids, hashes)
        print("status:", status())
        print("query 42:", query(42))
