#!/usr/bin/env python3
"""
ISM Shard-On-Demand Engine

Splits ISM flat into prefix-based shards. Query time is O(shard_size)
regardless of total corpus size.

Architecture:
  • 12-bit prefix = 4096 shards
  • 10M docs → ~2,440 docs/shard → ~176KB per shard
  • Query: extract prefix → load shard → search within shard
  • Load time: <1ms from SSD, instant if cached
  • Search within shard: ~0.3ms for 2.4K docs

Usage:
    # Build shards once
    python3 ism_shard_engine.py build --input data/ism_10m.bin --output data/ism_shards/

    # Query
    from ism_shard_engine import ShardOnDemandEngine
    e = ShardOnDemandEngine("data/ism_shards/")
    results = e.search_prefix(query_hash, top_k=10)
"""
import struct
import os
import mmap
import numpy as np
from pathlib import Path
from collections import OrderedDict
from typing import Optional, List, Tuple


# ── Shard Builder ─────────────────────────────────────────────────────

def build_shards(input_path: str, output_dir: str, prefix_bits: int = 12):
    """
    Split ISM flat binary into prefix-based shards.

    Args:
        input_path: Path to ISM flat .bin file
        output_dir: Directory to write shard files
        prefix_bits: Number of prefix bits (8, 12, or 16 recommended)
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Read header
    with open(input_path, 'rb') as f:
        magic = f.read(4)
        assert magic == b"YISM", "Bad magic"
        version = struct.unpack('<B', f.read(1))[0]
        count = struct.unpack('<Q', f.read(8))[0]
        hash_len = struct.unpack('<B', f.read(1))[0]
        assert hash_len == 64, "Only 64-byte hashes supported"

        print(f"[+] Reading {count:,} records from {input_path}")
        print(f"    Prefix bits: {prefix_bits} → {2**prefix_bits:,} shards")

        # Group by prefix
        prefix_mask = (1 << prefix_bits) - 1
        shards = {i: [] for i in range(2**prefix_bits)}

        for i in range(count):
            doc_id = struct.unpack('<Q', f.read(8))[0]
            hash_bytes = f.read(64)
            if prefix_bits <= 8:
                prefix = hash_bytes[0] & prefix_mask
            elif prefix_bits <= 16:
                prefix = (struct.unpack('>H', hash_bytes[:2])[0] >> (16 - prefix_bits)) & prefix_mask
            else:
                prefix = (struct.unpack('>I', hash_bytes[:4])[0] >> (32 - prefix_bits)) & prefix_mask

            shards[prefix].append((doc_id, hash_bytes))

        # Write shard files
        total_shards = 0
        empty_shards = 0
        for prefix, records in shards.items():
            if not records:
                empty_shards += 1
                continue

            shard_path = out_dir / f"shard_{prefix:04x}.bin"
            with open(shard_path, 'wb') as sf:
                # Mini header: count (8 bytes)
                sf.write(struct.pack('<Q', len(records)))
                for doc_id, hash_bytes in records:
                    sf.write(struct.pack('<Q', doc_id))
                    sf.write(hash_bytes)
            total_shards += 1

        # Write manifest
        manifest = {
            "prefix_bits": prefix_bits,
            "total_docs": count,
            "total_shards": total_shards,
            "empty_shards": empty_shards,
            "shard_format": "count:u64 + (doc_id:u64 + hash:64bytes)*count",
        }
        import json
        with open(out_dir / "manifest.json", 'w') as mf:
            json.dump(manifest, mf, indent=2)

        print(f"[+] Wrote {total_shards:,} shards to {output_dir}")
        print(f"    Empty shards: {empty_shards:,}")
        print(f"    Avg docs/shard: {count // max(total_shards, 1):,}")


# ── Shard Engine ──────────────────────────────────────────────────────

class ShardOnDemandEngine:
    """
    Query engine that loads shards on demand.

    Features:
      • LRU shard cache (default 32 shards)
      • Mmap for zero-copy access
      • Same search_prefix API as IsmFlatEngine
    """

    def __init__(self, shard_dir: str, prefix_bits: int = 12, cache_size: int = 32):
        self.shard_dir = Path(shard_dir)
        self.prefix_bits = prefix_bits
        self.prefix_mask = (1 << prefix_bits) - 1
        self.cache = OrderedDict()  # LRU cache: prefix -> (mmap, count)
        self.cache_size = cache_size

        # Load manifest
        manifest_path = self.shard_dir / "manifest.json"
        if manifest_path.exists():
            import json
            with open(manifest_path) as f:
                self.manifest = json.load(f)
            print(f"[ShardEngine] Loaded manifest: {self.manifest['total_docs']:,} docs, "
                  f"{self.manifest['total_shards']:,} shards")
        else:
            self.manifest = None
            print(f"[ShardEngine] No manifest found")

    def _get_prefix(self, hash_bytes: bytes) -> int:
        """Extract prefix from first bytes of hash."""
        if self.prefix_bits <= 8:
            return hash_bytes[0] & self.prefix_mask
        elif self.prefix_bits <= 16:
            return (struct.unpack('>H', hash_bytes[:2])[0] >> (16 - self.prefix_bits)) & self.prefix_mask
        else:
            return (struct.unpack('>I', hash_bytes[:4])[0] >> (32 - self.prefix_bits)) & self.prefix_mask

    def _load_shard(self, prefix: int):
        """Load shard into cache. Returns (mmap_obj, count) or (None, 0)."""
        shard_path = self.shard_dir / f"shard_{prefix:04x}.bin"
        if not shard_path.exists():
            return None, 0

        f = open(shard_path, 'rb')
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        count = struct.unpack('<Q', mm[:8])[0]
        return mm, count

    def _get_shard(self, prefix: int):
        """Get shard from cache or load from disk."""
        if prefix in self.cache:
            # Move to end (most recently used)
            self.cache.move_to_end(prefix)
            return self.cache[prefix]

        # Load from disk
        shard = self._load_shard(prefix)
        if shard[0] is None:
            return None, 0

        # Evict oldest if cache full
        if len(self.cache) >= self.cache_size:
            oldest = next(iter(self.cache))
            old_mm, _ = self.cache.pop(oldest)
            old_mm.close()

        self.cache[prefix] = shard
        return shard

    def _hamming_distance(self, a: bytes, b: bytes) -> int:
        """Fast Hamming distance between two 64-byte hashes."""
        # 64 bytes = 512-bit integers; Python int XOR + bit_count is fastest
        ai = int.from_bytes(a, 'little')
        bi = int.from_bytes(b, 'little')
        return (ai ^ bi).bit_count()

    def search_prefix(self, query_hash: bytes, prefix_candidates: int = 1000, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        Search within the relevant shard only.

        Steps:
          1. Extract prefix from query hash
          2. Load shard (from cache or disk)
          3. Full Hamming scan within shard (small, fast)
          4. Return top_k results
        """
        if len(query_hash) != 64:
            raise ValueError("Query hash must be 64 bytes")

        prefix = self._get_prefix(query_hash)
        mm, count = self._get_shard(prefix)

        if mm is None or count == 0:
            return []

        # Parse shard: skip 8-byte count header
        data_offset = 8
        record_size = 8 + 64  # doc_id + hash

        # Linear scan within shard (count is small — ~2.4K at 10M/4096)
        # Python int XOR + bit_count is faster than numpy for this shard size
        results = []
        q_int = int.from_bytes(query_hash, 'little')
        for i in range(count):
            off = data_offset + i * record_size
            doc_id = int.from_bytes(mm[off:off+8], 'little')
            h_int = int.from_bytes(mm[off+8:off+72], 'little')
            dist = (q_int ^ h_int).bit_count()
            results.append((dist, doc_id))

        # Top-k by Hamming distance (lower is better)
        results.sort(key=lambda x: x[0])
        k = min(top_k, len(results))
        max_bits = 512.0

        return [(doc_id, 1.0 - (dist / max_bits)) for dist, doc_id in results[:k]]

    def count(self) -> int:
        """Return total docs from manifest."""
        return self.manifest.get("total_docs", 0) if self.manifest else 0


# ── CLI ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")

    p_build = sub.add_parser("build", help="Build shards from ISM flat")
    p_build.add_argument("--input", required=True)
    p_build.add_argument("--output", required=True)
    p_build.add_argument("--prefix-bits", type=int, default=12)

    p_bench = sub.add_parser("benchmark", help="Benchmark shard engine")
    p_bench.add_argument("--shard-dir", required=True)
    p_bench.add_argument("--queries", type=int, default=50)

    args = parser.parse_args()

    if args.cmd == "build":
        build_shards(args.input, args.output, args.prefix_bits)
    elif args.cmd == "benchmark":
        import time
        e = ShardOnDemandEngine(args.shard_dir)

        times = []
        for _ in range(args.queries):
            q = bytes(np.random.randint(0, 256, 64).astype(np.uint8))
            t0 = time.perf_counter()
            r = e.search_prefix(q, top_k=10)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)

        times.sort()
        n = len(times)
        print(f"\nShard-on-Demand @ {e.count():,} docs")
        print(f"  P50: {times[int(n*0.5)]:.2f}ms")
        print(f"  P95: {times[int(n*0.95)]:.2f}ms")
        print(f"  Max: {times[-1]:.2f}ms")
    else:
        parser.print_help()
