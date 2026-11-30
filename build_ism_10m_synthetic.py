#!/usr/bin/env python3
"""
Build 10M synthetic ISM flat file for scale benchmarking.
Generates random 64-byte hashes + sequential IDs.
"""
import struct
import numpy as np
from pathlib import Path
import time


def build_synthetic(count: int, out_path: str):
    """Build ISM flat with random hashes."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[+] Building {count:,} synthetic records...")
    t0 = time.perf_counter()

    with open(out_path, 'wb') as f:
        # Header
        f.write(b"YISM")
        f.write(struct.pack('<B', 1))           # version
        f.write(struct.pack('<Q', count))        # count
        f.write(struct.pack('<B', 64))         # hash_len

        # Batch write for speed: 100K at a time
        batch = 100_000
        for i in range(0, count, batch):
            n = min(batch, count - i)
            ids = np.arange(i, i + n, dtype=np.uint64)
            hashes = np.random.randint(0, 256, size=(n, 64), dtype=np.uint8)

            for j in range(n):
                f.write(struct.pack('<Q', int(ids[j])))
                f.write(hashes[j].tobytes())

            if (i // batch) % 10 == 0 and i > 0:
                print(f"    {i + n:,} / {count:,}")

    t1 = time.perf_counter()
    size_gb = out_path.stat().st_size / 1e9
    print(f"[+] Done in {t1-t0:.1f}s")
    print(f"    File: {out_path}")
    print(f"    Size: {size_gb:.2f} GB")
    print(f"    Throughput: {count/(t1-t0):,.0f} records/s")


if __name__ == "__main__":
    build_synthetic(10_000_000, "data/ism_10m_synthetic.bin")
