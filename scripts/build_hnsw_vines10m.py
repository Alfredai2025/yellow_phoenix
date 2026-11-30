#!/usr/bin/env python3
"""BinaryHNSW on the 5.65M real hashes (data/index_10m_hashes.bin, YISM v1).

Streams records in chunks (header 14B + per-record 8B id LE + 64B hash),
insert_batch into the Rust BinaryHNSW, saves to data/binary_hnsw_vines10m.bin.
"""
import os, struct, sys, time
import numpy as np

ROOT = "/Users/mac/yellow_phoenix"
sys.path.insert(0, ROOT)
os.chdir(ROOT)
SRC = "data/index_10m_hashes.bin"
DST = "data/binary_hnsw_vines10m.bin"
CHUNK = 250_000
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.0f}s]", *a, flush=True)

from yp_bridge import BinaryHNSW

with open(SRC, "rb") as f:
    magic = f.read(4); ver = f.read(1)
    assert magic == b"YISM", magic
    count = struct.unpack("<Q", f.read(8))[0]
    hlen = f.read(1)[0]
    assert hlen == 64, hlen
    log(f"YISM v{ver[0]} count={count:,} hash_len={hlen}")

    idx = BinaryHNSW(); idx.new()
    done = 0
    while done < count:
        n = min(CHUNK, count - done)
        raw = f.read(n * 72)
        assert len(raw) == n * 72, f"short read at {done}"
        rec = np.frombuffer(raw, dtype=np.uint8).reshape(n, 72)
        ids = rec[:, :8].copy().view("<u8").ravel()
        hashes = rec[:, 8:].copy()
        idx.insert_batch(ids, hashes.ravel())
        done += n
        log(f"inserted {done:,}/{count:,}")

log(f"build done in {time.time()-t0:.0f}s; count={len(idx)}")
assert len(idx) == count, (len(idx), count)
ok = idx.save(DST)
log(f"save -> {DST}: {'OK' if ok else 'FAILED'}")
log(f"size: {os.path.getsize(DST)/1e9:.2f} GB")
