#!/usr/bin/env python3
"""Merge sharded YISM index files into the final index_10m_hashes.bin.

Concatenates payloads in shard order (0..3), verifying each shard's rows are
within its rowid range and ascending, so the merged file is byte-identical to
a sequential build_index_10m.py run. Final count must equal 5,660,333.
"""
import struct
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
HEADER = 14
EXPECTED_TOTAL = 5_660_333
RANGES = [(1, 2_836_518), (2_836_519, 5_673_035)]

def main():
    out_path = BASE / "data" / "index_10m_hashes.bin"
    payloads = []
    total = 0
    for i, (lo, hi) in enumerate(RANGES):
        p = BASE / f"data/index_10m_shard_{i}.bin"
        if not p.exists():
            print(f"merge: MISSING shard {i} ({p})"); sys.exit(1)
        raw = p.read_bytes()
        assert raw[:4] == b"YISM" and raw[4] == 1 and raw[13] == 64, f"shard {i} bad header"
        cnt = struct.unpack("<Q", raw[5:13])[0]
        body = raw[HEADER:]
        assert len(body) == cnt * 72, f"shard {i} size mismatch: {len(body)} != {cnt*72}"
        rowids = (np.frombuffer(body, dtype=np.uint8).reshape(cnt, 72)[:, :8]
                  .copy().view("<u8").ravel()) if cnt else np.array([], dtype="<u8")
        if cnt:
            assert rowids[0] >= lo and rowids[-1] <= hi, \
                f"shard {i} rowid range violated: {rowids[0]}..{rowids[-1]} not in [{lo},{hi}]"
            assert all(rowids[j] < rowids[j + 1] for j in range(len(rowids) - 1)), \
                f"shard {i} not ascending"
        print(f"shard {i}: {cnt:,} rows [{lo},{hi}] ok")
        payloads.append(body)
        total += cnt
    if total != EXPECTED_TOTAL:
        print(f"merge: total {total:,} != {EXPECTED_TOTAL:,} — refusing to write"); sys.exit(1)
    with open(out_path, "wb") as f:
        f.write(b"YISM" + bytes([1]) + struct.pack("<Q", total) + bytes([64]))
        for body in payloads:
            f.write(body)
    print(f"merge: wrote {out_path} with {total:,} hashes")

if __name__ == "__main__":
    main()
