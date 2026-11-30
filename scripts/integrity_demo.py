#!/usr/bin/env python3
"""Stage A3 — integrity demonstration (not a benchmark): 100K-doc index.

Builds a 100K-doc hash index from the existing arxiv1m embeddings + ITQ-512,
seals it (Merkle), then shows:
  - CRC guard detects bit corruption at 1, 8, 16 bits/record
  - recompute-from-embedding repairs them (the live-index repair path)
  - Merkle root catches a whole-record swap and localizes it
Every event goes to the append-only, hash-chained integrity audit log.

Usage: .venv/bin/python scripts/integrity_demo.py
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from yp_integrity import seal, verify, guard

AUDIT = os.path.join(ROOT, "logs/integrity_audit.jsonl")
EMB = os.path.join(ROOT, "data/paper_embeddings_arxiv_1m.npy")
MODEL = os.path.join(ROOT, "data/itq_model_1m_512.npz")
RECORD = 64
N = 100_000


def audit(event, **kw):
    prev = None
    if os.path.exists(AUDIT):
        with open(AUDIT, "rb") as f:
            f.seek(0, 2)
            # read last line for chaining
        with open(AUDIT) as f:
            lines = f.readlines()
        if lines:
            prev = json.loads(lines[-1])["chain"]
    rec = {"ts": time.time(), "event": event, **kw}
    payload = json.dumps(rec, sort_keys=True)
    rec["chain"] = hashlib.sha256(((prev or "") + payload).encode()).hexdigest()
    with open(AUDIT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec["chain"]


def build_index():
    m = np.load(MODEL)
    proj = (m["W"].astype(np.float32) @ m["R"].astype(np.float32)).astype(np.float32)
    mean = m["mean"].astype(np.float32)
    X = np.asarray(np.load(EMB, mmap_mode="r")[:N], dtype=np.float32)
    hashes = np.packbits(((X - mean) @ proj >= 0), axis=1)
    return X, hashes


def main():
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    print("[demo] building 100K-doc index (encode arxiv1m[:100K] via ITQ-512)...")
    t0 = time.time()
    X, hashes = build_index()
    idx_bytes = hashes.tobytes()
    print(f"[demo] index {hashes.shape} = {len(idx_bytes)} bytes in {time.time()-t0:.0f}s")

    root, tree = seal.build_tree(seal.chunk_records(idx_bytes, RECORD))
    audit("seal", n_records=N, root=root.hex())
    print(f"[demo] SEALED merkle root = {root.hex()[:32]}...")

    # --- corruption + repair: 1, 8, 16 bits in three separate records ---
    print("[demo] corruption + recompute-repair (1, 8, 16 bits):")
    rng = np.random.default_rng(42)
    for nbits in (1, 8, 16):
        rec_id = int(rng.integers(0, N))
        g = bytearray(guard.wrap_all(idx_bytes, RECORD))
        base = rec_id * (RECORD + 4)
        flip = rng.choice(RECORD * 8, size=nbits, replace=False)
        for b in flip:
            g[base + b // 8] ^= (1 << (b % 8))
        ok, out, nrep, bad = guard.unwrap_all(bytes(g), RECORD,
                                              recompute_fn=lambda: hashes[rec_id].tobytes())
        okv, badv = verify.verify(out, RECORD, root, tree[0])
        status = "repaired" if (ok and nrep == 1) else "FAILED"
        print(f"  record {rec_id:>6} +{nbits:>2} bits: detected+{status}  "
              f"(unwrap_ok={ok}, repaired={nrep}, merkle_ok={okv})")
        audit("corrupt_repair", record=rec_id, bits=nbits, repaired=nrep == 1, merkle_ok=okv)

    # --- record swap: root catches + localizes ---
    print("[demo] whole-record swap:")
    a, b = 1234, 98765
    swapped = bytearray(idx_bytes)
    swapped[a * RECORD:(a + 1) * RECORD], swapped[b * RECORD:(b + 1) * RECORD] = \
        idx_bytes[b * RECORD:(b + 1) * RECORD], idx_bytes[a * RECORD:(a + 1) * RECORD]
    okv, badv = verify.verify(bytes(swapped), RECORD, root, tree[0])
    print(f"  swapped records {a}<->{b}: merkle_ok={okv} first_bad_chunk={badv} "
          f"(localizes: {badv in (a, b)})")
    audit("record_swap", a=a, b=b, detected=not okv, localized_chunk=badv)

    # --- clean reload sanity ---
    okv, _ = verify.verify(idx_bytes, RECORD, root, tree[0])
    print(f"[demo] clean reload merkle_ok={okv}")
    audit("verify_clean", ok=okv)
    print("[demo] done.")


if __name__ == "__main__":
    main()
