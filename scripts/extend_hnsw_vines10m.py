#!/usr/bin/env python3
"""Extend the production BinaryHNSW graph INCREMENTALLY (no rebuild).

HNSW is inherently incremental — the build script just never used it that way
(idx.new() every time => 40-70 min rebuilds). This loads the existing graph,
inserts only the records the corpus gained since the graph was built
(tail of data/index_10m_hashes.bin), and saves. Minutes, structure preserved.

Usage: python3 scripts/extend_hnsw_vines10m.py [--dry-run]
Safety: backs up the current graph to data/binary_hnsw_vines10m.bin.bak before
overwriting; verifies count and spot-checks recall before/after on probe ids."""
import os, sys, struct, time, shutil, json
import numpy as np

ROOT = "/Users/mac/yellow_phoenix"
sys.path.insert(0, ROOT); os.chdir(ROOT)
SRC = "data/index_10m_hashes.bin"
DST = "data/binary_hnsw_vines10m.bin"
DRY = "--dry-run" in sys.argv
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.0f}s]", *a, flush=True)

with open(SRC, "rb") as f:
    magic = f.read(4); ver = f.read(1)
    assert magic == b"YISM", magic
    count = struct.unpack("<Q", f.read(8))[0]
    hlen = f.read(1)[0]
    assert hlen == 64
log(f"hash file: count={count:,}")

from yp_bridge import BinaryHNSW
idx = BinaryHNSW(); idx.new()
old_n = idx.load(DST)
log(f"existing graph: {old_n:,} nodes")
assert old_n < count, f"graph already current ({old_n:,} >= {count:,})"
add = count - old_n
log(f"to insert: {add:,} new records (ids {old_n:,}..{count-1:,})")

# spot-check BEFORE: 100 random old ids — self must be in the distance-0 tie
# group (exact top-1 is NOT required: 512-bit twins share the code by design)
def _probe(idx, raw, positions, q=100):
    hits = 0
    for p in positions[:q]:
        want = int(raw[p, :8].view("<u8")[0])
        r = idx.search(bytes(raw[p, 8:]), 10)
        ds = [x[1] for x in r]
        n0 = sum(1 for d in ds if d == 0)
        ids0 = [x[0] for x in r[:max(n0, 1)]]
        if want in ids0: hits += 1
    return hits

rng = np.random.default_rng(42)
probe = rng.choice(old_n, 200, replace=False)
with open(SRC, "rb") as f:
    f.seek(14)
    raw_old = np.frombuffer(f.read(old_n * 72), dtype=np.uint8).reshape(old_n, 72)
hits_before = _probe(idx, raw_old, probe, 100)
log(f"probe (dist-0 group membership) before: {hits_before}/100")

if DRY:
    log("dry-run — stopping before mutation")
    sys.exit(0)

# stream the new tail and insert in chunks
CHUNK = 250_000
done = 0
with open(SRC, "rb") as f:
    f.seek(14 + old_n * 72)
    while done < add:
        n = min(CHUNK, add - done)
        raw = f.read(n * 72)
        assert len(raw) == n * 72
        rec = np.frombuffer(raw, dtype=np.uint8).reshape(n, 72)
        idx.insert_batch(rec[:, :8].copy().view("<u8").ravel(), rec[:, 8:].copy().ravel())
        done += n
        log(f"inserted {done:,}/{add:,}")

assert len(idx) == count, (len(idx), count)
log(f"graph now {len(idx):,} nodes — verifying")

# spot-check AFTER: old + new ids, same dist-0-group metric
with open(SRC, "rb") as f:
    f.seek(14)
    raw_all = np.frombuffer(f.read(count * 72), dtype=np.uint8).reshape(count, 72)
hits_old = _probe(idx, raw_all, probe, 100)
new_probe = rng.choice(count - old_n, 100, replace=False) + old_n
hits_new = _probe(idx, raw_all, new_probe, 100)
log(f"probe (dist-0 group membership) after: old {hits_old}/100, new {hits_new}/100")
assert hits_old >= 95, f"old-record recall regressed: {hits_old}/100"
assert hits_new >= 95, f"new records not findable: {hits_new}/100"

if not os.path.exists(DST + ".bak"):
    shutil.copy2(DST, DST + ".bak")
    log(f"backup -> {DST}.bak")
ok = idx.save(DST)
log(f"save -> {DST}: {'OK' if ok else 'FAILED'}")
json.dump({"extended": True, "old_n": int(old_n), "new_n": int(count),
           "inserted": int(add), "probe_old": hits_old, "probe_new": hits_new,
           "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "corpus_version": json.load(open("data/corpus_version.json"))["label"]},
          open("data/hnsw_extend_result.json", "w"), indent=1)
log("DONE — production graph now covers the full corpus, incrementally")
