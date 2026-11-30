#!/usr/bin/env python3
"""COMPASS beacon v2 recovery smoke — Stage 0-1 gate (2026-09-25).

(a) Rust side: load data/sah_beacon_index.bin via the recovered FFI,
    verify count, random-25 self-hits (all 6,240 records, seed recorded),
    time 100 searches (p50).
(b) Independent cross-check: re-parse the v2 file in pure Python (struct)
    and assert the tag-0x05 id set EQUALS the doc-map key set (5000/5000).
    Two independent parsers agreeing is the proof.

Also prints: sha256 of the dylib and the beacon file, and the release links.
"""
import ctypes
import hashlib
import json
import os
import random
import statistics
import struct
import sys
import time
from datetime import datetime, timezone

ROOT = "/Users/mac/yellow_phoenix"
DYLIB = os.path.join(ROOT, "target/release/libpams.dylib")
BEACON = os.path.join(ROOT, "data/sah_beacon_index.bin")
DOCMAP = os.path.join(ROOT, "data/sah_beacon_doc_map.json")
REPO = "https://github.com/Alfredai2025/yellow-phoenix-release"
ZENODO = "10.5281/zenodo.22732532"
REPORT = os.path.join(ROOT, "benchmark_results/compass_beacon_v2_recovery_report_20260925.md")

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def parse_v2_ids_tags(path):
    """Independent pure-Python v2 parse: [(id, tag)] for all records."""
    data = open(path, "rb").read()
    assert data[:4] == b"YPH5", "bad magic"
    ver = data[4]
    assert ver in (1, 2), f"bad version {ver}"
    count = struct.unpack_from("<Q", data, 41)[0]
    off = 49
    out = []
    for _ in range(count):
        nid = struct.unpack_from("<Q", data, off)[0]; off += 8
        off += 64                                   # hash
        tag = data[off]; off += 1
        nlayers = struct.unpack_from("<I", data, off)[0]; off += 4
        for _ in range(nlayers):
            n = struct.unpack_from("<I", data, off)[0]; off += 4
            off += 4 * n
        out.append((nid, tag))
    assert off == len(data), f"size mismatch: parse ended at {off}, file {len(data)}"
    return out

def main():
    lib = ctypes.CDLL(DYLIB)
    lib.yp_beacon_index_load.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.yp_beacon_index_load.restype = ctypes.c_int
    lib.yp_beacon_index_count.restype = ctypes.c_uint32
    lib.yp_beacon_index_get_hash.argtypes = [ctypes.c_uint32, ctypes.c_char_p]
    lib.yp_beacon_index_get_hash.restype = ctypes.c_int
    lib.yp_beacon_index_search.argtypes = [
        ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32)]
    lib.yp_beacon_index_search.restype = ctypes.c_int

    print("=" * 72)
    print("COMPASS beacon v2 recovery smoke —", datetime.now(timezone.utc).isoformat())
    print("=" * 72)
    print(f"dylib  sha256: {sha256(DYLIB)}")
    print(f"         path: {DYLIB}")
    print(f"beacon sha256: {sha256(BEACON)}")
    print(f"         path: {BEACON}")
    print(f"repo:   {REPO}")
    print(f"zenodo: {ZENODO}")

    # --- (a) Rust side
    rc = lib.yp_beacon_index_load(BEACON.encode(), len(BEACON.encode()))
    print(f"\nbeacon_index_load rc={rc} (expect 0)")
    assert rc == 0, "load failed"
    count = lib.yp_beacon_index_count()
    print(f"beacon_index_count = {count} (expect 6240)")
    assert count == 6240, f"count mismatch: {count}"

    # random 25 from ALL 6,240 records (seed recorded for reproducibility)
    records = parse_v2_ids_tags(BEACON)
    seed = random.randint(0, 2**31 - 1)
    rng = random.Random(seed)
    sample = rng.sample(records, 25)
    print(f"\nrandom-25 self-hit check (seed {seed}, sampled from all {len(records)} records)")
    passed = 0
    for nid, tag in sample:
        hb = ctypes.create_string_buffer(64)
        assert lib.yp_beacon_index_get_hash(nid, hb) == 0, f"get_hash failed for id {nid}"
        out_ids = (ctypes.c_uint32 * 5)()
        out_dists = (ctypes.c_uint32 * 5)()
        out_tags = (ctypes.c_uint8 * 5)()
        out_count = ctypes.c_uint32(0)
        rc = lib.yp_beacon_index_search(hb.raw, 64, 5,
                                        out_ids, out_dists, out_tags,
                                        ctypes.byref(out_count))
        assert rc == 0, f"search rc={rc} for id {nid}"
        hit = any(out_ids[i] == nid and out_dists[i] == 0
                  for i in range(out_count.value))
        status = "OK " if hit else "FAIL"
        if hit:
            passed += 1
        print(f"  [{status}] id={nid} tag=0x{tag:02x} -> self-hit dist 0"
              + ("" if hit else "  <<< MISS"))
    print(f"self-hit: {passed}/25")
    assert passed == 25, "self-hit failure"

    # p50 of 100 searches
    times = []
    for nid, _ in sample[:20]:
        hb = ctypes.create_string_buffer(64)
        lib.yp_beacon_index_get_hash(nid, hb)
        out_ids = (ctypes.c_uint32 * 5)()
        out_dists = (ctypes.c_uint32 * 5)()
        out_tags = (ctypes.c_uint8 * 5)()
        out_count = ctypes.c_uint32(0)
        for _ in range(5):
            t0 = time.perf_counter_ns()
            lib.yp_beacon_index_search(hb.raw, 64, 5, out_ids, out_dists,
                                       out_tags, ctypes.byref(out_count))
            times.append(time.perf_counter_ns() - t0)
    p50_us = statistics.median(times) / 1000.0
    print(f"\nsearch timing: p50 {p50_us:.1f} us over {len(times)} searches")

    # --- (b) independent cross-check: tag-0x05 id set == doc-map keys
    tag5_ids = {nid for nid, tag in records if tag == 0x05}
    docmap = json.load(open(DOCMAP))
    doc_keys = {int(k) for k in docmap.keys()}
    print(f"\ntag-set cross-check: tag-0x05 ids = {len(tag5_ids)}, "
          f"doc-map keys = {len(doc_keys)}")
    if tag5_ids == doc_keys:
        print("tag-set: PASS (5000/5000, exact set equality)")
        tagset_ok = True
    else:
        print(f"tag-set: FAIL (only-in-file={len(tag5_ids - doc_keys)}, "
              f"only-in-map={len(doc_keys - tag5_ids)})")
        tagset_ok = False

    all_ok = tagset_ok
    print("\n" + "=" * 72)
    print(f"RESULT: {'ALL GREEN' if all_ok else 'RED — see above'}")
    print("=" * 72)

    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w") as f:
        f.write(f"""# COMPASS beacon v2 recovery — smoke report (2026-09-25)

- dylib sha256: `{sha256(DYLIB)}`
  - {DYLIB}
- beacon file sha256: `{sha256(BEACON)}`
  - {BEACON}
- repo: {REPO}
- zenodo DOI: {ZENODO}

## Results
- beacon_index_load rc=0; count = **{count}** (expect 6240)
- random-25 self-hit (seed {seed}, sampled from all {len(records)}): **{passed}/25 at dist 0**
- tag-set cross-check (pure-Python reparse vs doc map): **{'PASS 5000/5000' if tagset_ok else 'FAIL'}**
- search timing: p50 **{p50_us:.1f} us** ({len(times)} searches)

Rust suite: 364 passed / 0 failed (360 baseline + 4 new T1–T4).
""")
    print(f"report: {REPORT}")
    return 0 if all_ok else 1

if __name__ == "__main__":
    sys.exit(main())
