#!/usr/bin/env python3
"""COMPASS Stage 2 — beacon route distance probe (offline, subprocess).

Samples 500 of the frozen exam's 1,000 query hashes (seed 20260916,
READ-ONLY — never writes to exam artifacts), runs beacon top-1 search
per query via the recovered FFI, and reports:
  - distance histogram for tag-0x05 top-1 hits
  - hit-rate vs threshold curve at 0/4/8/16/24/32/48/64, for tag 0x05
    and tag 0x02 separately

This is the evidence Stage 3 pre-registers the route threshold from.
NO production path is touched.
"""
import ctypes
import json
import os
import sys
from collections import Counter

import numpy as np

ROOT = "/Users/mac/yellow_phoenix"
DYLIB = os.path.join(ROOT, "target/release/libpams.dylib")
EXAM = os.path.join(ROOT, "data/frozen_exam_hybrid5m_20260916")
SEED = 20260925
N = 500
THRESHOLDS = [0, 4, 8, 16, 24, 32, 48, 64]
OUT = os.path.join(ROOT, "benchmark_results/beacon_route_distance_probe_20260925.json")


def main():
    lib = ctypes.CDLL(DYLIB)
    lib.yp_beacon_index_load.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.yp_beacon_index_load.restype = ctypes.c_int
    lib.yp_beacon_index_search.argtypes = [
        ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32)]
    lib.yp_beacon_index_search.restype = ctypes.c_int

    beacon = os.path.join(ROOT, "data/sah_beacon_index.bin")
    rc = lib.yp_beacon_index_load(beacon.encode(), len(beacon.encode()))
    assert rc == 0, f"beacon load rc={rc}"
    count = lib.yp_beacon_index_count()
    print(f"beacon_index_count = {count}")

    qhash = np.load(os.path.join(EXAM, "qhash.npy"))
    assert qhash.shape == (1000, 64), qhash.shape
    rng = np.random.default_rng(SEED)
    idx = rng.choice(1000, size=N, replace=False)

    hits = []  # (dist, tag) per query, top-1 only
    for qi in idx:
        q = qhash[qi].tobytes()
        out_ids = (ctypes.c_uint32 * 1)()
        out_dists = (ctypes.c_uint32 * 1)()
        out_tags = (ctypes.c_uint8 * 1)()
        out_count = ctypes.c_uint32(0)
        rc = lib.yp_beacon_index_search(q, 64, 1, out_ids, out_dists,
                                        out_tags, ctypes.byref(out_count))
        assert rc == 0, f"search rc={rc}"
        if out_count.value == 0:
            hits.append((None, None))
        else:
            hits.append((int(out_dists[0]), int(out_tags[0])))

    n = len(hits)
    print(f"queries sampled: {n} (seed {SEED}, from frozen exam qhash.npy)")

    for tag, label in ((0x05, "tag-0x05 (document beacons)"),
                       (0x02, "tag-0x02 (ffn weight beacons)")):
        sel = [d for d, t in hits if t == tag]
        print(f"\n== {label} ==")
        print(f"top-1 hits with this tag: {len(sel)} ({100*len(sel)/n:.1f}% of queries)")
        hist = Counter(sel)
        buckets = [(0, 0), (1, 4), (5, 8), (9, 16), (17, 24), (25, 32),
                   (33, 48), (49, 64), (65, 128), (129, 256), (257, 512)]
        for lo, hi in buckets:
            c = sum(v for d, v in hist.items() if lo <= d <= hi)
            if c:
                bar = "#" * max(1, c * 60 // max(1, len(sel)))
                print(f"  dist {lo:>3}-{hi:<3}: {c:>4}  {bar}")
        curve = {str(t): round(100 * sum(1 for d in sel if d <= t) / n, 1)
                 for t in THRESHOLDS}
        print(f"  hit-rate vs threshold (% of all {n} queries): "
              + json.dumps(curve))

    docmap_path = os.path.join(ROOT, "data/sah_beacon_doc_map.json")
    doc_keys = set(json.load(open(docmap_path)).keys())

    routed5 = [d for d, t in hits if t == 0x05]
    report = {
        "date": "2026-09-25",
        "seed": SEED,
        "n_queries": n,
        "beacon_count": int(count),
        "tag_0x05": {
            "top1_hits": len(routed5),
            "hit_rate_pct": round(100 * len(routed5) / n, 1),
            "curve_pct": {str(t): round(100 * sum(1 for d in routed5 if d <= t) / n, 1)
                          for t in THRESHOLDS},
        },
        "tag_0x02": {
            "top1_hits": sum(1 for _, t in hits if t == 0x02),
            "curve_pct": {str(t): round(100 * sum(1 for d, tt in hits if tt == 0x02 and d <= t) / n, 1)
                          for t in THRESHOLDS},
        },
        "note": "Stage 3 pre-registers the threshold from this curve; "
                "doc-map keys: " + str(len(doc_keys)),
    }
    with open(OUT, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nreport: {OUT}")


if __name__ == "__main__":
    sys.exit(main())
