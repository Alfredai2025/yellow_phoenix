#!/usr/bin/env python3
"""b27_dgen_sift_pack_pq96.py — D-GEN S2a: PQ96 build-space codes for SIFT-1M.

LOGIC VERBATIM from /Users/mac/yp_ann/pack_pq96.py (2026-10-15, the yahoo
champion's vamana build-space codes; ceiling 0.9932 measured there) — only
the I/O paths are parametrized (argv instead of hardcoded yahoo paths).

usage: b27_dgen_sift_pack_pq96.py <payload.f32> <codes_out.u8> <meta_out.json>

NOTE (pre-registered, yahoo precedent): the payload is zero-padded 128->384,
so subquantizer groups 32..95 operate on all-zero dims — their centroids
collapse to zeros and their codes are constant 0, contributing an identical
constant to every LUT score (selection is unaffected). This is EXACTLY the
situation of the yahoo champion (groups 64..95 over its 256->384 padding),
so the build-space noise class is unchanged. The graph's alpha-RNG terms run
in exact f32 payload L2 (YP_PRUNE_MODE=f32), not PQ space.
"""
import json
import os
import sys
import time

import numpy as np

# NATIVEd (b27, 2026-10-21): optional 4th argv = native d (default 384, the
# zero-padded SIFT run). NG = d//4 subquantizer groups ride along — one
# script, any d (128 native: NG=32, no zero-pad groups).
GD = 4
CHUNK = 100_000


def kmeans_fit(sample, k=16, iters=25, seed=7):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(sample), k, replace=False)
    c = sample[idx].copy()
    for _ in range(iters):
        d2 = ((sample[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
        a = d2.argmin(axis=1)
        newc = np.empty_like(c)
        for j in range(k):
            m = sample[a == j]
            newc[j] = m.mean(axis=0) if len(m) else c[j]
        if np.allclose(newc, c):
            break
        c = newc
    return c.astype(np.float32)


def main():
    payload_path, codes_path, meta_path = sys.argv[1], sys.argv[2], sys.argv[3]
    D = int(sys.argv[4]) if len(sys.argv) > 4 else 384
    NG = D // GD
    assert D % GD == 0, f"d must be a multiple of {GD} (got {D})"
    print(f"[pq96] NATIVEd: D={D} NG={NG} (from argv)", flush=True)
    for p in (codes_path, meta_path):
        if os.path.exists(p):
            print(f"[pq96] REFUSING: {p} already exists (NEW file only, uchg)", flush=True)
            sys.exit(3)
    t0 = time.time()
    payload = np.asarray(np.memmap(payload_path, dtype="<f4", mode="r").reshape(-1, D))
    n = payload.shape[0]
    rng = np.random.default_rng(20261015)
    sample_idx = rng.choice(n, 100_000, replace=False)

    cents = np.empty((NG, 16, GD), dtype=np.float32)
    for g in range(NG):
        cols = slice(g * GD, (g + 1) * GD)
        cents[g] = kmeans_fit(payload[sample_idx, cols])
    zero_groups = int(sum(1 for g in range(NG) if np.all(cents[g] == 0)))
    print(f"[pq96] centroids fit [{time.time()-t0:.1f}s]; zero-pad groups: {zero_groups} "
          f"(expected {max(0, NG - 128 // GD) if D > 128 else 0} for 128->{D} padding)", flush=True)

    codes = np.empty((n, NG), dtype=np.uint8)
    for c0 in range(0, n, CHUNK):
        c1 = min(c0 + CHUNK, n)
        blk = payload[c0:c1].reshape(-1, NG, GD)
        for g in range(NG):
            d2 = ((blk[:, g, :][:, None, :] - cents[g][None, :, :]) ** 2).sum(axis=2)
            codes[c0:c1, g] = d2.argmin(axis=1)
        if (c0 // CHUNK) % 4 == 0:
            print(f"[pq96] encode {c1}/{n} [{time.time()-t0:.0f}s]", flush=True)
    codes.tofile(codes_path + ".tmp")
    os.rename(codes_path + ".tmp", codes_path)
    meta = {
        "n": int(n), "d": D, "groups": NG, "group_dims": GD, "levels": 16,
        "row_bytes": NG, "codes": codes_path,
        "centroids": cents.reshape(-1).tolist(),  # [group][level][dim] flat
        "lut_recipe": "per query: lut[g][l] = sum_{j<4} (cents[g][l][j] - q[4g+j])^2",
        "created": "2026-10-20 b27_dgen_sift_pack_pq96.py (verbatim pack_pq96.py logic, SIFT payload)",
    }
    with open(meta_path + ".tmp", "w") as fh:
        json.dump(meta, fh)
    os.rename(meta_path + ".tmp", meta_path)
    # QA: code-space containment on gt-0 top-100 vs brute force (sanity only)
    print(f"[pq96] DONE codes {codes.shape} + meta [{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
