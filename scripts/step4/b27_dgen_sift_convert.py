#!/usr/bin/env python3
"""b27_dgen_sift_convert.py — D-GEN S1: SIFT-1M hdf5 -> permanent engine artifacts.

Input  (READ-ONLY): /Users/mac/yp_ann/data/sift-128-euclidean.hdf5
                     train (1,000,000 x 128 f32) = base corpus
                     test  (    10,000 x 128 f32) = queries
                     neighbors (10,000 x 100 int32) = gt (euclidean, VERIFIED attrs)

Output (NEW files only, refuse-overwrite class; exact-size idempotent skip):
  data/vibe/sift1m_payload384.f32          1,000,000 x 384 f32 (128 real dims
                                           ZERO-PADDED to 384 — the yahoo
                                           champion's exact precedent: the
                                           engine is 384-hardwired end-to-end
                                           (RQ_DIM/dot384/PQ_DIMS) and yahoo
                                           padded 256->384 the same way; raw-L2
                                           verify is EXACT under zero padding)
  data/vibe/sift1m_gt100.queries.f32          10,000 x 384 f32 (same padding)
  data/vibe/sift1m_gt100.npy                  10,000 x 100 int64 '<i8' (rabitq_gate parser)

QA (loud): shape/dtype asserts; raw-L2 spot check that gt[0] top-1 == argmin
L2 over the first 100k base rows; sha256 of inputs recorded in the chain log.
"""
import hashlib, os, sys, time
import numpy as np

H5 = "/Users/mac/yp_ann/data/sift-128-euclidean.hdf5"
VIBE = os.path.expanduser("~/yellow_phoenix/data/vibe")
PAY = os.path.join(VIBE, "sift1m_payload384.f32")
QRY = os.path.join(VIBE, "sift1m_gt100.queries.f32")
GT = os.path.join(VIBE, "sift1m_gt100.npy")
D_REAL, D_PAD, NBASE, NQ, K = 128, 384, 1_000_000, 10_000, 100

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()

def expected(p, nbytes):
    if os.path.exists(p):
        sz = os.path.getsize(p)
        if sz == nbytes:
            print(f"[s1] SKIP {p} exists with exact size {sz}", flush=True)
            return True
        print(f"[s1] HARD FAIL: {p} exists with WRONG size {sz} != {nbytes} "
              f"(refusing to clobber a foreign file)", flush=True)
        sys.exit(3)
    return False

def main():
    t0 = time.time()
    print(f"[s1] sha256(hdf5)={sha256(H5)}", flush=True)
    import h5py
    f = h5py.File(H5, "r")
    for k, shape, dt in [("train", (NBASE, D_REAL), np.float32),
                         ("test", (NQ, D_REAL), np.float32),
                         ("neighbors", (NQ, K), np.int32)]:
        d = f[k]
        assert tuple(d.shape) == shape, f"{k} shape {d.shape} != {shape}"
        assert d.dtype == dt, f"{k} dtype {d.dtype} != {dt}"
    assert f.attrs["distance"] == "euclidean", f.attrs
    print(f"[s1] hdf5 structure VERIFIED (train/test/neighbors, euclidean)", flush=True)

    if not expected(PAY, NBASE * D_PAD * 4):
        # RAW f32 row-major [n, 384] — NO npy header (the engine read_f32s the
        # whole file; a header would shift every row)
        with open(PAY + ".tmp", "wb") as out:
            CH = 100_000
            pad = np.zeros((CH, D_PAD - D_REAL), dtype="<f4")
            for s in range(0, NBASE, CH):
                blk = np.asarray(f["train"][s:s + CH], dtype="<f4")
                rows = np.concatenate([blk, pad[:len(blk)]], axis=1)
                rows.tofile(out)
                if s % (CH * 5) == 0:
                    print(f"[s1] payload {s}/{NBASE} [{time.time()-t0:.0f}s]", flush=True)
        os.rename(PAY + ".tmp", PAY)
    if not expected(QRY, NQ * D_PAD * 4):
        q = np.zeros((NQ, D_PAD), dtype="<f4")
        q[:, :D_REAL] = np.asarray(f["test"], dtype="<f4")
        q.tofile(QRY + ".tmp")
        os.rename(QRY + ".tmp", QRY)
    if os.path.exists(GT):  # npy: skip if it parses with the right shape/dtype
        prev = np.load(GT)
        assert prev.dtype == np.dtype("<i8") and prev.shape == (NQ, K), \
            f"{GT} exists with wrong content {prev.dtype} {prev.shape}"
        print(f"[s1] SKIP {GT} exists ({os.path.getsize(GT)} B, shape/dtype OK)", flush=True)
    else:
        nb = np.asarray(f["neighbors"], dtype=np.int64).astype("<i8")
        assert nb.shape == (NQ, K)
        np.save(GT + ".tmp.npy", nb, allow_pickle=False)
        os.rename(GT + ".tmp.npy", GT)

    # ---- QA: the gt top-1 must be at least as close as EVERY point in a 100k slice
    q0 = np.asarray(f["test"][0], dtype=np.float64)
    base = np.asarray(f["train"][:100_000], dtype=np.float64)
    d2 = ((base - q0) ** 2).sum(axis=1)
    gt0 = int(np.load(GT)[0][0])
    d2_gt0 = float(((np.asarray(f["train"][gt0], dtype=np.float64) - q0) ** 2).sum())
    assert d2_gt0 <= d2.min() + 1e-6, \
        f"QA FAIL: gt[0][0]={gt0} d2={d2_gt0} > slice min d2={d2.min()}"
    gt = np.load(GT)
    assert gt.dtype == np.dtype("<i8") and gt.shape == (NQ, K)
    print(f"[s1] QA PASS: gt[0][0]={gt0} (d2={d2_gt0:.1f}) <= 100k-slice min "
          f"d2={d2.min():.1f} (brute rank-1 in slice = {int(d2.argmin())})", flush=True)
    for p in (PAY, QRY, GT):
        print(f"[s1] {p}: {os.path.getsize(p)} B", flush=True)
    print(f"=== S1 CONVERT DONE [{time.time()-t0:.0f}s] ===", flush=True)

if __name__ == "__main__":
    main()
