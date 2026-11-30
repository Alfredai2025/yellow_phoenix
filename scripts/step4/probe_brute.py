#!/usr/bin/env python3
"""probe_brute.py — STEP 4 code ceiling: estimator-ranked top-500 over ALL 1.4M rows.

This is the kill-gate number (council two-bar: >=0.95 green / 0.90-0.95 fall-through / <0.90 park),
comparable to PQ96's brute ceilings (0.9932 exact-ADC). Graph-independent: pure code+estimator.
Precomputes xbar=(2b-1)/sqrt(D) once as f32 memmap, then per-query chunked matvec.
"""
import json, os, time
import numpy as np

D = 384
N = 1398832
BASE = os.path.expanduser("~/yp_ann/data/step4")
VIBE = os.path.expanduser("~/yp_ann/data/vibe")
INV_SQRT_D = np.float32(1.0 / np.sqrt(D))

t0 = time.time()
gt = np.load(os.path.join(VIBE, "yahoo-minilm_gt100.npy")).astype(np.int64)
queries = np.fromfile(os.path.join(VIBE, "yahoo-minilm_gt100.queries.f32"),
                      dtype=np.float32).reshape(-1, D)
P = np.fromfile(os.path.join(BASE, "rabitq_P_m1.f32"), dtype=np.float32).reshape(D, D)
sv = np.fromfile(os.path.join(BASE, "rabitq_sv_m1.f32"), dtype=np.float32).reshape(N)
nr = np.fromfile(os.path.join(BASE, "rabitq_norm_m1.f32"), dtype=np.float32).reshape(N)

XBAR = os.path.join(BASE, "xbar_m1.f32")
if not os.path.exists(XBAR):
    print("[brute] building xbar memmap (one-time)...", flush=True)
    codes = np.memmap(os.path.join(BASE, "rabitq_codes_m1.u8"), dtype=np.uint8, mode="r").reshape(N, 48)
    xb = np.memmap(XBAR, dtype=np.float32, mode="w+", shape=(N, D))
    CH = 131072
    for s in range(0, N, CH):
        b = np.unpackbits(np.asarray(codes[s:s + CH]), axis=1, bitorder="big")
        xb[s:s + CH] = (2.0 * b.astype(np.float32) - 1.0) * INV_SQRT_D
        if s % (CH * 8) == 0:
            print(f"[brute] xbar {s}/{N} ({time.time()-t0:.0f}s)", flush=True)
    xb.flush()
    del codes, xb
    print(f"[brute] xbar done ({time.time()-t0:.0f}s)", flush=True)
xbar = np.memmap(XBAR, dtype=np.float32, mode="r").reshape(N, D)

CH = 262144
cont = []
for qi in range(len(queries)):
    q = queries[qi]
    nr_q = float(np.linalg.norm(q)) + 1e-12
    qu = (q / nr_q).astype(np.float32)
    qp = (P @ qu).astype(np.float32)
    # running top-500 by est L2 key (ascending)
    best_key = np.full(500, np.inf, dtype=np.float32)
    best_id = np.full(500, -1, dtype=np.int64)
    for s in range(0, N, CH):
        e = min(s + CH, N)
        dots = xbar[s:e] @ qp
        key = nr[s:e] ** 2 - 2.0 * nr[s:e] * nr_q * dots / sv[s:e]
        if e - s >= 500:
            idx = np.argpartition(key, 500)[:500]
        else:
            idx = np.arange(s, e)
        cand_key = key[idx]
        cand_id = idx + s
        merge = np.concatenate([best_key, cand_key])
        merge_id = np.concatenate([best_id, cand_id])
        keep = np.argpartition(merge, 500)[:500]
        best_key, best_id = merge[keep], merge_id[keep]
    gset = set(gt[qi].tolist())
    cont.append(sum(1 for v in best_id if int(v) in gset) / 100.0)
    if qi % 50 == 0:
        print(f"[brute] {qi}/{len(queries)} cont_mean={np.mean(cont):.4f} ({time.time()-t0:.0f}s)", flush=True)

out = {
    "nq": len(queries), "pool": "brute ALL N (code ceiling, graph-independent)",
    "est_top500_containment_mean": float(np.mean(cont)),
    "est_top500_containment_min": float(np.min(cont)),
    "p10": float(np.percentile(cont, 10)),
    "gate": ">=0.95 green / 0.90-0.95 fall-through (cand1000-2000 + ExRaBitQ b=2) / <0.90 park",
    "wall_s": time.time() - t0,
}
with open(os.path.join(BASE, "ceiling_brute_m1.json"), "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
print("=== BRUTE CEILING DONE ===")
