#!/usr/bin/env python3
"""probe_est.py — STEP 4 DAY 1 ceiling probe (council build list v2 §6).

Ranks the vamana-walk candidate pool (exact-f32-walk delivery, step4_canddump) by the
RaBitQ stored-s_v ratio estimator and measures gt100 containment at cand 200/500.
Also reports the pool's own exact-score containment (graph/pool quality, the
code-independent upper bound) — the two-bar gate applies to the ESTIMATOR number.

Gate (council): est@500 >= 0.95 green / 0.90-0.95 fall-through / < 0.90 hard park.
"""
import json, os, time
import numpy as np

D = 384
N = 1398832
BASE = os.path.expanduser("~/yp_ann/data/step4")
VIBE = os.path.expanduser("~/yp_ann/data/vibe")
INV_SQRT_D = 1.0 / np.sqrt(D)

t0 = time.time()
payload = np.memmap(os.path.join(VIBE, "yahoo-minilm_recon4b.f32"),
                    dtype=np.float32, mode="r").reshape(N, D)
queries = np.fromfile(os.path.join(VIBE, "yahoo-minilm_gt100.queries.f32"),
                      dtype=np.float32).reshape(-1, D)
gt = np.load(os.path.join(VIBE, "yahoo-minilm_gt100.npy")).astype(np.int64)
assert gt.shape == (len(queries), 100), gt.shape

P = np.fromfile(os.path.join(BASE, "rabitq_P_m1.f32"), dtype=np.float32).reshape(D, D)
codes = np.memmap(os.path.join(BASE, "rabitq_codes_m1.u8"), dtype=np.uint8, mode="r").reshape(N, 48)
sv = np.fromfile(os.path.join(BASE, "rabitq_sv_m1.f32"), dtype=np.float32).reshape(N)
nr = np.fromfile(os.path.join(BASE, "rabitq_norm_m1.f32"), dtype=np.float32).reshape(N)
mean = np.fromfile(os.path.join(BASE, "rabitq_mean.f32"), dtype=np.float32)
assert float(np.abs(mean).max()) == 0.0, "centering must be OFF (raw-L2 gt basis)"

raw = np.fromfile(os.path.join(BASE, "cands_c200_c500.bin"), dtype=np.uint32)
nq, ntier = int(raw[0]), int(raw[1])
tiers = [int(x) for x in raw[2:2 + ntier]]
body = raw[2 + ntier:].reshape(nq, sum(tiers))
assert nq == len(queries) == 1000, nq
print(f"[probe] nq={nq} tiers={tiers}", flush=True)

def xbar_of(ids):
    """(2b-1)/sqrt(D) from packed codes; unpackbits big-endian == dim order (recipe convention)."""
    b = np.unpackbits(np.asarray(codes[ids]), axis=1, bitorder="big").astype(np.float32)
    return (2.0 * b - 1.0) * INV_SQRT_D

res = {t: {"est": [], "exact": []} for t in tiers}
sq_loss = []
for qi in range(nq):
    offs = np.concatenate([[0], np.cumsum(tiers)])
    ids_by_tier = {}
    for ti, t in enumerate(tiers):
        ids = body[qi, offs[ti]:offs[ti + 1]].astype(np.int64)
        ids = ids[ids != np.iinfo(np.uint32).max]
        ids_by_tier[t] = np.unique(ids)
    allids = np.unique(np.concatenate([ids_by_tier[t] for t in tiers]))

    # exact L2 keys on the pool (same metric/basis as gt: payload256, raw L2)
    rows = np.asarray(payload[allids])
    d2_all = (rows * rows).sum(1) - 2.0 * rows @ queries[qi]

    # estimator: est_cos = <x̄,q'>/s_v (unit-normalized, no centering);
    # est_L2 = nr_o^2 - 2*nr_o*nr_q*est_cos  (exact identity on raw norms)
    qu = queries[qi] - mean
    nr_q = float(np.linalg.norm(qu)) + 1e-12
    qu = qu / nr_q
    qp = P @ qu  # engine convention: q' = P_j @ q_unit
    est_cos_all = xbar_of(allids) @ qp / sv[allids]
    est_all = nr[allids] ** 2 - 2.0 * nr[allids] * nr_q * est_cos_all

    pos = {int(v): k for k, v in enumerate(allids)}
    gset = set(gt[qi].tolist())
    for t in tiers:
        sub = np.array([pos[int(v)] for v in ids_by_tier[t] if int(v) in pos])
        for name, sc in (("est", est_all), ("exact", d2_all)):
            top = sub[np.argsort(sc[sub])[:100]]  # ascending: L2 keys
            res[t][name].append(sum(1 for v in allids[top] if int(v) in gset) / 100.0)
    if qi % 200 == 0:
        print(f"[probe] {qi}/{nq} ({time.time()-t0:.0f}s)", flush=True)

out = {"nq": nq, "tiers": tiers, "gate": "est@500 >=0.95 green / 0.90-0.95 fall-through / <0.90 park",
       "recall": {}}
for t in tiers:
    out["recall"][t] = {
        "est_mean": float(np.mean(res[t]["est"])),
        "est_min": float(np.min(res[t]["est"])),
        "exact_mean": float(np.mean(res[t]["exact"])),
        "exact_min": float(np.min(res[t]["exact"])),
    }
out["wall_s"] = time.time() - t0
path = os.path.join(BASE, "ceiling_m1.json")
with open(path, "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out["recall"], indent=2))
print(f"=== CEILING PROBE DONE -> {path} ===")
