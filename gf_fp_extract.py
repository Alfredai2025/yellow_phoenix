#!/usr/bin/env python3
"""
GF_FP STEP 2 — extract full frontier-key trajectories for the three density
cells of the banked pops law (stops = 43 + 2107/deg):
    b13_sweep.csv         original f32build a1.10   deg 15.78  (ef2048 cand500 BAND=1)
    b21_sweep_dense_m.csv DENSE-M a1.05             deg 22.61
    b21_sweep_dense_a.csv DENSE-A a1.00             deg 31.15
All: yahoo-minilm n=1,398,832, rabitq2_codes_m1 (native id space), nq1000, ef2048.

Per pop: est walk key (exact engine formula, VERIFIED vs mx3 trace to 2e-4)
and exact payload key (|x|^2 - 2 x.q, payload256.f32 rows = 384 f32).
Per query: pops T, terminal est key, terminal exact key, entry key.

Output: ~/yp_ann/gf_fp/traj_{o,m,a}.npz + extract_report.json
"""
import json
import os
import numpy as np

D = "/Users/mac/yp_ann/data"
L = "/Users/mac/yp_ann/logs"
OUT = "/Users/mac/yp_ann/gf_fp"
os.makedirs(OUT, exist_ok=True)
DIM = 384
ROWB = DIM // 4
N = 1398832

CELLS = {
    "o": dict(csv=f"{L}/b13_sweep.csv", deg=15.78),
    "m": dict(csv=f"{L}/b21_sweep_dense_m.csv", deg=22.61),
    "a": dict(csv=f"{L}/b21_sweep_dense_a.csv", deg=31.15),
}

print("loading shared assets...")
codes = np.memmap(f"{D}/step4/rabitq2_codes_m1.u8", dtype=np.uint8,
                  mode="r").reshape(N, ROWB)
sv = np.memmap(f"{D}/step4/rabitq2_sv_m1.f32", dtype=np.float32, mode="r")
nr = np.memmap(f"{D}/step4/rabitq_norm_m1.f32", dtype=np.float32, mode="r")
P = np.memmap(f"{D}/step4/rabitq_P_m1.f32", dtype=np.float32,
              mode="r").reshape(DIM, DIM)
lv = np.asarray(np.memmap(f"{D}/step4/rabitq2_levels.f32", dtype=np.float32,
                          mode="r"))
queries = np.asarray(np.memmap(f"{D}/vibe/yahoo-minilm_gt100.queries.f32",
                               dtype=np.float32, mode="r").reshape(-1, DIM))
payload = np.memmap(f"{D}/vibe/yahoo-minilm_payload256.f32", dtype=np.float32,
                    mode="r").reshape(N, DIM)
nr_q = np.sqrt((queries.astype(np.float64) ** 2).sum(1)).astype(np.float32)
qu = queries / nr_q[:, None]
qp = (P.astype(np.float64) @ qu.astype(np.float64).T).T.astype(np.float32)
nr2 = (nr.astype(np.float64) ** 2)

def est_keys(qis, nodes):
    """engine-exact est walk keys for (query_idx, node) pairs."""
    out = np.empty(len(nodes))
    lv64 = lv.astype(np.float64)
    for s in range(0, len(nodes), 65536):
        ns = nodes[s:s+65536]
        c = np.empty((len(ns), ROWB, 4))
        for qi_u in np.unique(qis[s:s+65536]):
            mask = qis[s:s+65536] == qi_u
            sub = codes[ns[mask]]
            lut = lv64[None, :] * qp[qi_u].astype(np.float64)[:, None]
            cc = np.empty((sub.shape[0], ROWB, 4))
            base = 4 * np.arange(ROWB)[None, :]
            cc[:, :, 0] = lut[base, (sub >> 6) & 3]
            cc[:, :, 1] = lut[base + 1, (sub >> 4) & 3]
            cc[:, :, 2] = lut[base + 2, (sub >> 2) & 3]
            cc[:, :, 3] = lut[base + 3, sub & 3]
            dot = cc.sum(axis=(1, 2))
            k = nr2[ns[mask]] - 2.0 * nr[ns[mask]].astype(np.float64) \
                * float(nr_q[qi_u]) * (dot / sv[ns[mask]].astype(np.float64))
            out[s:s+65536][mask] = k
    return out

def exact_keys(qis, nodes):
    out = np.empty(len(nodes))
    for s in range(0, len(nodes), 65536):
        ns = nodes[s:s+65536]
        X = payload[ns].astype(np.float64)
        n2 = (X ** 2).sum(1)
        for qi_u in np.unique(qis[s:s+65536]):
            mask = qis[s:s+65536] == qi_u
            d = X[mask] @ queries[qi_u].astype(np.float64)
            out[s:s+65536][mask] = n2[mask] - 2.0 * d
    return out

report = {}
for name, cell in CELLS.items():
    print(f"--- cell {name} deg={cell['deg']} ---")
    q_list, p_list, n_list = [], [], []
    with open(cell["csv"]) as f:
        for line in f:
            parts = line.split(",")
            if len(parts) < 3:
                continue
            q_list.append(int(parts[0])); p_list.append(int(parts[1]))
            n_list.append(int(parts[2]))
    q = np.array(q_list); p = np.array(p_list); n = np.array(n_list)
    order = np.lexsort((p, q))
    q, p, n = q[order], p[order], n[order]
    print(f"rows={len(n)} queries={q.max()+1}")
    ek = est_keys(q, n)
    xk = exact_keys(q, n)
    # per-query arrays, padded
    T = np.bincount(q, minlength=q.max() + 1)
    Tq = T.max()
    QN = len(T)
    K = np.full((QN, Tq), np.nan, dtype=np.float32)   # est keys
    X = np.full((QN, Tq), np.nan, dtype=np.float32)   # exact keys
    idx = np.concatenate([[0], np.cumsum(T)])
    for qi in range(QN):
        s, e = idx[qi], idx[qi + 1]
        K[qi, :e - s] = ek[s:e]
        X[qi, :e - s] = xk[s:e]
    term = K[:, 0].copy()
    for qi in range(QN):
        term[qi] = K[qi, T[qi] - 1]
    np.savez_compressed(
        f"{OUT}/traj_{name}.npz",
        K=K, X=X, T=T.astype(np.int32), deg=cell["deg"],
        pops_mean=float(T.mean()), term_est=term,
        entry=K[:, 0].copy())
    report[name] = dict(
        deg=cell["deg"], queries=int(QN), pops_mean=float(T.mean()),
        pops_p10=float(np.percentile(T, 10)), pops_p90=float(np.percentile(T, 90)),
        entry_mean=float(np.nanmean(K[:, 0])),
        term_mean=float(np.nanmean(term)),
        term_p10=float(np.nanpercentile(term, 10)),
        term_p90=float(np.nanpercentile(term, 90)))
    print(json.dumps(report[name], indent=1))

json.dump(report, open(f"{OUT}/extract_report.json", "w"), indent=1)
print("DONE")
