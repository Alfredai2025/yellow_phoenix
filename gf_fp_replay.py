#!/usr/bin/env python3
"""GF_FP STEP 4 — exact-semantics walk replay.

Replays the champion batch-path walk (rabitq.rs search_layer, tau=0, prune off,
vskip semantics preserved for visited order, sequential pops) in Python using:
  * graph layer-0 edges parsed from the .ypfl (v3+ format, load_ypfl schema)
  * est walk keys = the VERIFIED gf_fp_keys formula (f64 dot; the engine's
    12-bit pair-sum kernel differs by ~1e-3 — the pops-distribution check
    vs the banked sweeper T quantifies the estimator-noise replay gap)
  * admission verbatim: per-32-block worst0 freeze, ascending admit sweep,
    `cur < ef || rk < worst0` for BOTH pools (tau=0), lazy results eviction
    at block end, terminal check per pop before expansion

Instrumented per pop: cd (frontier key), worst (results worst), queue len,
admits (cand/res), block count. Per walk: T, fill pop (results first reach ef),
terminal key. Saves replay_{cell}.npz for the theory fit + gate checks.
"""
import json
import os
import time
import heapq
import numpy as np

D = "/Users/mac/yp_ann/data"
L = "/Users/mac/yp_ann/logs"
OUT = "/Users/mac/yp_ann/gf_fp"
os.makedirs(OUT, exist_ok=True)
DIM = 384
ROWB = DIM // 4
N = 1398832
EF = 2048

CELLS = {
    # original graph (deg 15.78): native m1 id space
    "o": dict(graph=f"{D}/vibe/yahoo_pq96_vamana_r64l200_f32build.ypfl",
             sweep=f"{L}/b13_sweep.csv", deg=15.78,
             codes=f"{D}/step4/rabitq2_codes_m1.u8",
             sv=f"{D}/step4/rabitq2_sv_m1.f32", nr=f"{D}/step4/rabitq_norm_m1.f32"),
    # DENSE-M (deg 22.61): graph survives ONLY as the gorder relabel — replay
    # in gorder-local id space on the gorder codes (the gorder map validated
    # in gf_fp_keys: codes_gorder[i] == codes_m1[gmap[i]], same edge set).
    "m": dict(graph=f"{D}/vibe/yahoo_dense_m_r64_a105_gorder.ypfl",
             sweep=f"{L}/b21_sweep_dense_m.csv", deg=22.61,
             codes=f"{D}/step4/rq2_codes_gorder_dense_m.u8",
             sv=f"{D}/step4/rabitq2_sv_gorder_dense_m.f32",
             nr=f"{D}/step4/rabitq2_norm_gorder_dense_m.f32"),
    # DENSE-A (deg 31.15): graph file deleted in disk hygiene — replay not
    # possible; trajectory stats from gf_fp_extract only.
    "a": dict(graph=None, sweep=f"{L}/b21_sweep_dense_a.csv", deg=31.15, codes=None),
}

def load_ypfl_layer0(path):
    """returns (edges int32 (E,), off int32 (n+1,), ep int, n_layers, version)"""
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"YPFL", magic
        v = f.read(1)[0]
        hdr = np.frombuffer(f.read(8 * 7), dtype="<u8")
        dim, m, efc, efs, num_layers, ep_raw, node_count = [int(x) for x in hdr]
        if v == 4:
            f16_len = int(np.frombuffer(f.read(8), dtype="<u8")[0])
            f.seek(f16_len * 2, 1)
        else:
            arena_len = int(np.frombuffer(f.read(8), dtype="<u8")[0])
            f.seek(arena_len * 4, 1)
        assert v != 2, "v2 not supported here"
        f.seek(node_count * 16, 1)  # id u64 + off u64 per node
        # layer 0
        edges_len = int(np.frombuffer(f.read(8), dtype="<u8")[0])
        raw = np.frombuffer(f.read(edges_len * 8), dtype="<u4").reshape(-1, 2)
        edges = raw[:, 0].astype(np.int64)
        off = np.frombuffer(f.read(4 * (node_count + 1)), dtype="<u4").astype(np.int64)
    return edges, off, (None if ep_raw == 2**64 - 1 or ep_raw >= node_count else ep_raw), num_layers, v, node_count

print("loading query/rotation assets...")
P = np.memmap(f"{D}/step4/rabitq_P_m1.f32", dtype=np.float32,
              mode="r").reshape(DIM, DIM)
lv = np.asarray(np.memmap(f"{D}/step4/rabitq2_levels.f32", dtype=np.float32, mode="r"))
queries = np.asarray(np.memmap(f"{D}/vibe/yahoo-minilm_gt100.queries.f32",
                               dtype=np.float32, mode="r").reshape(-1, DIM))
nr_q = np.sqrt((queries.astype(np.float64) ** 2).sum(1))
qu = queries / nr_q[:, None]
QP = (P.astype(np.float64) @ qu.astype(np.float64).T).T  # (nq, DIM)

def load_cell_assets(cell):
    codes = np.memmap(cell["codes"], dtype=np.uint8, mode="r").reshape(-1, ROWB)
    sv = np.memmap(cell["sv"], dtype=np.float32, mode="r").astype(np.float64)
    nr = np.memmap(cell["nr"], dtype=np.float32, mode="r").astype(np.float64)
    return codes, sv, nr, nr ** 2

def est_key_batch(qi, nodes, codes, sv, nr, nr2):
    """est keys for node ids (int array) — f64 exact-dot formula (VALIDATED)."""
    sub = np.asarray(codes[nodes])
    lut = lv.astype(np.float64)[None, :] * QP[qi][:, None]
    c = np.empty((len(nodes), ROWB, 4))
    base = 4 * np.arange(ROWB)[None, :]
    c[:, :, 0] = lut[base, (sub >> 6) & 3]
    c[:, :, 1] = lut[base + 1, (sub >> 4) & 3]
    c[:, :, 2] = lut[base + 2, (sub >> 2) & 3]
    c[:, :, 3] = lut[base + 3, sub & 3]
    dot = c.sum(axis=(1, 2))
    return nr2[nodes] - 2.0 * nr[nodes] * nr_q[qi] * (dot / sv[nodes])

def replay(edges, off, ep, qi, codes, sv, nr, nr2, ef=EF, tau=0.0, instrument=True):
    """returns dict(T, fill, term_key, per-pop arrays)."""
    candidates = []          # min-heap of (key, node)
    results = []             # max-heap of (-key, node)
    visited = np.zeros(off.shape[0] - 1, dtype=bool)
    key_cache = {}

    def key(v):
        k = key_cache.get(v)
        if k is None:
            k = float(est_key_batch(qi, np.array([v]), codes, sv, nr, nr2)[0])
            key_cache[v] = k
        return k

    d0 = key(ep)
    heapq.heappush(candidates, (d0, ep))
    heapq.heappush(results, (-d0, ep))
    visited[ep] = True
    pops = 0
    fill = None
    rec = dict(t=[], cd=[], worst=[], qlen=[], admits=[], reslen=[])
    while candidates:
        cd, cidx = heapq.heappop(candidates)
        pops += 1
        worst = -results[0][0]
        if len(results) >= ef and cd > worst:
            rec["t"].append(pops); rec["cd"].append(cd)
            rec["worst"].append(worst)
            rec["qlen"].append(len(candidates))
            rec["admits"].append(0); rec["reslen"].append(len(results))
            break
        if fill is None and len(results) >= ef:
            fill = pops
        n_ad = 0
        s, e = off[cidx], off[cidx + 1]
        nbrs = edges[s:e]
        for b0 in range(0, len(nbrs), 32):
            block = nbrs[b0:b0 + 32]
            live = [int(t) for t in block if not visited[t]]
            for t in live:
                visited[t] = True
            if not live:
                continue
            rk = est_key_batch(qi, np.array(live), codes, sv, nr, nr2)
            order = np.argsort(rk, kind="stable")
            len0 = len(results)
            worst0 = -results[0][0] if results else float("inf")
            nres = 0
            for oi in order:
                k = float(rk[oi]); t = int(live[oi])
                cur = len0 + nres
                res_ok = cur < ef or k < worst0
                cand_ok = cur < ef or k < worst0 + tau
                if not res_ok and not cand_ok:
                    break
                if cand_ok:
                    heapq.heappush(candidates, (k, t))
                    n_ad += 1
                if res_ok:
                    heapq.heappush(results, (-k, t))
                    nres += 1
            while len(results) > ef:
                heapq.heappop(results)
        rec["t"].append(pops); rec["cd"].append(cd)
        rec["worst"].append(-results[0][0] if results else float("nan"))
        rec["qlen"].append(len(candidates))
        rec["admits"].append(n_ad); rec["reslen"].append(len(results))
    return dict(T=pops, fill=fill if fill is not None else pops,
                term_key=rec["cd"][-1],
                rec=rec if instrument else None)

def measured_T(sweep_path):
    Ts = []
    last_q, c = None, 0
    with open(sweep_path) as f:
        for line in f:
            p = line.split(",")
            if len(p) < 3:
                continue
            q = int(p[0])
            if last_q is None:
                last_q = q
            if q != last_q:
                Ts.append(c); c = 0; last_q = q
            c += 1
    Ts.append(c)
    return np.array(Ts)

report = {}
for name, cell in CELLS.items():
    if cell["graph"] is None:
        print(f"[{name}] deg {cell['deg']}: graph deleted — replay skipped "
              f"(trajectory stats only)")
        continue
    t0 = time.time()
    edges, off, ep, nlayers, ver, ncnt = load_ypfl_layer0(cell["graph"])
    codes_c, sv_c, nr_c, nr2_c = load_cell_assets(cell)
    print(f"[{name}] graph v{ver} layers={nlayers} n={ncnt} ep={ep} "
          f"E={len(edges)} avgdeg={len(edges)/ncnt:.2f} ({time.time()-t0:.1f}s)")
    Ts, fills, terms = [], [], []
    nq_replay = 1000
    for qi in range(nq_replay):
        r = replay(edges, off, ep, qi, codes_c, sv_c, nr_c, nr2_c)
        Ts.append(r["T"]); fills.append(r["fill"]); terms.append(r["term_key"])
        if qi == 0:
            import pickle
            with open(f"{OUT}/replay_q0_{name}.pkl", "wb") as fo:
                pickle.dump(r["rec"], fo)
    Ts = np.array(Ts); fills = np.array(fills); terms = np.array(terms)
    Tm = measured_T(cell["sweep"])
    np.savez_compressed(f"{OUT}/replay_{name}.npz", T=Ts, fill=fills, term=terms)
    report[name] = dict(
        deg=cell["deg"], avgdeg_graph=float(len(edges) / ncnt),
        replay_pops_mean=float(Ts.mean()), replay_pops_p10=float(np.percentile(Ts, 10)),
        replay_pops_p90=float(np.percentile(Ts, 90)),
        meas_pops_mean=float(Tm.mean()), meas_pops_p10=float(np.percentile(Tm, 10)),
        meas_pops_p90=float(np.percentile(Tm, 90)),
        fill_mean=float(fills.mean()), term_mean=float(terms.mean()),
        pops_rel_err=float(abs(Ts.mean() - Tm.mean()) / Tm.mean()))
    print(f"[{name}] replay T={Ts.mean():.1f} (p10 {np.percentile(Ts,10):.0f} p90 "
          f"{np.percentile(Ts,90):.0f})  measured T={Tm.mean():.1f}  "
          f"rel err {report[name]['pops_rel_err']*100:.1f}%  "
          f"fill={fills.mean():.1f} term={terms.mean():.4f} ({time.time()-t0:.0f}s)")

json.dump(report, open(f"{OUT}/replay_report.json", "w"), indent=1)
print("DONE")
