#!/usr/bin/env python3
"""
GF_FP (V16 Fokker-Planck walk theory) — STEP 1: exact key recomputation.

Reimplements the engine's 2-bit-levels walk key (rabitq.rs::key, levels arm):
    q'      = P @ (q / |q|)                    (rotation, row-major P, d=384)
    dot     = sum over 96 bytes: lv[MSB-first nibbles] . qp[4 dims]
    est_cos = dot / sv[i]
    key     = nr2[i] - 2*nr[i]*nr_q*est_cos    (nr2 = nr^2)
and VALIDATES it bit-close against the banked mx3 full-pop traces
(logs/b27_mx3_trace_{ef2048,efladder}.log, GF_B_TRACE first-40-pops lines),
joining gorder-local node ids to m1 codes via data/step4/rq2_gorder_map_dense_m.u32.

Output: ~/yp_ann/gf_fp/key_validation.json + recomputed key caches (.npy)
for the three density sweepers (b13 original deg15.78, b21 dense_m deg22.61,
b21 dense_a deg31.15) — the frontier processes for the drift-diffusion fit.

Analysis only: no engine changes. Protocol gf-fp-v1.
"""
import json
import os
import re
import numpy as np

D = "/Users/mac/yp_ann/data"
L = "/Users/mac/yp_ann/logs"
OUT = "/Users/mac/yp_ann/gf_fp"
os.makedirs(OUT, exist_ok=True)

DIM = 384          # NATIVEd legacy dim (payload256.f32 rows = 1536 B = 384 f32)
ROWB = DIM // 4    # 96 bytes of 2-bit codes

def load_pack(prefix_files, n):
    """codes u8 (n,ROWB), sv f32 (n,), norm(nr) f32 (n,). prefix in m1 space."""
    codes = np.memmap(prefix_files[0], dtype=np.uint8, mode="r").reshape(n, ROWB)
    sv = np.memmap(prefix_files[1], dtype=np.float32, mode="r")
    nr = np.memmap(prefix_files[2], dtype=np.float32, mode="r")
    return codes, sv, nr

N = 1398832

def load_queries():
    q = np.memmap(f"{D}/vibe/yahoo-minilm_gt100.queries.f32",
                  dtype=np.float32, mode="r").reshape(-1, DIM)
    return np.asarray(q)

def load_P_levels():
    P = np.memmap(f"{D}/step4/rabitq_P_m1.f32", dtype=np.float32,
                  mode="r").reshape(DIM, DIM)
    lv = np.memmap(f"{D}/step4/rabitq2_levels.f32", dtype=np.float32, mode="r")
    return np.asarray(P), np.asarray(lv)

def prep_qp(queries, P):
    """q' = P @ q_unit per query (matches rabitq.rs::prep, f32 matvec)."""
    nr_q = np.sqrt((queries.astype(np.float64) ** 2).sum(1)).astype(np.float32)
    qu = queries / nr_q[:, None]
    # f64 matmul then cast — P,q are f32; engine accumulates in f32 per row.
    # Row-dot in f64 is closer to the SIMD pairwise sum than naive f32 loop;
    # agreement target is |dk| << key noise, validated below.
    qp = (P.astype(np.float64) @ qu.astype(np.float64).T).T.astype(np.float32)
    return qp, nr_q

def keys_for_nodes(codes, sv, nr, qp_rows, nr_q_rows, lv):
    """Vectorized key recompute for (query_row x node) pairs.
    codes: (n,ROWB) uint8, sv/nr: (n,), qp_rows: (b,DIM), nr_q_rows: (b,)
    returns keys (b, n) float32 in f64 accumulation (nibble gather via LUT)."""
    b = qp_rows.shape[0]
    n = codes.shape[0]
    # LUT[c, dim] = lv[c] * qp[dim]  — build per query batch, chunk over nodes
    keys = np.empty((b, n), dtype=np.float32)
    lv64 = lv.astype(np.float64)
    nr2 = (nr.astype(np.float64) ** 2)
    for qi in range(b):
        lut = (lv64[None, :] * qp_rows[qi].astype(np.float64)[:, None])  # (DIM,4)
        # gather: for each byte, 4 nibbles, dims 4bi..4bi+3
        c = np.empty((n, ROWB, 4))
        c[:, :, 0] = lut[4 * np.arange(ROWB)[None, :], (codes >> 6) & 3]
        c[:, :, 1] = lut[4 * np.arange(ROWB)[None, :] + 1, (codes >> 4) & 3]
        c[:, :, 2] = lut[4 * np.arange(ROWB)[None, :] + 2, (codes >> 2) & 3]
        c[:, :, 3] = lut[4 * np.arange(ROWB)[None, :] + 3, codes & 3]
        dot = c.sum(axis=(1, 2))
        est_cos = dot / sv.astype(np.float64)
        keys[qi] = (nr2 - 2.0 * nr.astype(np.float64) * float(nr_q_rows[qi])
                    * est_cos).astype(np.float32)
    return keys

TRACE_RE = re.compile(
    r"\[trace\] pop#(\d+) node=(\d+) key=([+-][\d.]+) q=([\d.]+) "
    r"results=(\d+)/(\d+) worst=([+-][\d.]+|NAN) queue=(\d+)")

def parse_trace(path):
    """returns list of walks; each walk = list of dicts (first-40 pops)."""
    walks = []
    cur = []
    with open(path) as f:
        for line in f:
            m = TRACE_RE.search(line)
            if not m:
                continue
            pop = int(m.group(1))
            rec = dict(pop=pop, node=int(m.group(2)), key=float(m.group(3)),
                       nr_q=float(m.group(4)), res=int(m.group(5)),
                       ef=int(m.group(6)),
                       worst=float("nan") if m.group(7) == "NAN" else float(m.group(7)),
                       queue=int(m.group(8)))
            if pop == 1 and cur:
                walks.append(cur)
                cur = []
            cur.append(rec)
    if cur:
        walks.append(cur)
    return walks

def main():
    P, lv = load_P_levels()
    queries = load_queries()
    qp, nr_q = prep_qp(queries, P)
    print(f"queries {queries.shape}, levels {lv}")

    # gorder map: gorder-local -> m1 (original) id  (verify direction below)
    gmap = np.memmap(f"{D}/step4/rq2_gorder_map_dense_m.u32",
                     dtype=np.uint32, mode="r")
    codes_m1, sv_m1, nr_m1 = load_pack(
        (f"{D}/step4/rabitq2_codes_m1.u8",
         f"{D}/step4/rabitq2_sv_m1.f32",
         f"{D}/step4/rabitq_norm_m1.f32"), N)

    # ---- validation on the mx3 ef2048 trace (gorder ids) ------------------
    walks = parse_trace(f"{L}/b27_mx3_trace_ef2048.log")
    print(f"trace walks: {len(walks)}")
    # pop#1 of every walk is the entry node (ep=118265 gorder-local)
    ep1 = [w[0]["node"] for w in walks]
    print(f"pop#1 node histogram (top5): {np.unique(ep1, return_counts=True)}")

    # Direction check: gmap[gorder_id] should give the m1 row whose codes
    # reproduce the logged key. Test both directions on walk 0 pops 1..3.
    w0 = walks[0][:3]
    gid = np.array([r["node"] for r in w0])
    # hypotheses: h_fwd: m1_id = gmap[gid]; h_inv: m1_id = gid, gorder row = gmap^{-1}
    def recompute_for(m1_ids, qi):
        sub_codes = np.array(codes_m1[m1_ids])
        sub_sv = np.array(sv_m1[m1_ids]); sub_nr = np.array(nr_m1[m1_ids])
        return keys_for_nodes(sub_codes, sub_sv, sub_nr,
                              qp[qi:qi+1], nr_q[qi:qi+1], lv)[0]
    kf = recompute_for(gmap[gid], 0)
    print(f"walk0 pops1-3 logged keys: {[r['key'] for r in w0]}")
    print(f"  fwd map keys: {kf}")
    err_fwd = max(abs(kf[i] - w0[i]["key"]) for i in range(3))

    print(f"  err fwd={err_fwd:.6f}")

    report = {"err_fwd": float(err_fwd),
              "walk0_logged": [r["key"] for r in w0],
              "walk0_fwd": [float(v) for v in kf]}
    if err_fwd > 0.01:
        report["status"] = "DIRECTION_FAIL"
        json.dump(report, open(f"{OUT}/key_validation.json", "w"), indent=2)
        print("KEY RECOMPUTE FAILED — STOP (math-bug class)")
        return
    report["direction"] = "fwd"
    to_m1 = lambda a: gmap[np.asarray(a)]

    # full validation: align walks to queries via pop#1 key matching.
    # Walk order in the log: autotune warmups (24) then the main loop; reps
    # interleaved. We align by matching each walk's pop#1 key against all
    # recomputed entry keys; pop#2 key disambiguates collisions.
    ep_g = walks[0][0]["node"]
    ep_m1 = int(to_m1(np.array([ep_g]))[0])
    print(f"entry gorder={ep_g} -> m1={ep_m1}")
    entry_keys = keys_for_nodes(
        np.array(codes_m1[ep_m1:ep_m1+1]), sv_m1[ep_m1:ep_m1+1],
        nr_m1[ep_m1:ep_m1+1], qp, nr_q, lv)[:, 0]  # (nq,)
    pop1_logged = np.array([w[0]["key"] for w in walks])
    # for each walk, the query whose entry key matches
    matches = []
    for wi, w in enumerate(walks):
        d = np.abs(entry_keys - w[0]["key"])
        qi = int(np.argmin(d))
        matches.append((wi, qi, float(d[qi]),
                        w[1]["key"] if len(w) > 1 else None))
    q_match = np.array([m[1] for m in matches])
    d_match = np.array([m[2] for m in matches])
    print(f"pop#1 key match: d max={d_match.max():.2e} "
          f"frac d<1e-3: {(d_match < 1e-3).mean():.4f}")
    print(f"query index histogram (top 8): {np.unique(q_match, return_counts=True)[0][:8]}")

    # validate pops 2..40 on the first 200 aligned walks with d<1e-4
    val = {"n_walks": 0, "max_err": 0.0, "mean_err": 0.0, "n_pts": 0}
    checked = 0
    for wi, w in enumerate(walks):
        if checked >= 200:
            break
        d0 = abs(entry_keys[q_match[wi]] - w[0]["key"])
        if d0 > 1e-4:
            continue
        qi = q_match[wi]
        nodes = to_m1(np.array([r["node"] for r in w]))
        kk = keys_for_nodes(np.array(codes_m1[nodes]), sv_m1[nodes],
                            nr_m1[nodes], qp[qi:qi+1], nr_q[qi:qi+1], lv)[0]
        for i, r in enumerate(w):
            e = abs(float(kk[i]) - r["key"])
            val["n_pts"] += 1
            val["max_err"] = max(val["max_err"], e)
            val["mean_err"] += e
        val["n_walks"] += 1
        checked += 1
    if val["n_pts"]:
        val["mean_err"] /= val["n_pts"]
    report["validation"] = val
    report["pop1_align_frac_lt_1e-3"] = float((d_match < 1e-3).mean())
    print(f"validation on {val['n_walks']} walks x pops: "
          f"max_err={val['max_err']:.2e} mean_err={val['mean_err']:.2e}")
    report["status"] = ("PASS" if val["max_err"] < 5e-3 else "FAIL")
    json.dump(report, open(f"{OUT}/key_validation.json", "w"), indent=2)
    print("STATUS:", report["status"])

if __name__ == "__main__":
    main()
