#!/usr/bin/env python3
"""gf_b_fidelity.py — TRACK B B-phase-1 FIDELITY GATE B1 (protocol gf-b-v1;
pre-reg LOCKED MEASUREMENT_LEDGER.md ~05:2x 2026-10-25). SCOUT/analysis grade
(no timing claims; fidelity is machine-independent).

GATE B1: pearson(fused-est, exact-L2) >= 0.94 at <= 64 codes-bytes/vector,
per M in {2,3,4}. THE VARIANCE HYPOTHESIS TEST: the M rotations' sign errors
e_m = est_cos_m - cos must be near-independent — this gate MEASURES the full
4x4 error-correlation matrix; if any off-diagonal |corr| > 0.3 the variance
argument dies and the codec family is reported KILLED WITH THAT EVIDENCE.

SAMPLE: nq=10000 (sift1m_gfsb_gtexact100.queries.f32), 2048 stratified
nodes/query (SC1 convention) -> 20.48M (query,node) samples >= 20k bar.
All packs share ONE nested rotation set (gf_b_pack.py), so M=2/3/4 are paired
by construction. 2-bit anchor (the champion estimator, its own P/levels/sv,
sift1m_native_rabitq2_*) measured on the SAME samples as the protocol anchor
(banked 0.9395 class). Single-rotation 1-bit (m=0 of the same set) is the
control (banked 0.7435 class).

ESTIMATORS (rot m): est_cos_m = <x_bar_m, P_m qhat>/s_v_m, x_bar_m=(2b-1)/sqrt(d)
  VOTE (gated):    est_cos = mean_m est_cos_m            (plain mean)
  VOTE (secondary): est_cos = sum(w_m est_cos_m)/sum(w_m), w_m = s_v_m^2
Justification gated here: inverse-variance weighting is optimal only when the
per-draw variances differ; by rotational symmetry the sign-error variance of
draw m given (xhat,qhat) depends only on (cos, d), NOT on m — so the BLUE is
the plain equal-weight mean (documented in the report).
KEY: est_L2 = nr^2 - 2*nr*nr_q*est_cos  (raw-L2 convention; +nr_q^2 constant
irrelevant to pearson). TRUTH: f64 exact ||x-q||^2 from payload_sift.f32.
"""
import json, os, sys, time
import numpy as np

ANN = "/Users/mac/yp_ann"
OUT = f"{ANN}/data/gf_b"
REPO = "/Users/mac/yellow_phoenix"
DS = f"{REPO}/data/step4_sift"
V = f"{REPO}/data/vibe"
PAYLOAD = f"{ANN}/data/payload_sift.f32"
QUERIES = f"{V}/sift1m_gfsb_gtexact100.queries.f32"
D = 128
MMAX = 4
ROWB = D // 8
NQ = 10000
SAMPLE = 2048
BAR = 0.94
CORR_KILL = 0.3

# 2-bit anchor (champion estimator basis)
A_COD = f"{DS}/sift1m_native_rabitq2_codes_m1.u8"
A_LVL = f"{DS}/sift1m_native_rabitq2_levels.f32"
A_SV = f"{DS}/sift1m_native_rabitq2_sv_m1.f32"
A_P = f"{DS}/sift1m_native_rabitq_P_m1.f32"


def pearson5(n, sx, sy, sxx, syy, sxy):
    cov = sxy - sx * sy / n
    vx = sxx - sx * sx / n
    vy = syy - sy * sy / n
    if vx <= 0 or vy <= 0:
        return float("nan")
    return cov / np.sqrt(vx * vy)


def main():
    t0 = time.time()
    print(f"[gf_b gate] PROTOCOL=gf-b-v1 B1 fidelity; argv={sys.argv}", flush=True)
    nq = int(os.environ.get("GF_B_NQ", NQ))
    sample = int(os.environ.get("GF_B_SAMPLE", SAMPLE))

    X = np.memmap(PAYLOAD, dtype=np.float32, mode="r").reshape(-1, D)
    n = X.shape[0]
    Q = np.memmap(QUERIES, dtype=np.float32, mode="r").reshape(-1, D)
    nq = min(nq, Q.shape[0])
    nr = np.fromfile(f"{OUT}/gf_b_norm.f32", dtype=np.float32)
    sv = np.fromfile(f"{OUT}/gf_b_sv_m{MMAX}.f32", dtype=np.float32).reshape(n, MMAX)
    Ps = np.fromfile(f"{OUT}/gf_b_P_m{MMAX}.f32", dtype=np.float32).reshape(MMAX, D, D)
    codes = np.memmap(f"{OUT}/gf_b_codes_m{MMAX}.u8", dtype=np.uint8, mode="r").reshape(MMAX, n, ROWB)
    # 2-bit anchor
    a_codes = np.memmap(A_COD, dtype=np.uint8, mode="r").reshape(n, D // 4)
    a_lvl = np.fromfile(A_LVL, dtype=np.float32).astype(np.float64)
    a_sv = np.fromfile(A_SV, dtype=np.float32)
    a_P = np.fromfile(A_P, dtype=np.float32).reshape(D, D)
    print(f"[gf_b gate] n={n} nq={nq} sample={sample} -> {nq * sample / 1e6:.2f}M dots", flush=True)

    # --- banked-protocol axis AMENDMENT (same-day, ~07:2x): the banked 0.9395
    # champion number is pearson(est_COS, true_COS) POOLED (rabitq2_recipe.json
    # qa.estimator_nograph, mae 0.0148 in cos units — L2 units would be ~1e5).
    # The est_L2 axis stays primary (pre-reg text); the cos axis is reported
    # as the banked-comparable statistic. Same sample, same pass.
    variants_cos = ["1bit_m0", "2bit_anchor"] + [f"mean_M{M}" for M in (2, 3, 4)]
    acc_cos = {v: np.zeros((nq, 6), dtype=np.float64) for v in variants_cos}
    mae_cos = {v: 0.0 for v in variants_cos}

    variants = (["1bit_m0", "2bit_anchor"]
                + [f"mean_M{M}" for M in (2, 3, 4)]
                + [f"svwt_M{M}" for M in (2, 3, 4)])
    acc = {v: np.zeros((nq, 5), dtype=np.float64) for v in variants}  # n,sx,sy,sxx,syy? -> n,sx,sy,sxx,sxy + syy
    acc = {v: np.zeros((nq, 6), dtype=np.float64) for v in variants}  # n sx sy sxx syy sxy
    mae = {v: 0.0 for v in variants}
    # global error-correlation accumulators (4 rotations)
    Se = np.zeros(MMAX, dtype=np.float64)
    See = np.zeros((MMAX, MMAX), dtype=np.float64)
    n_err = 0
    # fused-error variance check: var(mean e_m) vs var(e_0)/M
    S_fuse = {M: [0.0, 0.0] for M in (2, 3, 4)}  # sum, sumsq

    step = n // sample
    for qi in range(nq):
        q = np.asarray(Q[qi], dtype=np.float32)
        nr_q = float(np.sqrt((q.astype(np.float64) ** 2).sum()))
        qhat = (q / np.float32(nr_q)).astype(np.float32)
        rows = (qi * 2654435761 % step + np.arange(sample) * step) % n
        Xs = np.ascontiguousarray(X[rows]).astype(np.float64)         # [s,D] truth
        nr_s = nr[rows].astype(np.float64)
        L2 = ((Xs - q.astype(np.float64)[None, :]) ** 2).sum(axis=1)
        cos_t = (Xs @ q.astype(np.float64)) / (nr_s * nr_q)
        # per-rotation 1-bit est_cos
        ec = np.empty((sample, MMAX), dtype=np.float64)
        for m in range(MMAX):
            bits = np.unpackbits(np.ascontiguousarray(codes[m, rows]), axis=1, bitorder="big")[:, :D].astype(np.float32)
            qp = (Ps[m] @ qhat).astype(np.float32)                    # q' = P qhat
            d = (np.float32(2.0) * (bits @ qp) - np.float32(qp.sum())) * np.float32(1.0 / np.sqrt(D))
            ec[:, m] = d.astype(np.float64) / sv[rows, m].astype(np.float64)
        est = {
            "1bit_m0": ec[:, 0],
            "2bit_anchor": None,  # filled below
        }
        for M in (2, 3, 4):
            est[f"mean_M{M}"] = ec[:, :M].mean(axis=1)
            w = sv[rows, :M].astype(np.float64) ** 2
            est[f"svwt_M{M}"] = (ec[:, :M] * w).sum(axis=1) / w.sum(axis=1)
        # 2-bit anchor
        cb = np.ascontiguousarray(a_codes[rows])
        idx = np.empty((sample, D), dtype=np.int64)
        idx[:, 0::4] = (cb >> 6) & 3
        idx[:, 1::4] = (cb >> 4) & 3
        idx[:, 2::4] = (cb >> 2) & 3
        idx[:, 3::4] = cb & 3
        dec = a_lvl[idx]
        qp2 = (a_P @ qhat).astype(np.float64)
        est["2bit_anchor"] = (dec @ qp2) / a_sv[rows].astype(np.float64)
        # per-query accumulators (x = est_L2, y = exact L2)
        for v in variants:
            eL2 = nr_s ** 2 - 2.0 * nr_s * nr_q * est[v]
            a = acc[v][qi]
            a[0] = sample
            a[1] = eL2.sum(); a[2] = L2.sum()
            a[3] = (eL2 * eL2).sum(); a[4] = (L2 * L2).sum(); a[5] = (eL2 * L2).sum()
            mae[v] += float(np.abs(eL2 - L2).sum())
            if v in acc_cos:
                ec_v = est[v]
                a = acc_cos[v][qi]
                a[0] = sample
                a[1] = ec_v.sum(); a[2] = cos_t.sum()
                a[3] = (ec_v * ec_v).sum(); a[4] = (cos_t * cos_t).sum(); a[5] = (ec_v * cos_t).sum()
                mae_cos[v] += float(np.abs(ec_v - cos_t).sum())
        # error correlation (est_cos space)
        e = ec - cos_t[:, None]
        Se += e.sum(axis=0)
        See += e.T @ e
        n_err += sample
        for M in (2, 3, 4):
            f = e[:, :M].mean(axis=1)
            S_fuse[M][0] += float(f.sum()); S_fuse[M][1] += float((f * f).sum())
        if (qi + 1) % 2000 == 0:
            print(f"[gf_b gate] {qi + 1}/{nq} ({time.time() - t0:.0f}s)", flush=True)

    # ---- correlation matrix ----
    Ee = Se / n_err
    Ve = See / n_err - np.outer(Ee, Ee)
    sd = np.sqrt(np.diag(Ve))
    C = Ve / np.outer(sd, sd)
    max_off = max(abs(C[i, j]) for i in range(MMAX) for j in range(MMAX) if i != j)

    report = {"protocol": "gf-b-v1", "n": n, "nq": nq, "sample": sample,
              "ndots": nq * sample, "bar_pearson": BAR, "corr_kill": CORR_KILL,
              "variants": {}, "error_corr": C.tolist(),
              "err_bias": Ee.tolist(), "err_sd": sd.tolist(),
              "max_offdiag_err_corr": max_off}
    print("[gf_b gate] ==== B1 FIDELITY TABLE (pearson of est_L2 vs exact-L2) ====", flush=True)
    for v in variants:
        A = acc[v]
        pooled = pearson5(A[:, 0].sum(), A[:, 1].sum(), A[:, 2].sum(),
                          A[:, 3].sum(), A[:, 4].sum(), A[:, 5].sum())
        pq = np.array([pearson5(A[i, 0], A[i, 1], A[i, 2], A[i, 3], A[i, 4], A[i, 5])
                       for i in range(nq)])
        m = mae[v] / (nq * sample)
        report["variants"][v] = {"pearson_pooled": pooled, "pearson_worst": float(np.nanmin(pq)),
                                 "pearson_p05": float(np.nanpercentile(pq, 5)),
                                 "pearson_median": float(np.nanmedian(pq)), "mae_L2": m}
        print(f"[gf_b] {v:12s} pooled={pooled:.6f} worst={np.nanmin(pq):.6f} "
              f"p05={np.nanpercentile(pq, 5):.6f} med={np.nanmedian(pq):.6f} mae={m:.6f}", flush=True)
    print("[gf_b gate] ==== COS AXIS (banked-protocol: pearson(est_cos, true_cos)) ====", flush=True)
    for v in variants_cos:
        A = acc_cos[v]
        pooled = pearson5(A[:, 0].sum(), A[:, 1].sum(), A[:, 2].sum(),
                          A[:, 3].sum(), A[:, 4].sum(), A[:, 5].sum())
        pq = np.array([pearson5(A[i, 0], A[i, 1], A[i, 2], A[i, 3], A[i, 4], A[i, 5])
                       for i in range(nq)])
        m = mae_cos[v] / (nq * sample)
        report["variants"][v]["cos_pearson_pooled"] = pooled
        report["variants"][v]["cos_pearson_worst"] = float(np.nanmin(pq))
        report["variants"][v]["cos_mae"] = m
        print(f"[gf_b] cos {v:12s} pooled={pooled:.6f} worst={np.nanmin(pq):.6f} mae={m:.6f}", flush=True)
    print(f"[gf_b gate] ==== ERROR CORRELATION (e_m = est_cos_m - cos), n={n_err} ====", flush=True)
    for i in range(MMAX):
        print("[gf_b] corr row %d: %s" % (i, " ".join(f"{C[i, j]:+.4f}" for j in range(MMAX))), flush=True)
    print(f"[gf_b gate] max off-diagonal |corr| = {max_off:.4f} (kill threshold {CORR_KILL})", flush=True)
    print(f"[gf_b gate] err bias per rotation: {np.array2string(Ee, precision=5)}", flush=True)
    v0 = Ve[0, 0]
    for M in (2, 3, 4):
        fm = S_fuse[M][0] / n_err
        fv = S_fuse[M][1] / n_err - fm ** 2
        print(f"[gf_b gate] var(e_0)={v0:.6e}  var(mean_M{M})={fv:.6e}  "
              f"var(e_0)/M={v0 / M:.6e}  ratio={fv / (v0 / M):.3f}", flush=True)
        report[f"var_ratio_M{M}"] = fv / (v0 / M)
    report["var_e0"] = v0
    # ---- B1 verdicts ----
    print("[gf_b gate] ==== B1 VERDICT (bar: pearson >= 0.94 vs exact-L2, codes <= 64B/vec) ====", flush=True)
    verdicts = {}
    for M in (2, 3, 4):
        p = report["variants"][f"mean_M{M}"]["pearson_pooled"]
        pw = report["variants"][f"mean_M{M}"]["pearson_worst"]
        b = M * ROWB
        ok = p >= BAR and b <= 64
        verdicts[M] = {"pearson_pooled": p, "pearson_worst": pw, "codes_bytes": b,
                       "pass": bool(ok)}
        print(f"[gf_b] B1 M={M} ({b}B/vec): pooled {p:.6f} worst {pw:.6f} "
              f"-> {'PASS' if ok else 'FAIL'}", flush=True)
    report["B1"] = verdicts
    any_pass = any(v["pass"] for v in verdicts.values())
    corr_dead = max_off > CORR_KILL
    report["verdict"] = ("B1_PASS" if any_pass else "B1_FAIL") + ("_CORRELATED_ERRORS" if corr_dead else "")
    report["wall_s"] = round(time.time() - t0, 1)
    print(f"[gf_b gate] VERDICT: {report['verdict']} (any M passes: {any_pass}; "
          f"errors correlated>0.3: {corr_dead})", flush=True)
    with open(f"{OUT}/gf_b_fidelity_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"[gf_b gate] report -> {OUT}/gf_b_fidelity_report.json ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
