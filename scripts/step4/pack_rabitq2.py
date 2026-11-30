#!/usr/bin/env python3
"""pack_rabitq2.py — STEP 4b: rotated 2-bit bounded codes (96B @384d, 2026-10-16).

ExRaBitQ-class scout: unit-normalize (NO centering — raw-L2 gt basis, VERIFIED),
random orthogonal rotation P (seeded Haar, REUSES rabitq_P_m1.f32), per-dim 2-bit
Lloyd-Max quantization of rotated coords (levels = GLM4 * sigma_rot, GLM4 = the
4-level Gaussian-Max-Lloyd centroids), per-vector factors:
  s_v = <decoded, o_rot_unit>   (estimator correction, paper ratio form)
  r_v = ||o_rot_unit - decoded|| (empirical bound factor: |est_cos-cos| <= eps0 * r_v/s_v,
                                  eps0 calibrated on queries — theory c0 unknown locally)
Packing: dim d -> byte d//4, two bits at shift (3-(d%4))*2 (MSB-first nibble order).
Estimator (engine): est_cos = <decoded, q'>/s_v with q' = P @ q_unit;
est_L2 key = nr^2 - 2*nr*nr_q*est_cos  (same raw-L2 transform as the 1-bit line).
QA: re-encode bit agreement, estimator pearson/mae, bound proxy ratio (for eps0).
"""
import argparse, hashlib, json, os, time
import numpy as np

# NATIVEd (b27, 2026-10-21): D is a runtime --d argument (default 384, the
# yahoo champion) — one script, any d (128 SIFT native: 32B 2-bit codes).
GLM4 = np.array([-1.5104176, -0.4527802, 0.4527802, 1.5104176], dtype=np.float64)

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--payload", required=True)
    ap.add_argument("--d", type=int, default=384,
                    help="native dimension (default 384 champion; 128 for SIFT native)")
    ap.add_argument("--prefix", default="",
                    help="output filename prefix (NATIVEd namespacing; default none)")
    ap.add_argument("--outdir", default=os.path.expanduser("~/yp_ann/data/step4"))
    ap.add_argument("--chunk", type=int, default=131072)
    args = ap.parse_args()

    t0 = time.time()
    D = args.d
    ROW = D // 4               # 2-bit: 4 dims/byte
    NSEG = max(1, D // 64)     # residual QA segments
    assert D % 4 == 0, f"--d must be a multiple of 4 (got {D})"
    X = np.memmap(args.payload, dtype=np.float32, mode="r").reshape(-1, D)
    n = X.shape[0]
    print(f"[pack2] NATIVEd: payload n={n} D={D} row_bytes={ROW} ({os.path.getsize(args.payload)} B)", flush=True)

    pf = args.prefix
    P_path = os.path.join(args.outdir, f"{pf}rabitq_P_m1.f32")
    P = np.fromfile(P_path, dtype=np.float32).reshape(D, D)
    nr_path = os.path.join(args.outdir, f"{pf}rabitq_norm_m1.f32")
    if not os.path.exists(nr_path):
        nrm = np.empty(n, dtype=np.float32)
        for s in range(0, n, args.chunk):
            xk = np.asarray(X[s:s + args.chunk], dtype=np.float32)
            nrm[s:s + args.chunk] = np.sqrt((xk * xk).sum(axis=1))
        nrm.tofile(nr_path)
    nr = np.fromfile(nr_path, dtype=np.float32)
    print("[pack2] P + raw norms reused (same basis as 1-bit line)", flush=True)

    codes = np.empty((n, ROW), dtype=np.uint8)
    sv = np.empty(n, dtype=np.float32)
    rv = np.empty(n, dtype=np.float32)
    seg_rms = np.zeros(NSEG, dtype=np.float64)

    S = None  # sigma estimate from first chunk
    for s in range(0, n, args.chunk):
        x = np.asarray(X[s:s + args.chunk], dtype=np.float32)
        ou = x / np.maximum(np.sqrt((x * x).sum(axis=1, keepdims=True)), 1e-12)
        o_r = (ou.astype(np.float64) @ P.T.astype(np.float64))  # f64 for stable centroids
        if S is None:
            S = float(np.sqrt((o_r ** 2).mean()))
            levels = (GLM4 * S).astype(np.float32)
            print(f"[pack2] sigma_rot={S:.6f} levels={levels.tolist()}", flush=True)
        # nearest level index per coord
        idx = np.abs(o_r[:, :, None] - levels[None, None, :].astype(np.float64)).argmin(axis=2)
        dec = levels[idx.astype(np.int64)].astype(np.float64)      # decoded rotated vector
        sv[s:s + len(x)] = (dec * o_r).sum(axis=1)
        rv[s:s + len(x)] = np.sqrt(((o_r - dec) ** 2).sum(axis=1))
        idx = idx.astype(np.uint8).reshape(len(x), D)
        packed = (idx[:, 0::4] << 6) | (idx[:, 1::4] << 4) | (idx[:, 2::4] << 2) | idx[:, 3::4]
        codes[s:s + len(x)] = packed.astype(np.uint8)
        r = o_r - dec
        seg = D // NSEG
        for g in range(NSEG):
            seg_rms[g] += (r[:, g * seg:(g + 1) * seg] ** 2).sum()
        if s % (args.chunk * 8) == 0:
            print(f"[pack2] {s}/{n} ({time.time() - t0:.0f}s)", flush=True)

    seg_rms = np.sqrt(seg_rms / n / float(D // NSEG))
    codes.tofile(os.path.join(args.outdir, f"{pf}rabitq2_codes_m1.u8"))
    sv.tofile(os.path.join(args.outdir, f"{pf}rabitq2_sv_m1.f32"))
    rv.tofile(os.path.join(args.outdir, f"{pf}rabitq2_rv_m1.f32"))
    levels.tofile(os.path.join(args.outdir, f"{pf}rabitq2_levels.f32"))

    # QA: re-encode agreement + estimator/bound stats on a sample
    rng = np.random.default_rng(7)
    samp = rng.choice(n, 400, replace=False)
    agree = 0.0
    sv_err = 0.0
    for st in samp:
        o_r = (np.asarray(X[st], dtype=np.float32) / nr[st]).astype(np.float64) @ P.T.astype(np.float64)
        idx = np.abs(o_r[:, None] - levels[None, :].astype(np.float64)).argmin(axis=1).astype(np.uint8)
        packed = (idx[0::4] << 6) | (idx[1::4] << 4) | (idx[2::4] << 2) | idx[3::4]
        agree += float((packed == codes[st]).mean())
        dec = levels[idx]
        sv_err = max(sv_err, float(abs((dec.astype(np.float64) * o_r).sum() - sv[st])))
    # estimator + bound proxy on random pairs (proper nibble decode)
    qs = rng.choice(n, 256, replace=False)
    def decode(rows):
        b = np.repeat(rows[:, None, :], 1, axis=1)
        hi = (rows >> 6) & 3
        mid_hi = (rows >> 4) & 3
        mid_lo = (rows >> 2) & 3
        lo = rows & 3
        idx = np.stack([hi, mid_hi, mid_lo, lo], axis=2).reshape(len(rows), ROW * 4)
        return levels[idx.astype(np.int64)].astype(np.float64)
    est_l, cos_l, bound_l = [], [], []
    for q_i in qs[:128]:
        q = np.asarray(X[q_i], dtype=np.float32)
        qu = (q / np.linalg.norm(q)).astype(np.float64)
        qp = P.T.astype(np.float64) @ qu
        ids_s = rng.choice(n, 256, replace=False)
        dec = decode(codes[ids_s])
        est = (dec @ qp) / sv[ids_s]
        o_rot = (np.asarray(X[ids_s], dtype=np.float32) / nr[ids_s, None]).astype(np.float64) @ P.T.astype(np.float64)
        cos = (o_rot @ qp)
        est_l.extend(est.tolist()); cos_l.extend(cos.tolist())
        bound_l.extend((rv[ids_s] / np.maximum(sv[ids_s], 1e-9)).tolist())
    est_l = np.asarray(est_l); cos_l = np.asarray(cos_l); bound_l = np.asarray(bound_l)
    pearson = float(np.corrcoef(est_l, cos_l)[0, 1])
    mae = float(np.abs(est_l - cos_l).mean())
    viol = np.abs(est_l - cos_l) / np.maximum(bound_l, 1e-9)
    qa = {
        "bit_agree": agree / len(samp),
        "sv_maxerr": sv_err,
        "estimator_nograph": {"pearson": pearson, "mae": mae},
        "bound_proxy": {"mean_rv_over_sv": float(bound_l.mean()),
                        "p99_violation_ratio": float(np.percentile(viol, 99)),
                        "max_violation_ratio": float(viol.max())},
    }
    recipe = {
        "engine": "rabitq2-step4b", "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "n": n, "D": D, "code_bytes": ROW, "bits": 2,
        "convention": {"packing": "dim d -> byte d//4, 2 bits at shift (3-(d%4))*2, MSB-first",
                       "bit_meaning": "code index into rabitq2_levels.f32 (GLM4*sigma_rot)"},
        "centering": "OFF (raw-L2 gt basis)", "sigma_rot": S,
        "estimator": "est_cos = <decoded,q'>/s_v; est_L2 = nr^2 - 2*nr*nr_q*est_cos",
        "bound": "|est_cos-cos| <= eps0 * (r_v/s_v); eps0 calibrated (see bound_proxy)",
        "residual_seg_rms": seg_rms.tolist(),
        "qa": qa,
        "files": {"payload": {"path": args.payload, "sha256": sha256(args.payload)},
                  "P": {"path": P_path, "sha256": sha256(P_path)}},
        "numpy": np.__version__, "wall_s": time.time() - t0,
    }
    with open(os.path.join(args.outdir, "rabitq2_recipe.json"), "w") as f:
        json.dump(recipe, f, indent=2)
    print(f"[pack2] QA: {json.dumps(qa)}", flush=True)
    print(f"=== PACK 2-BIT DONE ({time.time() - t0:.0f}s) ===")

if __name__ == "__main__":
    main()
