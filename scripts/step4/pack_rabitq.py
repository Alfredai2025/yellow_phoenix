#!/usr/bin/env python3
"""pack_rabitq.py — Yellow Phoenix STEP 4 packer (DAY 1, council build list §6 v2).

RaBitQ (Gao & Long, SIGMOD'24, arXiv 2405.12497) error-corrected 1-bit codes:
  - D=384 → 48B codes (6 x u64, NO zero-padding; fresh packer kills the BE-u64 hack)
  - random orthogonal P (seeded scipy Haar QR), m independent rotations (m=1,2,4)
  - per-vector factor s_v = <ō, o> stored (f32) — estimator <o,q> ≈ <ō,q>/s_v
  - query-side: dithered uniform SQ at b_q=4 (Eq.18, randomized rounding — mandatory)
  - centering: global mean (IVF-centroid stand-in, documented) + per-row unit norm

Convention (ONE, asserted end-to-end; recorded in rabitq_recipe.json):
  bit=1  ⟺  rotated coord o_r[i] >= 0   (x̄ = (2b-1)/√D, ō = x̄)
  packing: np.packbits(bitorder='big') → byte i//8, bit 7-(i%8)
           = identical to in-house bits1 corpus convention (byte-per-dim MSB-first).
  In-register u64 word w (dims 64w..64w+64) = u64::from_be_bytes(file[8w..8w+8]).

Outputs (all under --outdir, default ~/yp_ann/data/step4):
  rabitq_P_m{m}.f32      [m,384,384] f32 LE   (P_j; engine rotates q' = P_j @ q_unit)
  rabitq_codes_m{m}.u8   [m,N,48] u8          (rotation-major code planes)
  rabitq_sv_m{m}.f32     [N,m] f32 LE         (s_v per vector per rotation)
  rabitq_mean.f32        [384] f32 LE         (global mean, f32-rounded, RELOADED for centering)
  rabitq_recipe.json     convention + sha256 + stats + estimator/bound doc
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
from scipy.stats import ortho_group

PAYLOAD = os.path.expanduser("~/yp_ann/data/vibe/yahoo-minilm_recon4b.f32")
# NATIVEd (b27, 2026-10-21): D is a runtime --d argument (default 384, the
# yahoo champion) — one script, any d (128 SIFT native: 16B codes).
SQ_BQ = 4                # paper default (Theorem 3.3 / §5.2.5: b_q=4 error negligible)


def sha256(path, _bs=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(_bs)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, required=True, choices=[1, 2, 4])
    ap.add_argument("--d", type=int, default=384,
                    help="native dimension (default 384 champion; 128 for SIFT native)")
    ap.add_argument("--queries", default=os.path.expanduser(
        "~/yp_ann/data/vibe/yahoo-minilm_gt100.queries.f32"),
        help="query file for the estimator QA (must be d-dim rows)")
    ap.add_argument("--prefix", default="",
                    help="output filename prefix (NATIVEd namespacing; default none)")
    ap.add_argument("--seed", type=int, default=20261016)
    ap.add_argument("--payload", default=PAYLOAD)
    ap.add_argument("--center", action="store_true", help="global-mean centering (default OFF: gt basis is raw L2; keeps <o_raw,q_raw>=|o||q|cos exact)")
    ap.add_argument("--outdir", default=os.path.expanduser("~/yp_ann/data/step4"))
    ap.add_argument("--chunk", type=int, default=131072)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    t0 = time.time()
    D = args.d
    assert D % 64 == 0, f"--d must be a multiple of 64 (got {D})"
    WORDS = D // 64          # u64 words, D/8 bytes per row
    print(f"[pack] NATIVEd: D={D} row_bytes={D // 8}", flush=True)

    X = np.memmap(args.payload, dtype=np.float32, mode="r").reshape(-1, D)
    n = X.shape[0]
    print(f"[pack] payload n={n} D={D} ({os.path.getsize(args.payload)} B)", flush=True)

    # --- global mean. Skipped unless --center: the campaign gt basis is RAW L2
    #     (yahoo-minilm.cfg.json: normalize:false), so packing must keep
    #     <o_raw,q_raw> = ||o||*||q||*cos exact — centering would break the identity.
    pf = args.prefix
    mean_path = os.path.join(args.outdir, f"{pf}rabitq_mean.f32")
    if args.center:
        if os.path.exists(mean_path):
            mu = np.fromfile(mean_path, dtype=np.float32)
            assert mu.shape == (D,), "mean file dims"
            print("[pack] reusing existing rabitq_mean.f32", flush=True)
        else:
            acc = np.zeros(D, dtype=np.float64)
            for s in range(0, n, args.chunk):
                acc += np.asarray(X[s:s + args.chunk], dtype=np.float64).sum(axis=0)
            mu = (acc / n).astype(np.float32)   # f32 rounding of the f64 mean
            mu.tofile(mean_path)
    else:
        mu = np.zeros(D, dtype=np.float32)
        mu.tofile(mean_path)
        print("[pack] centering OFF (raw-L2 gt basis)", flush=True)
    mu64 = mu.astype(np.float64)

    # --- rotation matrices (seeded Haar; rotation j uses seed+j) ---
    p_path = os.path.join(args.outdir, f"{pf}rabitq_P_m{args.m}.f32")
    if os.path.exists(p_path):
        Ps = np.fromfile(p_path, dtype=np.float32).reshape(args.m, D, D)
        assert Ps.shape == (args.m, D, D)
        print(f"[pack] reusing existing {p_path}", flush=True)
    else:
        Ps = np.empty((args.m, D, D), dtype=np.float32)
        for j in range(args.m):
            print(f"[pack] sampling Haar P_{j} (seed {args.seed + j}) ...", flush=True)
            Ps[j] = ortho_group.rvs(D, random_state=args.seed + j).astype(np.float32)
        Ps.tofile(p_path)

    codes_path = os.path.join(args.outdir, f"{pf}rabitq_codes_m{args.m}.u8")
    sv_path = os.path.join(args.outdir, f"{pf}rabitq_sv_m{args.m}.f32")
    inv_sqrt_d = 1.0 / np.sqrt(np.float64(D))

    # --- raw per-row norms (est_L2 = nr_o^2 - 2*nr_o*nr_q*est_cos needs them at rank time)
    nr_path = os.path.join(args.outdir, f"{pf}rabitq_norm_m{args.m}.f32")
    if not os.path.exists(nr_path):
        nrm = np.empty(n, dtype=np.float32)
        for s in range(0, n, args.chunk):
            xk = np.asarray(X[s:s + args.chunk], dtype=np.float32)
            nrm[s:s + args.chunk] = np.sqrt((xk * xk).sum(axis=1))
        nrm.tofile(nr_path)
        print(f"[pack] raw norms -> {nr_path}", flush=True)
    nr_raw = np.fromfile(nr_path, dtype=np.float32)

    # --- pass per rotation: center→normalize→rotate→sign→pack; s_v; residual stats ---
    seg_ss = np.zeros((args.m, WORDS), dtype=np.float64)  # per-segment residual sum-of-squares
    seg_cnt = np.zeros((args.m, WORDS), dtype=np.float64)
    s_v_all = np.empty((n, args.m), dtype=np.float32)
    norms_min, norms_max = np.inf, 0.0

    # pre-create code file at exact size so partial runs are visible
    with open(codes_path, "wb") as cf:
        cf.truncate(args.m * n * WORDS * 8)

    for j in range(args.m):
        Pj = np.ascontiguousarray(Ps[j].T)  # row i = P[i,:]; we want o_r = P^T o → use P.T for sgemm
        tj = time.time()
        with open(codes_path, "r+b") as cf:
            for s in range(0, n, args.chunk):
                x = np.asarray(X[s:s + args.chunk], dtype=np.float32)
                xc = x - mu                                          # f32 centering (same as engine)
                norms = np.sqrt((xc.astype(np.float32) ** 2).sum(axis=1, keepdims=True))
                norms = np.maximum(norms, 1e-12)
                ou = (xc / norms).astype(np.float32)                 # unit rows
                if s == 0:
                    norms_min = float(norms.min()); norms_max = float(norms.max())
                o_r = ou @ Pj                                        # f32 sgemm, o_r = P^T o_unit
                bits = o_r >= 0.0                                    # bit=1 ⟺ coord >= 0
                packed = np.packbits(bits, axis=1, bitorder="big")   # [chunk,48]
                assert packed.shape[1] == WORDS * 8
                cf.seek((j * n + s) * WORDS * 8)
                cf.write(packed.tobytes())
                # s_v = <(2b-1)/√D, o_r>  (ROTATED space — paper's <ō,o>)
                sel = np.where(bits, o_r, np.float32(0.0)).sum(axis=1)
                tot = o_r.sum(axis=1)
                sv = ((2.0 * sel - tot) * inv_sqrt_d).astype(np.float32)
                s_v_all[s:s + args.chunk, j] = sv
                # residual r = o_r - s_v·x̄ (rotated space); per-segment sum-of-squares
                xbar = np.where(bits, np.float32(1.0), np.float32(-1.0)).astype(np.float32) \
                    * np.float32(inv_sqrt_d)
                r = o_r - sv[:, None].astype(np.float32) * xbar
                r64 = r.astype(np.float64) ** 2
                for w in range(WORDS):
                    seg_ss[j, w] += r64[:, 64 * w:64 * (w + 1)].sum()
                    seg_cnt[j, w] += r64[:, 64 * w:64 * (w + 1)].size
                if (s // args.chunk) % 4 == 0:
                    print(f"[pack] m{args.m} rot{j} {s}/{n} ({time.time()-tj:.0f}s)", flush=True)
        print(f"[pack] rotation {j} done ({time.time()-tj:.0f}s)", flush=True)

    s_v_all.tofile(sv_path)

    # --- self-check: convention roundtrip on sampled rows + estimator QA (no graph) ---
    rng = np.random.default_rng(12345)
    samp = np.sort(rng.choice(n, 2000, replace=False))
    codes_mm = np.memmap(codes_path, dtype=np.uint8, mode="r").reshape(args.m, n, WORDS * 8)
    x = np.asarray(X[samp], dtype=np.float32)
    xc = x - mu
    norms = np.sqrt((xc ** 2).sum(axis=1, keepdims=True))
    ou = (xc / norms).astype(np.float32)
    qa = {}
    for j in range(args.m):
        o_r_s = (ou @ np.ascontiguousarray(Ps[j].T)).astype(np.float32)
        bits_py = o_r_s >= 0.0
        bits_rd = np.unpackbits(np.asarray(codes_mm[j, samp]), axis=1, bitorder="big")[:, :D]
        agree = (bits_py == bits_rd).mean()
        sv_py = ((2.0 * np.where(bits_py, o_r_s, 0.0).sum(1) - o_r_s.sum(1)) * inv_sqrt_d)
        sv_rd = s_v_all[samp, j]
        sv_err = float(np.abs(sv_py - sv_rd).max())
        qa[f"rot{j}"] = {"bit_agree": float(agree), "sv_maxerr": sv_err}
        assert agree >= 1.0 - 1e-6, f"CONVENTION ROUNDTRIP FAILED rot{j}: agree={agree}"
    # estimator QA: exact-xbar IP estimate vs true IP (b_q=∞ analog) on 128
    # queries. Skipped (LOUD) when the query file does not exist or is not
    # d-dim — e.g. a native-d pack without a matching query sidecar yet.
    qs = None
    if os.path.exists(args.queries) and os.path.getsize(args.queries) % (D * 4) == 0:
        qs = np.memmap(args.queries, dtype=np.float32, mode="r").reshape(-1, D)[:128]
    else:
        print(f"[pack] estimator QA SKIPPED: {args.queries} missing or not {D}-dim rows", flush=True)
    ip_true, ip_est = [], []
    sv_samp = s_v_all[samp, 0]
    codes0 = np.unpackbits(np.asarray(codes_mm[0, samp]), axis=1, bitorder="big")[:, :D]
    xbar0 = np.where(codes0 == 1, np.float32(1.0), np.float32(-1.0)).astype(np.float32) \
        * np.float32(inv_sqrt_d)   # bit=1 → x̄_b=1 → +1/√D
    for qi in range(0 if qs is None else len(qs)):
        qu = qs[qi].astype(np.float32)
        qu = qu / max(np.sqrt((qu ** 2).sum()), 1e-12)
        qc = (qu - mu).astype(np.float32)
        qc = qc / max(np.sqrt((qc ** 2).sum()), 1e-12)
        qr = (qc @ np.ascontiguousarray(Ps[0].T)).astype(np.float32)
        ip_true.append((ou * qc).sum(1))
        ip_est.append((xbar0 * qr[None, :]).sum(1) / np.maximum(sv_samp, 1e-6))
    if qs is not None:
        ip_true = np.stack(ip_true)   # [128,2000]
        ip_est = np.stack(ip_est)
        corr = np.corrcoef(ip_true.ravel(), ip_est.ravel())[0, 1]
        mae = float(np.abs(ip_true - ip_est).mean())
        qa["estimator_nograph"] = {"pearson": float(corr), "mae_random2k": mae}

    recipe = {
        "engine": "rabitq-step4", "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "n": n, "D": D, "code_bytes": WORDS * 8, "m": args.m, "seed": args.seed,
        "bq": SQ_BQ,
        "convention": {
            "bit_meaning": "bit=1 ⟺ rotated coord >= 0; x̄=(2b-1)/√D; ō=x̄",
            "packing": "np.packbits bitorder='big'; byte i//8 bit 7-(i%8); "
                       "Rust u64 word w = u64::from_be_bytes(bytes[8w..8w+8]); dim 64w+b ↔ bit 63-b",
        },
        "centering": {"method": "global-mean (f32-rounded) + per-row L2 unit norm",
                      "mean_file": "rabitq_mean.f32",
                      "data_norms_first_chunk": [norms_min, norms_max]},
        "estimator": "est(<o,q>) = <x̄, q̄>/s_v (paper Eq.13 ratio form; s_v=<ō,o> stored)",
        "sq_query": {"bq": SQ_BQ,
                     "dither": "q̄_u = floor((q′-v_l)/Δ + u), u~U[0,1) (Eq.18 randomized rounding)",
                     "delta": "(v_r - v_l)/(2^bq - 1)"},
        "bound": "ε(v) = sqrt(1-s_v²)/s_v · ε₀/√(D-1); ε₀=1.9 theory, empirical calib DAY 3",
        "residual_seg_rms": {f"rot{j}_seg{w}": float(np.sqrt(seg_ss[j, w] / max(seg_cnt[j, w], 1)))
                             for j in range(args.m) for w in range(WORDS)},
        "s_v_stats": {f"rot{j}": {"min": float(s_v_all[:, j].min()),
                                  "mean": float(s_v_all[:, j].mean()),
                                  "max": float(s_v_all[:, j].max())} for j in range(args.m)},
        "qa": qa,
        "files": {
            "payload": {"path": args.payload, "sha256": sha256(args.payload)},
            "P": {"path": p_path, "sha256": sha256(p_path)},
            "codes": {"path": codes_path, "sha256": sha256(codes_path)},
            "sv": {"path": sv_path, "sha256": sha256(sv_path)},
            "mean": {"path": mean_path, "sha256": sha256(mean_path)},
        },
        "numpy": np.__version__, "scipy": __import__("scipy").__version__,
        "wall_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.outdir, "rabitq_recipe.json"), "w") as f:
        json.dump(recipe, f, indent=2)
    print(f"[pack] QA: {json.dumps(qa)}", flush=True)
    print(f"=== PACK m={args.m} DONE ({time.time()-t0:.0f}s) ===", flush=True)


if __name__ == "__main__":
    main()
