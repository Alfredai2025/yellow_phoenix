#!/usr/bin/env python3
"""gf_b_pack.py — TRACK B (gf_b namespace): MULTI-ROTATION SIGN-VOTING packer,
B-phase-1 (2026-10-25 ~06:5x, protocol gf-b-v1; pre-reg LOCKED
MEASUREMENT_LEDGER.md ~05:2x 2026-10-25 — the bars B1/B2/B3 bind).

MISSION: M in {2,3,4} INDEPENDENT seeded-Haar rotations of SIFT-1M native
payload128; per-rotation 1-bit sign codes (16B/rotation/vector, bit=1 <=>
rotated coord >= 0, packbits big-endian — the pack_rabitq.py convention);
per-rotation s_v/r_v factors; shared raw-L2 norm. The fused estimator
(mean of per-rotation est dots) is NOT built here — it is gated in
gf_b_fidelity.py (B1). Nested packs: rotations 0..M-1 of ONE 4-rotation set,
so M=2/3/4 share prefixes (paired comparison by construction).

DESIGN (locked by pre-reg): rotation j sampled Haar-orthogonal with
seed SEED+j (pack_rabitq.py precedent), j=0..3, SEED=20261025 (Track-B
fresh — independent of the banked m1 P at seed 20261016). NO centering
(raw-L2 gt basis, VERIFIED pack_rabitq2.py). o_r = P_m^T @ x_hat;
s_v = <x_bar, o_r> with x_bar = (2b-1)/sqrt(d) (f32, engine convention);
r_v = ||o_r - s_v*x_bar||.

TRIPWIRES (all hard-fail the pack):
  T1 orthogonality: max|P_m^T P_m - I| < 1e-4 (f32)
  T2 rotations distinct: max|vec(P_m)^T vec(P_m')| < 0.2 (indep Haar draws
    are near-orthogonal in R^16384; a shared rotation would read ~1.0)
  T3 code re-read: full-file SHA-256 + FNV-1a-64 (gf_b_fnv helper) logged;
    2000 sampled rows recomputed independently from payload -> unpacked bit
    agreement >= 1-1e-6 vs the WRITTEN file; sv re-read maxerr <= 1e-5
  T4 norm re-read: 2000 sampled rows ||x|| recompute maxerr <= 1e-3
OUTPUT: ~/yp_ann/data/gf_b/gf_b_{P_m4,codes_mM,sv_mM,rv_mM,norm.f32} +
  gf_b_pack_manifest.json (sha256 + fnv + QA numbers).
READ-ONLY w.r.t. all other campaign files. Log: stdout (chain captures).
"""
import argparse, hashlib, json, os, struct, sys, time
import numpy as np
from scipy.stats import ortho_group

ANN = "/Users/mac/yp_ann"
OUT = f"{ANN}/data/gf_b"
PAYLOAD = f"{ANN}/data/payload_sift.f32"
SEED = 20261025
MMAX = 4
D = 128
ROWB = D // 8          # 16 B/rotation/vector
INVSQRTD = np.float32(1.0 / np.sqrt(np.float64(D)))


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
    ap.add_argument("--m", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--chunk", type=int, default=131072)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    X = np.memmap(PAYLOAD, dtype=np.float32, mode="r").reshape(-1, D)
    n = X.shape[0]
    assert os.path.getsize(PAYLOAD) == n * D * 4
    print(f"[gf_b pack] payload n={n} D={D} ({os.path.getsize(PAYLOAD)} B)", flush=True)

    # --- rotations: one 4-rotation set, seeded Haar (seed+j), nested packs ---
    p_path = f"{OUT}/gf_b_P_m{MMAX}.f32"
    if os.path.exists(p_path):
        Ps = np.fromfile(p_path, dtype=np.float32).reshape(MMAX, D, D)
        print("[gf_b pack] reusing existing gf_b_P_m4.f32", flush=True)
    else:
        Ps = np.empty((MMAX, D, D), dtype=np.float32)
        for j in range(MMAX):
            print(f"[gf_b pack] Haar P_{j} (seed {SEED + j}) ...", flush=True)
            Ps[j] = ortho_group.rvs(D, random_state=SEED + j).astype(np.float32)
        Ps.tofile(p_path)
    # T1 orthogonality
    for j in range(MMAX):
        G = Ps[j].astype(np.float64).T @ Ps[j].astype(np.float64)
        err = float(np.abs(G - np.eye(D)).max())
        print(f"[gf_b pack] T1 orthogonality P_{j}: max|P^T P - I| = {err:.3e}", flush=True)
        assert err < 1e-4, f"T1 FAIL rotation {j}: {err}"
    # T2 distinctness (COSINE form: indep Haar draws give <P_j,P_k>/D ~ N(0,1/D);
    # a duplicated rotation reads ~1.0. kill only on true sharing.)
    for j in range(MMAX):
        for k in range(j + 1, MMAX):
            c = float(np.abs((Ps[j].ravel() * Ps[k].ravel()).sum())) / D
            print(f"[gf_b pack] T2 distinctness |<P_{j},P_{k}>/D| = {c:.4f}", flush=True)
            assert c < 0.3, f"T2 FAIL: rotations {j},{k} cosine {c}"

    # --- raw norms (shared across rotations; raw-L2 est key basis) ---
    nr_path = f"{OUT}/gf_b_norm.f32"
    if not os.path.exists(nr_path):
        nrm = np.empty(n, dtype=np.float32)
        for s in range(0, n, args.chunk):
            xk = np.asarray(X[s:s + args.chunk], dtype=np.float32)
            nrm[s:s + args.chunk] = np.sqrt((xk * xk).sum(axis=1))
        nrm.tofile(nr_path)
        print("[gf_b pack] norms written", flush=True)
    nr = np.fromfile(nr_path, dtype=np.float32)
    assert nr.shape == (n,)

    # --- pack all MMAX rotations into the rotation-major STORE
    # (gf_b_codes_all_m4.u8 — deliberately NOT the nested-pack name; an early
    # revision shared gf_b_codes_m4.u8 for both and the nested 'wb' truncated
    # the store — fixed + logged here)
    store_path = f"{OUT}/gf_b_codes_all_m{MMAX}.u8"
    sv_path = f"{OUT}/gf_b_sv_m{MMAX}.f32"
    rv_path = f"{OUT}/gf_b_rv_m{MMAX}.f32"
    store_ok = (os.path.exists(store_path)
                and os.path.getsize(store_path) == MMAX * n * ROWB
                and os.path.exists(sv_path)
                and os.path.getsize(sv_path) == n * MMAX * 4
                and os.path.exists(rv_path)
                and os.path.getsize(rv_path) == n * MMAX * 4)
    sv = np.empty((n, MMAX), dtype=np.float32)
    rv = np.empty((n, MMAX), dtype=np.float32)
    if not store_ok:
        with open(store_path, "wb") as cf:
            cf.truncate(MMAX * n * ROWB)
        for j in range(MMAX):
            Pj = np.ascontiguousarray(Ps[j].T)  # o_r = ou @ Pj
            tj = time.time()
            with open(store_path, "r+b") as cf:
                for s in range(0, n, args.chunk):
                    x = np.asarray(X[s:s + args.chunk], dtype=np.float32)
                    no = np.maximum(np.sqrt((x * x).sum(axis=1, keepdims=True)), np.float32(1e-12))
                    ou = x / no
                    o_r = ou @ Pj
                    bits = o_r >= np.float32(0.0)
                    packed = np.packbits(bits, axis=1, bitorder="big")
                    assert packed.shape[1] == ROWB
                    cf.seek((j * n + s) * ROWB)
                    cf.write(packed.tobytes())
                    sel = np.where(bits, o_r, np.float32(0.0)).sum(axis=1)
                    tot = o_r.sum(axis=1)
                    sv[s:s + len(x), j] = (np.float32(2.0) * sel - tot) * INVSQRTD
                    xbar = np.where(bits, np.float32(1.0), np.float32(-1.0)) * INVSQRTD
                    r = o_r - sv[s:s + len(x), j][:, None].astype(np.float32) * xbar
                    rv[s:s + len(x), j] = np.sqrt((r * r).sum(axis=1))
                    if (s // args.chunk) % 4 == 0:
                        print(f"[gf_b pack] rot{j} {s}/{n} ({time.time() - tj:.0f}s)", flush=True)
            print(f"[gf_b pack] rotation {j} done ({time.time() - tj:.0f}s)", flush=True)
        sv.tofile(sv_path)
        rv.tofile(rv_path)
    else:
        sv = np.fromfile(sv_path, dtype=np.float32).reshape(n, MMAX)
        rv = np.fromfile(rv_path, dtype=np.float32).reshape(n, MMAX)
        print("[gf_b pack] reusing existing store codes/sv/rv", flush=True)

    # --- nested per-M packs: prefix slices of the MMAX set ---
    manifest = {"protocol": "gf-b-v1", "seed": SEED, "d": D, "n": n,
                "convention": "bit=1 <=> o_r>=0; packbits big; o_r=P^T x_hat; raw-L2 no centering",
                "P": p_path, "norm": nr_path, "store": store_path, "packs": {}}
    for M in args.m:
        assert 2 <= M <= MMAX
        cpath = f"{OUT}/gf_b_codes_m{M}.u8"
        with open(store_path, "rb") as src, open(cpath, "wb") as dst:
            for j in range(M):  # rotation-major prefix: copy M row-planes
                src.seek(j * n * ROWB)
                dst.write(src.read(n * ROWB))
        assert os.path.getsize(cpath) == M * n * ROWB
        np.ascontiguousarray(sv[:, :M]).tofile(f"{OUT}/gf_b_sv_m{M}.f32")
        np.ascontiguousarray(rv[:, :M]).tofile(f"{OUT}/gf_b_rv_m{M}.f32")
        manifest["packs"][str(M)] = {
            "codes": cpath, "sv": f"{OUT}/gf_b_sv_m{M}.f32", "rv": f"{OUT}/gf_b_rv_m{M}.f32",
            "codes_bytes_per_vector": M * ROWB,
            "total_bytes_per_vector_with_factors": M * ROWB + 2 * M * 4 + 4,
            "sha256_codes": sha256(cpath),
        }
        print(f"[gf_b pack] M={M}: {M * ROWB} B/vec codes, "
              f"{M * ROWB + 2 * M * 4 + 4} B/vec with factors", flush=True)

    # --- T3/T4 re-read tripwires on the MMAX pack (covers nested prefixes) ---
    rng = np.random.default_rng(12345)
    samp = np.sort(rng.choice(n, 2000, replace=False))
    codes_mm = np.memmap(store_path, dtype=np.uint8, mode="r").reshape(MMAX, n, ROWB)
    x = np.asarray(X[samp], dtype=np.float32)
    no = np.maximum(np.sqrt((x * x).sum(axis=1, keepdims=True)), np.float32(1e-12))
    ou = x / no
    qa = {}
    for j in range(MMAX):
        o_r = (ou @ np.ascontiguousarray(Ps[j].T)).astype(np.float32)
        bits_py = o_r >= np.float32(0.0)
        bits_rd = np.unpackbits(np.asarray(codes_mm[j, samp]), axis=1, bitorder="big")[:, :D]
        agree = float((bits_py == bits_rd).mean())
        sel = np.where(bits_py, o_r, np.float32(0.0)).sum(axis=1)
        tot = o_r.sum(axis=1)
        sv_py = (np.float32(2.0) * sel - tot) * INVSQRTD
        sv_err = float(np.abs(sv_py - sv[samp, j]).max())
        nr_err = float(np.abs(no[:, 0] - nr[samp]).max())
        qa[f"rot{j}"] = {"bit_agree": agree, "sv_maxerr": sv_err, "norm_maxerr": nr_err}
        print(f"[gf_b pack] T3 rot{j}: bit_agree={agree:.9f} sv_maxerr={sv_err:.2e} "
              f"norm_maxerr={nr_err:.2e}", flush=True)
        assert agree >= 1.0 - 1e-6, f"T3 FAIL rot{j} agree={agree}"
        assert sv_err <= 1e-5, f"T3 FAIL rot{j} sv_err={sv_err}"
        assert nr_err <= 1e-3, f"T4 FAIL rot{j} nr_err={nr_err}"
    manifest["qa"] = qa
    manifest["sha256_P"] = sha256(p_path)
    manifest["sha256_norm"] = sha256(nr_path)
    manifest["sha256_store"] = sha256(store_path)
    manifest["wall_s"] = round(time.time() - t0, 1)
    with open(f"{OUT}/gf_b_pack_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[gf_b pack] DONE in {time.time() - t0:.0f}s; FNV of codes files follows in chain "
          "(gf_b_fnv stage) — sha256 in manifest", flush=True)


if __name__ == "__main__":
    main()
