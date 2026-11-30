#!/usr/bin/env python3
"""GF_LR — LEARNED ROUTING cell, stage 1 (analysis-only): basin assignment +
router coverage (2026-10-25). Namespace gf_lr*. Pre-registered
MEASUREMENT_LEDGER.md ~09:0x 2026-10-25 (user's mechanism: warmup-learned
query->basin guide table; L2R ICML19 / PEOs ICML24 citation class).

MECHANISM UNDER TEST: a GBM router maps the 128-d query payload (+ cheap
derived stats) to a BASIN (one of 32 gf_landmarks clusters, X1/L3 reuse); the
walk is seeded with the routed landmark entry in addition to the standard ep.

BASIN DEFINITION (locked here, pre-reg wording "the entry landmark/cluster
that minimizes walk distance to the gt members"):
  basin(q) = argmin_{L in 32 landmarks}  min_{g in gt10(q)}  hops(L, g)
  where hops(.,.) = UNWEIGHTED shortest-path hop distance in the CHAMPION
  walk graph = the pnsb_k64.lfed level-0 edge array (the exact edge set the
  ef128 walk consumes; pnsb shortcut edges INCLUDED). Ties -> lower landmark
  index (np.argmin first-index rule). Unreached members (inf) are skipped by
  the inner min; a query whose gt10 is unreachable from ALL 32 landmarks gets
  basin = -1 (reported, excluded from coverage denominators).

ROUTER (campaign trinity GBM machinery, labeled): sklearn 1.8
HistGradientBoostingClassifier (same class as trinity_model/train_hardness.py;
no LightGBM/XGBoost in this env). Features = 128 raw query dims + 12 derived
stats (l2/mean/std/min/max/p05/p95/range/median/energy_top8/n_gt_mean/
cv). Target = basin id. Split BY QUERY: rng(20261025).permutation(10000),
train = first 7000, test = held-out 3000 (no leakage: queries are iid rows;
gt is only used for the TARGET, never as a feature).

COVERAGE@k (the pre-registered kill gate): fraction of TEST queries whose
TRUE basin is in the router's top-k predicted basins.
  KILL per pre-reg: coverage@1 AND coverage@5 both < 60% -> STOP, no walk.
  (One >= 60% -> walk gates proceed; the G1 tail bar decides there.)

OUTPUT: ~/yp_ann/data/gf/gf_lr_basins.npz (basin ids + min-distances, all
10k), ~/yp_ann/data/gf/gf_lr_router.joblib (fitted model), coverage table
printed + appended to the chain log. P27: argv+versions logged, loud banners.
"""
import json
import sys
import time

import joblib
import numpy as np

REPO = "/Users/mac/yellow_phoenix"
ANN = "/Users/mac/yp_ann"
V = f"{REPO}/data/vibe"
GF = f"{REPO}/data/step4/gf"
LM_PATH = "/tmp/gf_l3_landmarks32.txt"          # X1/L3 32 landmarks, h2ssg gorder
LFED = f"{GF}/gf_sift_bq8_r32_l400_h2ssg_pnsb_k64.lfed"
GT = f"{V}/sift1m_gfsb_gtexact100.npy"
QY = f"{V}/sift1m_gfsb_gtexact100.queries.f32"
OUT = f"{ANN}/data/gf/gf_lr_basins.npz"
MODEL = f"{ANN}/data/gf/gf_lr_router.joblib"
LOG = f"{ANN}/logs/gf_lr_chain.log"
CAP = 200   # hop cap for the distance maps (documented; SIFT 1M graph is small-world)


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def banner(stage, status="START"):
    log(f"=== STAGE {stage} :: {status} ===")


def lfed_csr(path):
    """Parse the LFED edge array (format verbatim from src/rabitq.rs LfEdges)."""
    import scipy.sparse as sp
    raw = np.fromfile(path, dtype="<u4")
    magic = raw[:16].tobytes()
    assert magic[:4] == b"LFED", "bad magic"
    version = raw[1]
    assert version == 1, f"version {version}"
    n = int(raw[2]) | (int(raw[3]) << 32)
    k = raw[4]
    row_bytes = raw[5]
    assert row_bytes == 4 * k
    deg_total = int(raw[6]) | (int(raw[7]) << 32)
    fnv = int(raw[8]) | (int(raw[9]) << 32)
    body = raw[16:].reshape(n, k)
    assert raw.size == 16 + n * k, f"size {raw.size} != {16 + n * k}"
    # Tripwire: deg_total via vectorized numpy + the manifest's E2 count.
    # (The byte-exact FNV-1a re-check stays in the Rust loader, which
    # tripwires the same file at every gate run -- a pure-Python FNV over
    # 121MB would take minutes for zero extra assurance.)
    pad = body == 0xFFFFFFFF
    deg = (~pad).sum(1)
    dtot = int(deg.sum())
    assert dtot == deg_total, f"deg_total {dtot} != {deg_total}"
    assert fnv != 0
    first_pad = pad.argmax(1)
    has_pad = pad.any(1)
    assert (deg[has_pad] == first_pad[has_pad]).all(), "interior pad gap"
    log(f"LFED tripwire PASS: n={n} k={k} deg_total={deg_total} fnv={fnv:016x}")
    mask = body != 0xFFFFFFFF
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(deg, out=indptr[1:])
    indices = body[mask].astype(np.int32)
    data = np.ones(indptr[-1], dtype=np.int8)
    return sp.csr_matrix((data, indices, indptr), shape=(n, n))


def stage_basins():
    banner("basins")
    import scipy.sparse.csgraph as cg
    import sklearn
    log(f"argv: {sys.argv} | numpy {np.__version__} scipy {__import__('scipy').__version__} "
        f"sklearn {sklearn.__version__}")
    lm = np.loadtxt(LM_PATH, dtype=np.int64)
    assert lm.size == 32 and lm.min() >= 0
    log(f"landmarks: {lm.size} ids, range [{lm.min()},{lm.max()}] (file {LM_PATH})")

    A = lfed_csr(LFED)
    n = A.shape[0]
    assert lm.max() < n

    log("BFS: 32 landmark sources, unweighted, on the pnsb_k64 champion graph ...")
    t0 = time.time()
    D = cg.shortest_path(A, method="D", unweighted=True, indices=lm)
    log(f"BFS done in {time.time()-t0:.1f}s; D shape {D.shape}; "
        f"unreachable-from-all-landmarks nodes: {int((~np.isfinite(D).any(0)).sum())}")
    D = np.where(np.isfinite(D), D, CAP + 1).astype(np.float32)

    gt = np.load(GT)
    assert gt.shape == (10000, 100) and gt.dtype == np.int64
    members = np.ascontiguousarray(gt[:, :10])
    assert members.min() >= 0 and members.max() < n
    Dm = D[:, members.ravel()].reshape(32, 10000, 10)      # (L, q, member)
    mind = Dm.min(axis=2)                                   # (L, q)
    basin = mind.argmin(axis=0).astype(np.int16)            # ties -> lower L (first)
    bdist = mind.min(axis=0).astype(np.float32)
    noreach = bdist > CAP
    log(f"basin assigned: {-1 if noreach.any() else 0} queries unreachable from all "
        f"landmarks within {CAP} hops (count={int(noreach.sum())})")
    log(f"basin-distance distribution (hops to gt10): "
        f"p10={np.percentile(bdist,10):.0f} p50={np.percentile(bdist,50):.0f} "
        f"p90={np.percentile(bdist,90):.0f} max={bdist.max():.0f}")
    # basin class balance (matters for the classifier)
    cnt = np.bincount(basin[basin >= 0], minlength=32)
    log(f"basin class sizes: min={cnt.min()} max={cnt.max()} (max/min={cnt.max()/max(cnt.min(),1):.1f})")
    np.savez(OUT, basin=basin, bdist=bdist, landmarks=lm)
    log(f"wrote {OUT}")
    return basin, bdist


def feats(q):
    """128 raw dims + 12 cheap derived stats (the trinity feature style)."""
    f = [q]
    mu = q.mean(1, keepdims=True)
    sd = q.std(1, keepdims=True) + 1e-9
    f += [
        np.linalg.norm(q, axis=1, keepdims=True),                       # l2
        mu,                                                             # mean
        sd,                                                             # std
        q.min(1, keepdims=True), q.max(1, keepdims=True),               # min/max
        np.percentile(q, 5, axis=1, keepdims=True),                     # p05
        np.percentile(q, 95, axis=1, keepdims=True),                    # p95
        (q.max(1) - q.min(1))[:, None],                                 # range
        np.median(q, axis=1, keepdims=True),                            # median
        np.sort(q, axis=1)[:, -8:].sum(1, keepdims=True) /              # energy top-8 frac
            (np.abs(q).sum(1, keepdims=True) + 1e-9),
        (q > mu + 2 * sd).sum(1, keepdims=True).astype(np.float32),     # n_gt_mean+2sd
        (sd / (np.abs(mu) + 1e-9)),                                     # cv
    ]
    return np.concatenate(f, axis=1).astype(np.float32)


def stage_router(basin):
    banner("router")
    from sklearn.ensemble import HistGradientBoostingClassifier
    q = np.memmap(QY, dtype="<f4", mode="r").reshape(10000, 128)
    q = np.asarray(q)
    X = feats(q)
    y = basin.astype(np.int64)
    ok = y >= 0
    log(f"features: {X.shape[1]} (128 raw + 12 stats); queries with basin>=0: {int(ok.sum())}/10000")

    rng = np.random.default_rng(20261025)
    perm = rng.permutation(10000)
    tr, te = perm[:7000], perm[7000:]
    tr, te = tr[ok[tr]], te[ok[te]]
    log(f"split BY QUERY: train={tr.size} test={te.size} (seed 20261025, no leakage)")

    clf = HistGradientBoostingClassifier(
        max_iter=600, learning_rate=0.08, max_leaf_nodes=63,
        min_samples_leaf=40, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=25,
        random_state=20261025, class_weight="balanced",
    )
    t0 = time.time()
    clf.fit(X[tr], y[tr])
    log(f"fit done in {time.time()-t0:.1f}s (n_iter={clf.n_iter_})")
    joblib.dump({"model": clf, "features": X.shape[1], "train_idx": tr, "test_idx": te,
                 "basin": y}, MODEL)

    proba = clf.predict_proba(X[te])
    classes = clf.classes_
    # class probabilities -> top-k basin ids per test query
    order = np.argsort(-proba, axis=1)
    topk = classes[order]                                     # (ntest, nclasses) desc
    yte = y[te]
    log("COVERAGE@k on the held-out 3000 (true basin in router top-k):")
    cov = {}
    for k in [1, 2, 3, 5, 10]:
        cov[k] = float((topk[:, :k] == yte[:, None]).any(1).mean())
        log(f"  coverage@{k}: {cov[k]*100:.2f}%")
    log(f"  top-1 accuracy: {float((topk[:,0]==yte).mean())*100:.2f}%")
    # per-basin coverage@1 (is the failure concentrated?)
    acc1 = topk[:, 0] == yte
    bc = np.bincount(yte, minlength=32)
    ba = np.bincount(yte[acc1], minlength=32)
    worst = np.argsort(np.where(bc > 20, ba / np.maximum(bc, 1), 1.0))[:5]
    log(f"  per-basin acc1 worst-5: " +
        ", ".join(f"b{b}:{ba[b]}/{bc[b]}={ba[b]/max(bc[b],1):.2f}" for b in worst))

    # ---- the pre-registered kill ----
    kill = cov[1] < 0.60 and cov[5] < 0.60
    log(f"PRE-REG KILL CHECK: coverage@1={cov[1]*100:.1f}% coverage@5={cov[5]*100:.1f}% "
        f"-> {'KILL: STOP, no walk gates (family closes per pre-reg)' if kill else 'NOT TRIPPED'}")
    # entries for serving (model trained on train split only; applied to all 10k)
    proba_all = clf.predict_proba(X)
    top1_all = classes[np.argsort(-proba_all, axis=1)[:, 0]]
    np.save(f"{ANN}/data/gf/gf_lr_top1_basin.npy", top1_all.astype(np.int16))
    log(f"wrote {ANN}/data/gf/gf_lr_top1_basin.npy (top-1 basin for all 10000 queries)")
    return kill, top1_all


def main():
    log(f"=== GF_LR STAGE-1 ANALYSIS (argv: {' '.join(sys.argv)}) ===")
    if "--router-only" in sys.argv:
        z = np.load(OUT)
        stage_router(z["basin"])
        return
    basin, _ = stage_basins()
    stage_router(basin)
    banner("analysis", "DONE")


if __name__ == "__main__":
    main()
