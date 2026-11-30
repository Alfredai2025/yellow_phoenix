#!/usr/bin/env python3
"""VINES PROFILES — build + eval the three equilibrium configs at 1.27M.

  edge     512 hash + OPQ64 vine                128 B/doc  (phone-class RAM)
  standard 512 hash + 4 vines + dual-hash feat  320 B/doc  (laptop; existing data/vines)
  max      512 hash + OPQ128 + lad96 + f16 + 1k 448 B/doc  (this Mac, headroom spent)

Gate per profile (same float-oracle teacher, exam-excluded pairs).
Eval reuses the cached own-space gt (data/vines/eval_qidx_gt.npy).
Canonical feature order (must match yp_vines): ham, ham_r, [ham1k, ham1k_r],
[opq_z, opq_r], [pq_z, pq_r], [lad_z, lad_r], [f16_z, f16_r], dense.
"""
import os, json, time, argparse
import numpy as np
import faiss

ROOT = "/Users/mac/yellow_phoenix"
K = 200
SEED = 31337
N_TRAIN_Q = 15_000
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.0f}s]", *a, flush=True)

PROFILES = {
    "edge":     dict(opq=64, pq=0, lad=0, f16=0, hash1024=False, out="data/vines_edge"),
    "standard": dict(opq=64, pq=64, lad=96, f16=16, hash1024=True, out="data/vines"),
    "max":      dict(opq=128, pq=0, lad=96, f16=16, hash1024=True, out="data/vines_max"),
}

def build_profile(name, spec):
    out = os.path.join(ROOT, spec["out"])
    os.makedirs(out, exist_ok=True)
    log(f"=== BUILD {name} -> {spec['out']} ({spec}) ===")
    E = np.asarray(np.load(os.path.join(ROOT, "data/paper_embeddings_arxiv_1m.npy"), mmap_mode="r"), dtype=np.float32)
    N = len(E)
    En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
    rng_eval = np.random.default_rng(SEED)
    eval_q = rng_eval.choice(N, 1000, replace=False)
    np.save(os.path.join(out, "eval_qidx.npy"), eval_q)
    H512 = np.ascontiguousarray(np.load(os.path.join(ROOT, "data/itq_hashes_1m_arxiv.npy"), mmap_mode="r")).view(np.uint64)

    def shortlist(qi, K=K):
        ham = np.bitwise_count(H512 ^ H512[qi]).sum(axis=1)
        ham[qi] = 1 << 30
        top = np.argpartition(ham, K)[:K]
        return top[np.argsort(ham[top])], ham[top]

    rot = None; rotA = rotb = None
    if spec["opq"]:
        log(f"  OPQ{spec['opq']}")
        rot = faiss.OPQMatrix(384, min(spec["opq"], 32)); rot.train(np.ascontiguousarray(E))
        rotA = faiss.vector_to_array(rot.A).reshape(384, 384).astype(np.float32)
        rotb = faiss.vector_to_array(rot.b).astype(np.float32) if rot.b.size() else np.zeros(384, np.float32)
        Y = rot.apply_py(np.ascontiguousarray(E)).astype(np.float32)
        o = faiss.ProductQuantizer(384, spec["opq"], 8); o.train(np.ascontiguousarray(Y))
        oc = o.compute_codes(np.ascontiguousarray(Y))
        oc.astype(np.uint8).tofile(os.path.join(out, "prod_opq.bin"))
        oC = faiss.vector_to_array(o.centroids)
    if spec["pq"]:
        p = faiss.ProductQuantizer(384, spec["pq"], 8); p.train(np.ascontiguousarray(E))
        pc = p.compute_codes(np.ascontiguousarray(E))
        pc.astype(np.uint8).tofile(os.path.join(out, "prod_pq.bin"))
        pC = faiss.vector_to_array(p.centroids)
    Ec = E - E.mean(0)
    U, S, Vt = np.linalg.svd(Ec[:60_000], full_matrices=False)
    if spec["lad"]:
        P96 = Vt[:96].T.astype(np.float32); lp = Ec @ P96
        lscale = lp.std(0, keepdims=True) + 1e-6
        np.clip(np.round(lp / lscale), -3, 3).astype(np.int8).tofile(os.path.join(out, "prod_lad.bin"))
    if spec["f16"]:
        P16 = Vt[:16].T.astype(np.float32)
        (Ec @ P16).astype(np.float16).tofile(os.path.join(out, "prod_f16.bin"))
    if spec["hash1024"]:
        m1k = np.load(os.path.join(ROOT, "data/itq_model_1m_1024.npz"))
        pr1k = (m1k["W"].astype(np.float32) @ m1k["R"].astype(np.float32))
        H1k = np.packbits(((E - m1k["mean"].astype(np.float32)) @ pr1k >= 0), axis=1)
        H1k.tofile(os.path.join(out, "prod_hash1024.bin"))
    np.savez(os.path.join(out, "vines_fit.npz"),
             P96=Vt[:96].T.astype(np.float32) if spec["lad"] else np.zeros((384, 1), np.float32),
             lscale=(lp.std(0, keepdims=True) + 1e-6).astype(np.float32) if spec["lad"] else np.ones((1, 1), np.float32),
             P16=Vt[:16].T.astype(np.float32) if spec["f16"] else np.zeros((384, 1), np.float32),
             mean=E.mean(0).astype(np.float32),
             opq_centroids=oC if spec["opq"] else np.zeros(1, np.float32),
             pq_centroids=pC if spec["pq"] else np.zeros(1, np.float32),
             rotA=rotA if rotA is not None else np.eye(384, dtype=np.float32),
             rotb=rotb if rotb is not None else np.zeros(384, np.float32))

    feats_names = ["ham", "ham_r"]
    if spec["hash1024"]: feats_names += ["ham1k", "ham1k_r"]
    if spec["opq"]: feats_names += ["opq_z", "opq_r"]
    if spec["pq"]: feats_names += ["pq_z", "pq_r"]
    if spec["lad"]: feats_names += ["lad_z", "lad_r"]
    if spec["f16"]: feats_names += ["f16_z", "f16_r"]
    feats_names += ["dense"]

    def dists(qi, sl):
        out = {}
        if spec["opq"]:
            q_rot = (E[qi] @ rotA.T + rotb).astype(np.float32).reshape(spec["opq"], 384 // spec["opq"])
            lut = ((q_rot[:, None, :] - oC.reshape(spec["opq"], 256, 384 // spec["opq"])) ** 2).sum(-1)
            out["opq"] = lut[np.arange(spec["opq"])[:, None], oc[sl].T].sum(0)
        if spec["pq"]:
            qv = E[qi].reshape(spec["pq"], 384 // spec["pq"])
            lut = ((qv[:, None, :] - pC.reshape(spec["pq"], 256, 384 // spec["pq"])) ** 2).sum(-1)
            out["pq"] = lut[np.arange(spec["pq"])[:, None], pc[sl].T].sum(0)
        return out

    log(f"  gate pairs ({N_TRAIN_Q})")
    rng = np.random.default_rng(7)
    excl = set(eval_q.tolist())
    cand_q = np.array([i for i in rng.choice(N, 60_000, replace=False) if i not in excl])[:N_TRAIN_Q]
    Feats, Labs = [], []
    H1ku = np.ascontiguousarray(np.fromfile(os.path.join(out, "prod_hash1024.bin"), dtype=np.uint8).reshape(N, 128)).view(np.uint64) if spec["hash1024"] else None
    m1k_np = np.load(os.path.join(ROOT, "data/itq_model_1m_1024.npz")) if spec["hash1024"] else None
    pr1k = (m1k_np["W"].astype(np.float32) @ m1k_np["R"].astype(np.float32)) if spec["hash1024"] else None
    for qi in cand_q:
        sl, ham = shortlist(int(qi))
        best = int(np.argmax(En[sl] @ En[qi]))
        cols = [ham / 512.0, np.argsort(np.argsort(ham)) / K]
        if spec["hash1024"]:
            h1k = np.bitwise_count(H1ku ^ H1ku[qi]).sum(axis=1)[sl]
            cols += [h1k / 1024.0, np.argsort(np.argsort(h1k)) / K]
        dd = dists(int(qi), sl)
        if spec["opq"]:
            d = dd["opq"]; cols += [(d - d.mean()) / (d.std() + 1e-9), np.argsort(np.argsort(d)) / K]
        if spec["pq"]:
            d = dd["pq"]; cols += [(d - d.mean()) / (d.std() + 1e-9), np.argsort(np.argsort(d)) / K]
        if spec["lad"]:
            d = ((np.fromfile(os.path.join(out, "prod_lad.bin"), dtype=np.int8, count=96, offset=int(qi) * 96).astype(np.float32)[None, :]
                  - np.memmap(os.path.join(out, "prod_lad.bin"), dtype=np.int8, mode="r", shape=(N, 96))[sl].astype(np.float32)) ** 2).sum(1)
            cols += [(d - d.mean()) / (d.std() + 1e-9), np.argsort(np.argsort(d)) / K]
        if spec["f16"]:
            mm = np.memmap(os.path.join(out, "prod_f16.bin"), dtype=np.float16, mode="r", shape=(N, 16))
            d = ((mm[sl].astype(np.float32) - mm[qi].astype(np.float32)[None, :]) ** 2).sum(1)
            cols += [(d - d.mean()) / (d.std() + 1e-9), np.argsort(np.argsort(d)) / K]
        dense = (ham <= ham.min() + 8).astype(np.float64).mean()
        cols.append(np.full(K, dense))
        Feats.append(np.stack(cols, axis=1)); Labs.append((np.arange(K) == best).astype(np.float32))
    F = np.concatenate(Feats); Lb = np.concatenate(Labs)
    w = np.zeros(F.shape[1]); b = 0.0
    pos_w = (len(Lb) - Lb.sum()) / max(Lb.sum(), 1)
    sw = np.where(Lb == 1, pos_w, 1.0); Fd = F.astype(np.float64)
    for it in range(300):
        z = Fd @ w + b
        p = 1 / (1 + np.exp(-z))
        w -= 0.5 * ((Fd.T @ ((p - Lb) * sw)) / len(Lb) + 1e-4 * w)
        b -= 0.5 * ((p - Lb) * sw).mean()
    np.savez(os.path.join(out, "gate.npz"), w=w, b=b)
    json.dump({"K": K, "seed": SEED, "n_docs": int(N), "features": feats_names,
               "vines": {"opq": spec["opq"], "pq": spec["pq"], "lad": spec["lad"], "f16": spec["f16"]},
               "hash1024": spec["hash1024"], "profile": name},
              open(os.path.join(out, "config.json"), "w"), indent=1)
    log(f"  gate fit: {dict(zip(feats_names, np.round(w, 2)))}")

    # ---- eval ----
    log(f"  eval {name} @1.27M")
    gt = np.load(os.path.join(ROOT, "data/vines/eval_qidx_gt.npy"))
    r1h = r10h = cand = r1v = r10v = 0
    lad_mm = np.memmap(os.path.join(out, "prod_lad.bin"), dtype=np.int8, mode="r", shape=(N, 96)) if spec["lad"] else None
    f16_mm = np.memmap(os.path.join(out, "prod_f16.bin"), dtype=np.float16, mode="r", shape=(N, 16)) if spec["f16"] else None
    for i in range(len(eval_q)):
        qi = int(eval_q[i])
        sl, ham = shortlist(qi)
        r1h += (sl[0] == gt[i, 0]); r10h += (gt[i, 0] in set(sl[:10].tolist())); cand += (gt[i, 0] in set(sl.tolist()))
        cols = [ham / 512.0, np.argsort(np.argsort(ham)) / K]
        if spec["hash1024"]:
            h1k = np.bitwise_count(H1ku ^ H1ku[qi]).sum(axis=1)[sl]
            cols += [h1k / 1024.0, np.argsort(np.argsort(h1k)) / K]
        dd = dists(qi, sl)
        if spec["opq"]:
            d = dd["opq"]; cols += [(d - d.mean()) / (d.std() + 1e-9), np.argsort(np.argsort(d)) / K]
        if spec["pq"]:
            qv = E[qi].reshape(spec["pq"], 384 // spec["pq"])
            plut = ((qv[:, None, :] - pC.reshape(spec["pq"], 256, 384 // spec["pq"])) ** 2).sum(-1)
            d = plut[np.arange(spec["pq"])[:, None], pc[sl].T].sum(0)
            cols += [(d - d.mean()) / (d.std() + 1e-9), np.argsort(np.argsort(d)) / K]
        if spec["lad"]:
            d = ((lad_mm[sl].astype(np.float32) - lad_mm[qi].astype(np.float32)[None, :]) ** 2).sum(1)
            cols += [(d - d.mean()) / (d.std() + 1e-9), np.argsort(np.argsort(d)) / K]
        if spec["f16"]:
            d = ((f16_mm[sl].astype(np.float32) - f16_mm[qi].astype(np.float32)[None, :]) ** 2).sum(1)
            cols += [(d - d.mean()) / (d.std() + 1e-9), np.argsort(np.argsort(d)) / K]
        dense = (ham <= ham.min() + 8).astype(np.float64).mean()
        cols.append(np.full(len(sl), dense))
        s = np.stack(cols, axis=1) @ w + b
        full = sl[np.argsort(-s)]
        r1v += (full[0] == gt[i, 0]); r10v += (gt[i, 0] in set(full[:10].tolist()))
    Q = len(eval_q)
    log(f"  {name}: hash-only R@1 {r1h/Q*100:.1f} | +vines R@1 {r1v/Q*100:.1f} R@10 {r10v/Q*100:.1f} cand {cand/Q*100:.1f}")
    json.dump({"profile": name, "bytes_doc": 64 + spec["opq"] + spec["pq"] + spec["lad"] + spec["f16"] + (128 if spec["hash1024"] else 0),
               "hash_r1": r1h / Q * 100, "vines_r1": r1v / Q * 100, "vines_r10": r10v / Q * 100},
              open(os.path.join(out, "eval_result.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", nargs="+", default=["edge", "max"], choices=list(PROFILES) + ["standard"])
    args = ap.parse_args()
    for p in args.profiles:
        build_profile(p, PROFILES[p])
    log("PROFILES DONE")
