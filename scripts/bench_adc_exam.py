#!/usr/bin/env python3
"""Bench ADC (query-adaptive weighted Hamming) vs plain Hamming on the frozen exam.

PRODUCTION/pipeline metric — NOT the symmetric-Hamming gate metric. ADC re-weights
the shortlist by per-query confidence; it changes ranking, not the index or storage,
and has NO learned parameters (loads an existing ITQ model only).

Pipeline (unchanged index): Hamming pre-filter over all docs -> shortlist ~2000 ->
{plain-Hamming | ADC re-score} -> top-K -> exact embedding cosine re-rank.

Reports per width (512 / 1024): candidate recall@500, final R@1 after cosine re-rank
at K=500 and K=200, p50/p95 per-query latency INCLUDING the ADC pass. Cold cache,
exam read once. TRAINING QUARANTINE: inference only; models fit on arxiv1m.

Usage: .venv/bin/python scripts/bench_adc_exam.py
"""
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from prism.prism_adc import encode_query_continuous, adc_score, hamming_prefilter

EXAM = os.path.join(ROOT, "data/frozen_exam_droplet_20260926")
EXAM_CORPUS = os.path.join(ROOT, "data/droplet_embeddings_aligned.npy")
MODELS = {512: "data/itq_model_1m_512.npz", 1024: "data/itq_model_1m_1024.npz"}
SHORTLIST = 2000
Ks = [500, 200, 100, 50, 20]   # 500/200 are the required business-case rows; smaller Ks locate where recall stops saturating


def pack_bits(bits_01):
    return np.packbits(bits_01, axis=1)


def run_width(width, model_path, X, Xn, qidx, gt, top_k_list):
    m = np.load(model_path)
    proj = (m["W"].astype(np.float32) @ m["R"].astype(np.float32)).astype(np.float32)
    mean = m["mean"].astype(np.float32)
    doc_hashes = np.packbits(((X - mean) @ proj >= 0), axis=1)   # (n, D/8)
    doc_u64 = np.ascontiguousarray(doc_hashes).view(np.uint64)
    D = proj.shape[1]
    n_bits_pack = doc_hashes.shape[1]

    # precompute query continuous values + bits
    Q_abs, Q_bits = encode_query_continuous(model_path, X[qidx])   # (Q,D),(Q,D)
    Q_hash = np.packbits(Q_bits, axis=1)                           # (Q, D/8)

    res = {k: {"ham": 0, "adc": 0} for k in top_k_list}   # candidate recall counters
    lat = {"ham": [], "adc": []}
    final = {k: {"ham": 0, "adc": 0} for k in top_k_list}  # final R@1 after cosine re-rank

    for i in range(len(qidx)):
        qh_u64 = np.ascontiguousarray(Q_hash[i]).view(np.uint64)
        t0 = time.perf_counter()
        sl_ids, ham = hamming_prefilter(doc_u64, qh_u64, SHORTLIST)
        t_pref = time.perf_counter() - t0

        # plain-Hamming: shortlist is already Hamming-ascending
        order_ham = sl_ids
        # ADC: re-score shortlist by query-adaptive weighted disagreement
        t1 = time.perf_counter()
        sl_bits = np.unpackbits(doc_hashes[sl_ids], axis=1)[:, :D]      # (2000, D)
        sc = adc_score(Q_abs[i], Q_bits[i], sl_bits)
        order_adc = sl_ids[np.argsort(sc, kind="stable")]
        t_adc = time.perf_counter() - t1
        lat["ham"].append(t_pref)
        lat["adc"].append(t_pref + t_adc)

        for k in top_k_list:
            for method, order in (("ham", order_ham), ("adc", order_adc)):
                delivered = order[:k]
                res[k][method] += (gt[i, 0] in set(delivered.tolist()))
                # exact cosine re-rank of the delivered set -> final R@1.
                # exclude the query's own doc (the exam's gt is self-excluded;
                # self-similarity=1.0 would otherwise always win).
                d2 = delivered[delivered != qidx[i]]
                if len(d2) == 0:
                    continue
                cand = Xn[d2]
                q = Xn[qidx[i]]
                top1 = d2[int(np.argmax(cand @ q))]
                final[k][method] += (top1 == gt[i, 0])

    Q = len(qidx)
    out = {}
    for k in top_k_list:
        out[k] = {
            "cand_recall": {mm: res[k][mm] / Q * 100 for mm in ("ham", "adc")},
            "final_r1": {mm: final[k][mm] / Q * 100 for mm in ("ham", "adc")},
        }
    p = lambda a, q: float(np.percentile(a, q))
    out["lat"] = {mm: (p(lat[mm], 50), p(lat[mm], 95)) for mm in ("ham", "adc")}
    out["D"] = D
    return out


def main():
    qidx = np.load(os.path.join(EXAM, "qidx.npy"))
    gt = np.load(os.path.join(EXAM, "gt_top10_ids.npy"))
    X = np.asarray(np.load(EXAM_CORPUS, mmap_mode="r"), dtype=np.float32)
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    print(f"[exam] corpus {X.shape}  Q={len(qidx)}  shortlist={SHORTLIST}  (frozen, read once)")

    all_res = {}
    for width, mp in MODELS.items():
        mp = os.path.join(ROOT, mp)
        if not os.path.exists(mp):
            print(f"[skip] {width}b model missing ({mp})")
            continue
        r = run_width(width, mp, X, Xn, qidx, gt, Ks)
        all_res[width] = r
        print(f"\n═══ {width}-bit ({r['D']} dims) ═══")
        print(f"  {'K':>5} {'method':>6} {'cand-recall':>12} {'final R@1':>10}")
        for k in Ks:
            for mm in ("ham", "adc"):
                print(f"  {k:>5} {mm:>6} {r[k]['cand_recall'][mm]:>11.1f}% {r[k]['final_r1'][mm]:>9.1f}%")
        print(f"  latency p50/p95 ms:  ham {r['lat']['ham'][0]*1000:.2f}/{r['lat']['ham'][1]*1000:.2f}   "
              f"adc {r['lat']['adc'][0]*1000:.2f}/{r['lat']['adc'][1]*1000:.2f}  (incl ADC pass)")

    print("\n── business case: ADC @K=200 vs Hamming @K=500 final R@1 ──")
    for width, r in all_res.items():
        if width not in all_res:
            continue
        print(f"  {width}b:  ADC K=200 {r[200]['final_r1']['adc']:.1f}%   vs   Hamming K=500 {r[500]['final_r1']['ham']:.1f}%")


if __name__ == "__main__":
    main()
