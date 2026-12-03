#!/usr/bin/env python3
"""VINES SELF-EXAM — the governor's sense organ.

Samples N docs (seeded, reproducible), measures hash-only vs vine R@1 against
the float oracle at production scale, appends to the health ledger
(data/vines/health.jsonl). Cheap (~2-3 min at 500 queries), label-free, local.
"""
import os, sys, json, time, argparse
import numpy as np

import os as _os
ROOT = _os.environ.get("YP_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
K = 200

def run_exam(profile, n_queries, seed=777):
    t0 = time.time()
    from yp_vines import VineReranker, _PROFILE_DIRS
    vr = VineReranker(profile=profile, mode="ram")
    E = np.load("data/paper_embeddings_arxiv_1m.npy", mmap_mode="r")
    En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
    N = len(E)
    H512 = np.ascontiguousarray(np.load("data/itq_hashes_1m_arxiv.npy", mmap_mode="r")).view(np.uint64)
    rng = np.random.default_rng(seed)
    qs = rng.choice(N, n_queries, replace=False)
    r1h = r1v = cand = 0
    for qi in qs:
        qi = int(qi)
        ham = np.bitwise_count(H512 ^ H512[qi]).sum(axis=1)
        ham[qi] = 1 << 30
        sl = np.argpartition(ham, K)[:K]
        sl = sl[np.argsort(ham[sl])]
        oracle = int(sl[np.argmax(En[sl] @ En[qi])])     # float oracle within shortlist
        r1h += (sl[0] == oracle); cand += (oracle in set(sl.tolist()))
        s = vr.gate_scores(np.asarray(E[qi], dtype=np.float32), sl, ham[sl])
        r1v += (sl[int(np.argmax(s))] == oracle)
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "profile": profile, "n_docs": int(N), "queries": n_queries,
        "hash_r1": round(r1h / n_queries * 100, 2),
        "vines_r1": round(r1v / n_queries * 100, 2),
        "cand_recall": round(cand / n_queries * 100, 2),
        "seconds": round(time.time() - t0, 1),
    }
    with open("data/vines/health.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=None, help="default: active_profile file or 'standard'")
    ap.add_argument("--queries", type=int, default=500)
    args = ap.parse_args()
    profile = args.profile
    if profile is None:
        ap_path = "data/vines/active_profile"
        profile = open(ap_path).read().strip() if os.path.exists(ap_path) else "standard"
    print(json.dumps(run_exam(profile, args.queries), indent=1))
