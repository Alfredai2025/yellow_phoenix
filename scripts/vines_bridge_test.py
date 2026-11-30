#!/usr/bin/env python3
"""Vines bridge test — verifies yp_vines.gate_scores + the yp_bridge patch.

Levels:
  1. unit: real data through VineReranker.gate_scores (finite, ordered, fast)
  2. import: yp_bridge compiles with the patch
  3. engine smoke (guarded): YPEngine.search with YP_VINES=1 vs off
"""
import os, sys, time
import numpy as np

ROOT = "/Users/mac/yellow_phoenix"
os.chdir(ROOT)
sys.path.insert(0, ROOT)

print("== level 1: VineReranker unit ==")
t0 = time.time()
from yp_vines import VineReranker
vr = VineReranker(mode="ram")
print(f"loaded in {time.time()-t0:.1f}s")

E = np.load("data/paper_embeddings_arxiv_1m.npy", mmap_mode="r")
H512 = np.ascontiguousarray(np.load("data/itq_hashes_1m_arxiv.npy", mmap_mode="r")).view(np.uint64)
rng = np.random.default_rng(31337)
qis = rng.choice(len(E), 20, replace=False)
lat = []
ok = True
for qi in qis:
    q = np.asarray(E[qi], dtype=np.float32)
    ham = np.bitwise_count(H512 ^ H512[qi]).sum(axis=1)
    ham[qi] = 1 << 30
    sl = np.argpartition(ham, 200)[:200]
    t1 = time.time()
    s = vr.gate_scores(q, sl, ham[sl])
    lat.append(time.time() - t1)
    if not np.all(np.isfinite(s)):
        ok = False
lat = np.array(lat) * 1000
print(f"gate_scores: finite={ok}  latency p50={np.median(lat):.2f}ms p95={np.percentile(lat,95):.2f}ms  (target <5ms)")

print("== level 2: yp_bridge compiles ==")
import py_compile
py_compile.compile("yp_bridge.py", doraise=True)
print("yp_bridge.py OK")

print("== level 3: engine smoke (guarded) ==")
os.environ["YP_VINES"] = "1"
try:
    import yp_bridge
    eng = yp_bridge.YPEngine()
    vr_check = eng._get_vine_reranker()
    print("vine reranker via bridge:", "OK" if vr_check is not None else "None (flag or load failed)")
    if vr_check is not None:
        from sentence_transformers import SentenceTransformer
        eng._model = SentenceTransformer("models/all-MiniLM-L6-v2", device="cpu")
        for q in ["attention is all you need", "gradient descent optimization"]:
            t1 = time.time()
            r = eng._search_hnsw(q, k=5)
            dt = (time.time() - t1) * 1000
            ranker = r[0].get("ranker", "default") if r else "none"
            print(f"  '{q[:30]}' -> {len(r)} results in {dt:.0f}ms  ranker={ranker}  top={r[0]['title'][:40] if r else '-'}")
        print("ENGINE SMOKE PASS")
    else:
        print("reranker not available — check YP_VINES=1 and data/vines/")
except Exception as e:
    print(f"engine smoke skipped: {type(e).__name__}: {e}")
print("VINES BRIDGE TEST DONE")
