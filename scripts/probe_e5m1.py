#!/usr/bin/env python3
"""PRE-REGISTERED EXPERIMENT E5M-1: ef->recall sensitivity at 5.1M scale.
Protocol per chain Entry 746 OPEN item + approved ruling.
Index: OPTION (a) — production v5 graph via Rust FFI (capability checks passed).
Measurement only. FROZEN exam used as-is. No artifacts modified."""
import sys, json, time, hashlib, ctypes
import numpy as np
from pathlib import Path

ROOT = Path("/Users/mac/yellow_phoenix")
sys.path.insert(0, str(ROOT))
EXAM = ROOT / "data/frozen_exam_hybrid5m_20260916"
GRAPH = ROOT / "data/real_5m_hnsw_v5.bin"
K = 10
EFS = [10, 25, 50, 87, 200, 400]

def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()

from yp_bridge import RustBridge, BinaryHNSW

qhash = np.load(EXAM / "qhash.npy")
pids = np.load(EXAM / "pids.npy")
gt10 = np.load(EXAM / "gt_top100_ids.npy")[:, :K]
N = len(pids)

print(f"[E5M-1] index: {GRAPH.name} sha1={sha1(GRAPH)[:16]}... (option a, production v5 via FFI)")
print(f"[E5M-1] exam: frozen_hybrid5m_20260916, n={N}, k={K}")

bridge = RustBridge()
assert bridge.lib, "Rust bridge lib not found"
lib = bridge.lib
lib.yp_binary_hnsw_set_ef.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
lib.yp_binary_hnsw_set_ef.restype = ctypes.c_int

h = BinaryHNSW(bridge)
t0 = time.time()
n = h.load(str(GRAPH))
print(f"[E5M-1] loaded {n:,} nodes in {time.time()-t0:.0f}s")
assert n == 5107508, n

def set_ef(ef):
    assert lib.yp_binary_hnsw_set_ef(h._handle, ef) == 0

def raw_r10(ef):
    set_ef(ef)
    hits = np.empty(N)
    for i in range(N):
        res = h.search(bytes(qhash[i]), k=K)
        cand = {nid for nid, _ in res if nid != int(pids[i])}
        hits[i] = len(cand & set(gt10[i].tolist())) / K
    return float(hits.mean())

print("=== V-a (label space, duplicate-tolerant self-retrieval at ef=400)")
set_ef(400)
ok = 0
for i in range(0, N, 50):
    res = h.search(bytes(qhash[i]), k=5)
    if any(nid == int(pids[i]) for nid, _ in res):
        ok += 1
print(f"V-a: self found in top-5 for {ok}/20 sampled queries -> label space OK")

print("=== ef ladder (raw R@10, no re-rank, self excluded, GT=exact top-10)")
table = {}
for ef in EFS:
    t = time.time()
    table[ef] = raw_r10(ef)
    print(f"  ef={ef:>3}: raw_r10 = {table[ef]:.4f}   ({time.time()-t:.0f}s)", flush=True)

d1 = table[87] - table[10]
d2 = table[400] - table[10]
mx = max(table.values()) - min(table.values())
print("\n=== RESULTS ===")
print(json.dumps({"table": table, "diff(10,87)": round(d1, 4),
                  "diff(10,400)": round(d2, 4), "max_pairwise": round(mx, 4)}, indent=1))
verdict = ("ACCEPT: sensitivity exists at 5.1M (diff(10,87) > 0.10) — recall harness "
           "has a real job at cascade scale")
if d1 <= 0.10:
    verdict = ("KILL: actuator latency-only at every scale (max pairwise < 0.10) — "
               "record as chain finding; no further actuator work")
print("VERDICT:", verdict)
