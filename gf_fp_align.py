#!/usr/bin/env python3
"""Alignment probe: does walk w correspond to query (w mod 1000)?"""
import numpy as np
import sys
sys.path.insert(0, "/Users/mac/yellow_phoenix")
import gf_fp_keys as K

P, lv = K.load_P_levels()
queries = K.load_queries()
qp, nr_q = K.prep_qp(queries, P)
walks = K.parse_trace(f"{K.L}/b27_mx3_trace_ef2048.log")
codes_m1 = np.memmap(f"{K.D}/step4/rabitq2_codes_m1.u8", dtype=np.uint8,
                     mode="r").reshape(K.N, K.ROWB)
sv_m1 = np.memmap(f"{K.D}/step4/rabitq2_sv_m1.f32", dtype=np.float32, mode="r")
nr_m1 = np.memmap(f"{K.D}/step4/rabitq_norm_m1.f32", dtype=np.float32, mode="r")
gmap = np.memmap(f"{K.D}/step4/rq2_gorder_map_dense_m.u32",
                 dtype=np.uint32, mode="r")
ep_m1 = int(gmap[118265])
entry_keys = K.keys_for_nodes(
    np.array(codes_m1[ep_m1:ep_m1+1]), sv_m1[ep_m1:ep_m1+1],
    nr_m1[ep_m1:ep_m1+1], qp, nr_q, lv)[:, 0]

for period in (1000, 2000):
    errs = []
    for w in range(0, min(len(walks), 4*period), 7):
        qi = (w % period) % 1000
        errs.append(abs(entry_keys[qi] - walks[w][0]["key"]))
    print(f"period={period}: pop#1 |err| mean={np.mean(errs):.2e} max={np.max(errs):.2e}")

val_max, val_mean, npts = 0.0, 0.0, 0
for w in range(0, 400, 4):
    qi = w % 1000
    nodes = gmap[np.array([r["node"] for r in walks[w]])]
    kk = K.keys_for_nodes(np.array(codes_m1[nodes]), sv_m1[nodes], nr_m1[nodes],
                          qp[qi:qi+1], nr_q[qi:qi+1], lv)[0]
    for i, r in enumerate(walks[w]):
        e = abs(float(kk[i]) - r["key"])
        val_max = max(val_max, e); val_mean += e; npts += 1
print(f"mod-1000 validation: pops={npts} max_err={val_max:.2e} mean_err={val_mean/npts:.2e}")
