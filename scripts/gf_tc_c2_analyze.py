#!/usr/bin/env python3
# gf_tc_c2_analyze.py — TRACK C C2: evals/pop source decomposition at the
# ef128 TOPK=1 cell, from the BANKED gf_p1 per-lane probe (p3probe_ef128
# nq2000, the plain champion walk: screen absent, PFPO=0, anchors confirmed).
# Report-only per the C2 pre-reg — no engine code.
#
# Probe schema (gf_p1probe, rabitq.rs): one row per KERNEL block, 264 f32:
#   32 lane slots x 8 f32 (dot, p4, p8, p16, p24, dthr_c, dthr_r, lane)
#   + 8 f32 trailer (worst0, tau, nr_q, len0, nvalid, pop, deg, blk).
#   NaN dot slot = lane NOT live this block (visited at pop time; prune and
#   screen are OFF at this cell, so non-live == visited-only).
#   vskip-skipped blocks never open a row (the walk `continue`s before the
#   kernel) — their lanes are recovered from the gate counters.
import numpy as np
import sys

BIN = "/tmp/yp_tc_p3probe_ef128.bin"
ROW = 264
# gate counters from the SAME run's [gate] line (self-guard):
POPS = 267884
EDGE_EVALS = 8474128
PRUNED = 0
VSKIP_BLOCKS = 21248

a = np.fromfile(BIN, dtype=np.float32)
assert a.size % ROW == 0, f"row misalign: {a.size}"
rows = a.reshape(-1, ROW)
nblk_kernel = rows.shape[0]
slots = rows[:, :256].reshape(-1, 32, 8)
dot = slots[:, :, 0]
dthr_c = slots[:, :, 5]
dthr_r = slots[:, :, 6]
tr = rows[:, 256:]
nvalid = tr[:, 4].astype(np.int64)
deg = tr[:, 6].astype(np.int64)

live_mask = ~np.isnan(dot)
nlive = live_mask.sum(axis=1)
live_dots = np.where(live_mask, dot, np.nan)

sum_nvalid_kernel = int(nvalid.sum())
sum_live = int(live_mask.sum())
visited_computed = sum_nvalid_kernel - sum_live          # dots computed, discarded
pad_computed = int((32 - nvalid).sum())                   # pad lanes the kernel scored
kernel_dots = nblk_kernel * 32                            # actual rq2_batch32 calls

vskip_lanes = EDGE_EVALS - PRUNED - sum_nvalid_kernel     # visited, never computed
# guards
assert vskip_lanes >= 0, "vskip lanes negative — schema misread"
assert sum_nvalid_kernel + vskip_lanes == EDGE_EVALS - PRUNED

# admission outcomes of the LIVE lanes from the recorded block-entry
# thresholds (dthr = (nr2 - thr)/ki; rk < thr <=> dot > dthr). Offline
# recompute; the walk's admit sweep early-breaks, so treat admits as an
# upper bound label, not a counter replica.
with np.errstate(invalid="ignore"):
    cand_ok = live_mask & (dot > dthr_c)
    res_ok = live_mask & (dot > dthr_r)
sum_cand = int(cand_ok.sum()); sum_res = int(res_ok.sum())

pops_deg_blocks = deg.sum()
print("=== GF_TC C2 EVAL-SOURCE DECOMPOSITION @ ef128 TOPK=1 (banked p3probe nq2000) ===")
print(f"rows(kernel blocks)={nblk_kernel}  vskip_blocks(gate)={VSKIP_BLOCKS}  "
      f"blocks_total={nblk_kernel + VSKIP_BLOCKS}")
print(f"pops={POPS}  edge_evals(=deg sum)={EDGE_EVALS}  evals/pop={EDGE_EVALS/POPS:.2f}")
print(f"graph E/N=30.35 (manifest E2=30351366/1M); popped-node mean deg="
      f"{EDGE_EVALS/POPS:.2f} (uplift {100*(EDGE_EVALS/POPS)/30.35-100:+.1f}%)")
print()
print(f"[1] LIVE lanes (unvisited at pop, ranked, fed admission): {sum_live}"
      f"  = {100*sum_live/EDGE_EVALS:.1f}% of counted evals")
print(f"    of which cand-gate pass (dot>dthr_c, offline): {sum_cand}"
      f"  res-gate pass: {sum_res}")
print(f"[2] VISITED lanes COMPUTED then discarded (kernel blocks): {visited_computed}"
      f"  = {100*visited_computed/EDGE_EVALS:.1f}% of counted evals"
      f"  (kernel dots wasted on them; {100*visited_computed/sum_nvalid_kernel:.1f}% of kernel-block lanes)")
print(f"[3] VSKIP lanes (all-visited blocks; counted in evals, kernel never ran): {vskip_lanes}"
      f"  = {100*vskip_lanes/EDGE_EVALS:.1f}% of counted evals")
print(f"[4] PAD lanes (row padded to 32; computed by kernel): {pad_computed}"
      f"  = {100*pad_computed/EDGE_EVALS:.1f}% of counted evals")
print()
print(f"kernel dot computations (actual rq2_batch32 lane scores): {kernel_dots}"
      f"  = {kernel_dots/POPS:.2f}/pop; of those useful {100*sum_live/kernel_dots:.1f}%")
print(f"counted-eval overhead vs useful: {EDGE_EVALS/sum_live:.2f}x"
      f"  (visited-computed {visited_computed/sum_live:.2f}x + vskip {vskip_lanes/sum_live:.2f}x"
      f" + pad {pad_computed/sum_live:.2f}x on top of live)")
# per-pop distribution of visited waste (top offenders)
frac_waste_per_block = (nvalid - nlive) / np.maximum(nvalid, 1)
print(f"\nvisited-waste fraction per kernel block: mean={frac_waste_per_block.mean():.3f} "
      f"p50={np.median(frac_waste_per_block):.3f} p90={np.percentile(frac_waste_per_block,90):.3f}")
fully_waste_blocks = int(((nvalid - nlive) == nvalid).sum())
print(f"kernel blocks that were 100% visited-waste: {fully_waste_blocks}/{nblk_kernel} "
      f"(vskip already removes all-visited blocks; these escaped because vskip_enabled gate or nlive>0 mix)")
# deg profile of popped nodes vs graph
print(f"\npopped-node deg: mean={deg.mean():.2f} p50={np.median(deg):.0f} p90={np.percentile(deg,90):.0f} max={deg.max()}")
print(f"blocks per pop: mean={nblk_kernel/POPS:.3f} (deg<=32 => 1 block for {100*(deg<=32).mean():.1f}% of kernel rows' pops)")
