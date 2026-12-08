# CHAMPION RECIPE MANIFEST (created 2026-11-29 after the glove h2ssg omission)
THE single source of truth for "the champion build." Any transfer/pivot copies THIS FILE's
config, never memory. pq_vamana prints its full config at build start — DIFF IT AGAINST THIS.

## SIFT-1M champion (gf_sift_bq8_r32_l400_h2ssg_pnsb_k64, edge_fnv per ledger)
Builder: pq_vamana (ypcrate)
  YP_R=32  YP_L=400  YP_ALPHA_MILLI=1050  YP_GF_PASSES=2
  YP_GF_SELECT=h2        # Heuristic2 diversity selection — THE champion-maker
  YP_GF_SSG=1            # GLASS-faithful angular prune, stacked on h2
  PNS-B bridges: oracle-aimed long-range edges, +~1% byte budget, no local eviction
    (build-stage, inputs = oracle rescue nodes; Entry 850; NOT an env flag)
Walk (rabitq_gate champion env): YP_LIGHTFOOT/YP_BAND=1/YP_VSKIP=1/YP_GF_FLAT=1/YP_MR_TOPK=1/
  YP_SC2_ROWS/YP_GF_PFPO=32/YP_WRAP_POOL=1 (see k2ci workflow for the full set)
