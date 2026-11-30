"""READING ROOM Phase 1 — crystallizer FIRST RUN on real docs data (2026-10-28).
Feed: per-paper concept lists from the banked alfred brain (red-phoenix
crystal_mind.db, 9,306 papers w/ comma-separated concepts). 154,105-row
domain_concepts verified present in the same db (the banked import).
LABEL: first real execution of this code (proof-by-running culture).
Deterministic: fixed config defaults; birth() seeded by sha256(symbol);
cycles = config.crystallization_cycles = 50 (verbatim).
Output: reading_room/basins.jsonl + stats printed for the Desktop report.
"""

import json
import sqlite3
import sys
import time

sys.path.insert(0, "/Users/mac/yellow_phoenix")

from reading_room.crystallizer import Crystallizer
from reading_room.geom_config import GeometricTrainingConfig
from reading_room.holo_memory import DynamicHolographicMemory

DB = "/Users/mac/Desktop/Phoenix All Folders/red-phoenix/crystal_mind.db"
OUT = "/Users/mac/yellow_phoenix/reading_room/basins.jsonl"
T0 = time.time()

con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
papers = con.execute(
    "SELECT concepts FROM papers WHERE concepts IS NOT NULL AND concepts != ''"
).fetchall()
con.close()
print(f"papers with concept lists: {len(papers)} ({time.time()-T0:.0f}s)", flush=True)

cfg = GeometricTrainingConfig()
mem = DynamicHolographicMemory(dim=128)
crys = Crystallizer(mem, cfg)

n_concepts = 0
for (clist,) in papers:
    concepts = [c.strip() for c in clist.split(",") if c.strip()]
    n_concepts += len(concepts)
    for c in set(concepts):
        mem.birth(c)          # deterministic per-symbol vectors
    crys.observe_paper(concepts)

distinct = len(mem.codebook)
print(f"concept instances {n_concepts}, distinct symbols {distinct} "
      f"(+{len(mem.codebook)-distinct} composites later); observing done {time.time()-T0:.0f}s", flush=True)

crys.crystallize(cycles=cfg.crystallization_cycles)
print(f"crystallize({cfg.crystallization_cycles}) done ({time.time()-T0:.0f}s)", flush=True)

final = crys._identify_basins()
sizes = sorted((b["size"] for b in final), reverse=True)
basins_sorted = sorted(final, key=lambda b: -b["size"])
with open(OUT, "w") as f:
    for i, b in enumerate(basins_sorted):
        f.write(json.dumps({"basin": i, "size": b["size"], "members": b["members"]}) + "\n")

import numpy as np
print("\n=== BASIN STATS (first run, real data) ===")
print(f"basins (size >= {cfg.min_basin_size}): {len(final)}")
print(f"size distribution: min {min(sizes)} p50 {int(np.median(sizes))} "
      f"mean {np.mean(sizes):.1f} max {max(sizes)}")
print(f"top-10 sizes: {sizes[:10]}")
print(f"composite symbols birthed: {crys._composite_counter}")
print(f"threshold used: jaccard ladder from {cfg.basin_jaccard_threshold} (config)")
print(f"WROTE {OUT} ({time.time()-T0:.0f}s total)")
