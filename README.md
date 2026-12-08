# Yellow Phoenix Engine (YellowPhoenixOne)

Single-core graph-ANN engine family: 2-bit quantized Vamana-class walk with exact f32 re-rank.
Built from source by the VIBE container recipe (vibe/image.def in the crown repo).
License: Apache-2.0 (see LICENSE). Yellow Phoenix(TM) is a trademark of Marc John Sawyer.

## Binaries (cargo build --release)
- glove_engine — general serve/bench engine (runtime N/D from data files)
- pq_vamana — Vamana graph builder (champion recipe via env dials; see CHAMPION_RECIPE.md)
- coloc/coloc_build — per-edge colocation arm builder (the +47% layout)

Genesis phrase is OPTIONAL: community builds need no passphrase
(YP_GENESIS_PHRASE set at build time watermarks your own builds).
