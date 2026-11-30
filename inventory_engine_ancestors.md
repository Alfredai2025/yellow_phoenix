# Engine + Ancestors Inventory — 2026-11-29
Read-only catalog. Sources: `ssnodes:/root/yellow_phoenix` (live engine) + Mac `/Users/mac/yellow_phoenix` + `~/Desktop/Phoenix All Folders/crystal_autopoiesis_export`.
Method: purposes = first non-license comment lines in each file; FFI = `grep 'pub extern "C" fn'`; features = `grep cfg(feature)`; WIRED = mod name present in `src/lib.rs`.

---

# PART A — Server engine (`/root/yellow_phoenix`)

## A.0 Crate shape
- Package `mirror_mesh` v0.1.0, edition 2021. `[lib] name = "pams"`, crate-type `cdylib + rlib + staticlib` → `target/release/libpams.so` (2,155,896 bytes, built Nov 30 02:10).
- no_std-capable: `#![cfg_attr(not(any(test, feature = "std")), no_std)]`, libc-backed global allocator fallback, custom panic handler.
- `src/`: **148 top-level .rs files** (incl. lib.rs) + **11 subdirs** (ffi/ [empty], trinity/, types/, math/, algebra/, cgt/, clockwork/, core/, binary_hnsw/, memory/, bin/) with **41 more .rs** + **110 binaries** in `src/bin/` (11 explicit `[[bin]]` targets, rest auto-discovered).
- Cargo features: `autopsy, binary-hnsw, clockwork_debug, default, flat-array, hash-lattice, holographic-cascade, holographic-diffusion, intelligent_shard_manager, living_mesh, lucas-hash, pme, prof, simd, std, tabulated, trinity, watchdog, yp_burn`.
- Whole-crate unique `pub extern "C" fn` in source: **315** (incl. cfg-gated + unwired-file duplicates).

## A.1 Module catalog (top-level src/*.rs)
Legend: W = wired into lib.rs (mod declared). FFI symbols listed verbatim; feature gates in {braces}.

| Module | W | Purpose | FFI exports | Features |
|---|---|---|---|---|
| abstract_store.rs | ✓ | YPA1 compressed abstract store reader (device-side) | — | |
| adc_hnsw.rs | ✓ | 2-bit SQ ADC navigation engine (CEILING-FIRST successor, 2026-10-15) | — | |
| appointments.rs | ✓ | Constitutional Appointments | — | |
| async_ffi.rs | ✓ | Milestone 2 Component 1 (async submit/poll) | yp_confidence_score, yp_confidence_score_fast, yp_fast_path_eligible, yp_temporal_gc, yp_temporal_poll, yp_temporal_submit | |
| aut_bridge_health.rs | ✓ | AUT Bridge Health Monitor | — | |
| batch_fusion.rs | ✓ | M3.5: 1ms batched fast-path lookups | — | |
| binary_hnsw.rs | ✓ | Binary HNSW index for 512-bit ITQ hashes | — | |
| binary_hnsw_384.rs | ✓ | Native HNSW on 384-bit hashes; 6×u64 XOR+popcnt Hamming | — | |
| bit_hnsw.rs | ✓ | 1-bit popcount navigation engine (BUILD PIVOT gate build, 2026-10-15) | — | |
| build_advisor.rs | ✓ | Per-paper byte-size estimator (88 B/paper) | — | |
| build_context.rs | ✓ | (build context struct) | — | |
| burn.rs | ✓ | BLOCK 26 M1 co-walk "burn": decoupled fetch-hiding burner threads | — | |
| cascade_index.rs | ✓ | Cascade index (header says "GHOST MODULE" — STALE, wired at lib.rs:435) | — | |
| cheat_sheet_cascade.rs | ✓ | Optimized FFI cascade: raw integers, no JSON, batch | yp_cascade_init/learn/load/print_stats/query_batch/query_fast/save/stats_json, yp_free_string | |
| clockwork.rs | ✓ | Clockwork Constitution: helical gear-train adjudication | clockwork_free/new/set_thermal/thermal_state/tick | {clockwork_debug} |
| collaborative_engine.rs | ✓ | Milestone 1 Component 5 | — | |
| congruence_filter.rs | ✓ | Congruence Filter v3.6 | — | |
| cross_reference.rs | ✗ | GHOST — not declared in lib.rs | — | |
| crown.rs | ✓ | Payload-free crown engine core (Crown Build Step 4, 2026-10-11) | crown_ffi_bench/free/guard_flat/load/query_top10 | |
| crystal.rs | ✓ | Phase 4 static Crystal Mesh bucket index | — | |
| crystal_mesh_384.rs | ✓ | 384-bit Crystal Mesh, honest 48-byte PAP slots | — | |
| cun_disk.rs | ✗ | GHOST | — | |
| direct_hash.rs | ✓ | Direct-hash fast path for exact PAP retrieval v1.0 | — | |
| disk_paging.rs | ✗ | GHOST | — | |
| disk_query.rs | ✗ | GHOST | — | |
| distance.rs | ✓ | PAP distance between binary multivectors | — | |
| drift_detector.rs | ✓ | M4.4 production accuracy monitoring | — | |
| dual_identity.rs | ✗ | GHOST | — | |
| dynamic_mesh.rs | ✓ | Dynamic mesh (header says GHOST — STALE, wired lib.rs:433) | — | |
| embedding_store.rs | ✓ | Flat embedding store for two-tier HNSW re-rank | — | |
| encoder.rs | ✗ | GHOST (token-row → u128 encoder) | — | |
| energy_overlay.rs | ✓ | Per-bucket heat map with spill + decay (v3.6 Ph2) | — | |
| engine_feeder.rs | ✓ | Non-blocking ring buffer for YP feeds | — | |
| exact.rs | ✓ | Exact tier (header says GHOST — STALE, wired lib.rs:436) | — | |
| exact_cascade.rs | ✓ | Cheat Sheet Cascade: 3-layer exact verification | — | |
| exm.rs | ✓ | Exam Boundary Monitor (EXM) | — | |
| ffi.rs | ✓ | Core FFI: paper store + HybridMesh search engine | yp_build_edges, yp_drift_status, yp_enable_drift_detection, yp_enable_sharding, yp_encode_text, yp_insert_paper, yp_insert_to_mesh, yp_load_mesh, yp_mesh_count, yp_proof_of_life, yp_query_mesh, yp_query_sharded, yp_record_drift, yp_save_mesh | |
| ffi_abstracts.rs | ✓ | FFI for YPA1 abstract store | yp_abstract_decode(_batch), yp_abstracts_close/count/open | |
| ffi_autopoiesis.rs | ✓ | FFI wiring for experimental autopoiesis modules | drift_detector_*(4), engine_feeder_*(3), learned_router_*(4), query_build/drop/search, result_cache_*(5), self_tuner_*(4), spectral_coords_*(3), spectral_stage_*(3) | |
| ffi_binary_hnsw.rs | ✓ | FFI bridge for binary HNSW | yp_binary_hnsw_* (12), yp_phyllotactic_build/entry, yp_unified_query_blend | |
| ffi_bipolar.rs | ✓ | BipolarEncoder FFI (reverse-engineered from ITQ) | yp_bipolar_encode/load | |
| ffi_cascade_index.rs | ✓ | Cascade index FFI | yp_cascade_drop/insert/new/query | |
| ffi_clockwork.rs | ✓ | Constitutional Clockwork FFI bridge | yp_clockwork_init, yp_exm_check/load/stats, yp_golden_hash_adjudicate/tick, yp_itf_filter, yp_memory_distressed, yp_query_timeout_ms | |
| ffi_congruence.rs | ✗ | GHOST stub (always-allow) | yp_congruence_bucket_gate, yp_congruence_pap_agreement | |
| ffi_core_hologram.rs | ✓ | 128-dim wave-field hologram FFI | yp_wave_count/free/inject/new/query | |
| ffi_direct.rs | ✓ | DirectIndex FFI: O(1) exact-match, xxh3_128 + full-hash verify | yp_direct_count/free/insert/load/load_lookup/new/query/query_lookup | |
| ffi_dynamic_mesh.rs | ✓ | Dynamic mesh FFI | yp_dynamic_mesh_drop/insert/new/query | |
| ffi_energy.rs | ✓ | Energy overlay FFI | yp_energy_decay/energize/get/new/total | |
| ffi_engine.rs | ✓ | Unified query engine: single FFI hop HNSW + cosine re-rank | yp_engine_context_build_id_map/free/new, yp_engine_query_unified | |
| ffi_flat.rs | ✗ | GHOST duplicate of flat_ffi (has unique yp_flat_insert) | yp_flat_* (9) | |
| ffi_flat_pack.rs | ✓ | P8 on-device parity bench (2026-10-10, working-tree only) | yp_flat_pack_bench | |
| ffi_float_hnsw.rs | ✓ | Float HNSW FFI | yp_float_hnsw_* (9) | |
| ffi_gold.rs | ✓ | Gold codec FFI (iOS bench path; Rust owns hot loop) | yp_gold_dims/free/load/scan/topk | |
| ffi_hierarchical.rs | ✗ | GHOST (deterministic token hash embed) | yp_hierarchical_encode/load (dup of ffi_soft) | |
| ffi_holographic.rs | ✓ | Multi-mirror holographic cascade FFI | yp_holo_cascade_* (8) | |
| ffi_ism.rs | ✓ | ISM FFI (global singleton) | yp_ism_build/build_flat/build_from_file/build_with_watchdog_flat/free_string/init/query/query_legacy/query_single/status/watchdog_status | {intelligent_shard_manager} |
| ffi_itq.rs | ✓ | ITQ model FFI ("YPITQ512" magic) | yp_itq_encode/free/init/zero_fingerprint | |
| ffi_kernel.rs | ✓ | GeometricAutopoiesis kernel FFI | kernel_* (14: consolidate/diagnose/drop/evaluate/get_novelty_threshold/get_safety_radius/new/observe/predict/propose/safety_check/set_state/snapshot/update), hologram_batch_inject/drop/new/query | |
| ffi_linear_hash.rs | ✓ | Linear hash FFI (bias vocab weights) | yp_linear_hash_encode/load | |
| ffi_mesh_snapshot.rs | ✓ | Mesh snapshot FFI | yp_mesh_delta/restore/snapshot/snapshot_new | |
| ffi_opq_pq.rs | ✗ | GHOST (OPQ+PQ compact semantic index) | yp_opq_pq_encode/free_string/init/query/rerank | |
| ffi_pq.rs | ✓ | 16-byte PQ Discovery Mode FFI | yp_pq_encode/load/search | |
| ffi_pq_rerank.rs | ✓ | OPQ-PQ asymmetric-distance re-ranker FFI | yp_pq_rerank_load/search/unload | |
| ffi_predictor.rs | ✓ | Predictor stub FFI | yp_predictor_set_congruence_filter | |
| ffi_shard.rs | ✓ | Shard FFI | yp_shard_drop/insert/new/query | |
| ffi_shootout.rs | ✓ | AUDITED SHOOTOUT BENCHMARK 2026-08-22 | yp_shootout_* (15), yp_purge_mmap_cache | |
| ffi_soft.rs | ✓ | Soft/hierarchical encoder FFI | yp_soft_encode/load, yp_hierarchical_encode/load | |
| ffi_spectral_holo.rs | ✓ | Spectral hologram FFI | yp_spectral_holo_free/len/new/query_diffusion/query_direct | |
| ffi_temporal.rs | ✓ | Temporal tracker FFI | yp_temporal_history/new/record/trending | |
| ffi_tensor_spectral_512.rs | ✓ | 512-bit tensor spectral index FFI | yp_tensor_spectral_512_build/free/new/query | |
| ffi_unified.rs | ✓ | Unified FFI for iOS 12-feature manifest (thin adapters) | yp_beacon_index_* (7), yp_cascade_prefix_search, yp_detect_domain, yp_get/set_discovery_mode, yp_get/set_thermal_state, yp_load_shard_index, yp_pq_search_tiered, yp_sah_search, yp_thermal_throttle_ef | |
| flat_array.rs | ✓ | Flat Array v0.4 — O(1) lookup by sequential cell ID | — | |
| flat_ffi.rs | ✓ | FFI bridge for Flat Array v0.4 (+ shootout error slot) | yp_flat_* (8), yp_hnsw_get_hash_current/search/set_ef/unload/warm_up, yp_index_doc_count, yp_last_error, yp_load_index_chunk | |
| flat_query_engine.rs | ✓ | Flat Array Query Engine v0.4 | — | |
| float_hnsw.rs | ✓ | Float HNSW engine (P39 hop counters, YP_COUNT_HOPS) | — | |
| gear_hash.rs | ✓ | 512-bit helical hash — gear's constitutional state | — | |
| genesis.rs | ✓ | Build-time injected genesis seed (hash only) | — | |
| geometric_rerank.rs | ✓ | Tier-3 5-D geometric re-rank of 384-dim embeddings | — | |
| gf_a3.rs | ✗ | TRACK A A3: LANDMARK OVERLAY entry (used via #[path] by bins) | — | |
| gf_b_kernel.rs | ✗ | TRACK B B2-K1: multi-rotation (M=4) 1-bit kernel (#[path] by bins) | — | |
| gf_lg.rs | ✗ | LEECH-GOLAY CELL L1: algebraic lattice quantizer (#[path] by bins) | — | |
| gf_p2.rs | ✓ | GF_P2 packed-code program phase 1: per-vertex code colocation | — | |
| gf_p2b.rs | ✓ | GF_P2B phase 2: 1-bit SCORING path in walk (YP_P2_1BIT) | — | |
| gf_rot.rs | ✗ | ROTATION PROGRAM gf-rot-v1 (pre-reg locked) | — | |
| gold_codec.rs | ✓ | Gold codec backend ("Path 1": per-dim kmeans codes) | — | |
| golden_hash.rs | ✓ | Golden Hash Sovereign | — | |
| hash_stage.rs | ✓ | Stage 0: hash lookup + candidate filter | — | |
| hologram_stage.rs | ✓ | Stage 3: holographic cross-validation + consensus | — | |
| holographic_cascade.rs | ✓ | Multi-Mirror Holographic Cascade w/ Semantic Gravity | — | |
| hybrid_mesh.rs | ✓ | Dual-mode Crystal Mesh 128-bit + 512-bit | — | {living_mesh, trinity} |
| hybrid_mesh_384.rs | ✓ | Honest 384-bit HybridMesh: CrystalMesh384 + HNSW overlay | — | |
| intelligent.rs | ✗ | GHOST | — | |
| intelligent_shard_manager.rs | ✓ | ISM v0.3 (4 shards × 50M = 200M max) | — | |
| intent_classifier.rs | ✓ | M4.3 rule-based query intent classifier | — | |
| ism_error.rs | ✓ | ISM error types | — | |
| ism_ffi.rs | ✗ | GHOST duplicate of ffi_ism.rs | yp_ism_* (9, dups) | {intelligent_shard_manager} |
| ism_flat.rs | ✓ | ISM flat index: mmap-backed zero-copy brute-force top-k over 512-bit hashes | yp_ism_count/load/search/search_prefix/unload | |
| itf.rs | ✓ | Intelligent Telemetry Filter (ITF) | — | |
| learned_router.rs | ✓ | Tiny MLP picking which feature chain to run | — | |
| lib.rs | — | Crate root: allocator, mods, inline FFI (see A.3) | mirror_mesh_add_paper/encode/init/init_with_thresholds/query/stats, yp_rerank_engine_free/new/search | {std, watchdog, trinity, living_mesh, intelligent_shard_manager, yp_burn} |
| lsh.rs | ✓ | LSH index, deterministic seeds per table | — | |
| math.rs | ✓ | Multi-base residue math primitives | — | |
| mesh_scheduler.rs | ✓ | Gear-alignment scheduler + stimulus executor | — | |
| mmap_shard.rs | ✗ | GHOST (disk-backed overflow cells) | — | |
| multi_base_confidence.rs | ✗ | GHOST (v3.6 Ph1) | — | |
| multi_base_crystal.rs | ✓ | Multi-base crystal mesh (b×b×b power environments) | — | |
| multi_base_dynamic.rs | ✗ | GHOST | — | |
| opq_pq_index.rs | ✗ | GHOST (OPQ+PQ index) | — | |
| parallel_builder.rs | ✓ | Parallel ISM/flat builder | — | |
| pattern_keys.rs | ✓ | Math pattern-based holographic keys | — | |
| phyllotactic.rs | ✓ | Phyllotactic entry navigator (golden-angle 137.5°) | — | |
| pq.rs | ✓ | PQ module (header says GHOST — STALE, wired lib.rs:437) | — | |
| pq_hnsw.rs | ✓ | PQ96 walk engine, SIMD-kernel path (2026-10-15) | — | |
| pq_rerank.rs | ✓ | OPQ-PQ re-ranker for 384-d MiniLM | — | |
| predictor_tokens.rs | ✓ | TokenPredictor + optional congruence pre-filter | — | {living_mesh} |
| proof_of_life.rs | ✗ | GHOST | — | |
| query.rs | ✓ | Locality-preserving geometric reflection (popcount projection) | — | |
| rabitq.rs | ✓ | STEP 4 true-RaBitQ 48B engine (2026-10-16, 404KB — largest src file) | — | {autopsy, prof, yp_burn} |
| rerank_engine.rs | ✓ | Zero-copy mmap embedding matrix for re-rank | — | |
| result_cache.rs | ✓ | LRU query-result cache with TTL | — | |
| router.rs | ✓ | Unified query router over Crystal Mesh | — | |
| sah_hash_bridge.rs | ✓ | SAH Stage 2: eigenvector → 512-bit Beacon Hash | — | |
| sc2_kernel.rs | ✗ | SUNBIRD-CORE SC2-c int SIMD batch dot | — | |
| sc_core.rs | ✗ | SUNBIRD-CORE Track A (90KB) | — | {prof} |
| scar.rs | ✓ | Scar Encoding | — | |
| scar_equilibrium.rs | ✓ | Equilibrium Regulator — scar damping | — | |
| self_learning.rs | ✓ | 256-entry pattern table learning feature chains | — | |
| self_tuner.rs | ✓ | Self-tuner state machine (shadow-mode autopoiesis) | yp_tuner_free/free_string/new/propose/submit_evaluation/submit_observation | |
| sentinels.rs | ✓ | Fast Sentinels | — | {std} |
| shadow_build.rs | ✓ | Milestone 2 Component 4 | — | |
| shard.rs | ✓ | ISM shard payload (fixed 32-byte PAP) | — | |
| shard_query_engine.rs | ✗ | GHOST (fan-out/merge over ISM) | — | {intelligent_shard_manager} |
| sharded_mesh.rs | ✓ | Memory-optimized shard using Yellow math | — | |
| simd_kernels.rs | ✓ | M4.2 runtime-dispatched SIMD kernels | — | {simd} |
| slot.rs | ✗ | GHOST | — | |
| snapshot.rs | ✓ | Snapshot Ring | — | |
| snapshot_trait.rs | ✓ | Versioned snapshots: gravity, buckets, energy (v3.6 Ph3) | — | |
| solver.rs | ✓ | Stub solve_congruence (restored for router.rs) | — | |
| spectral_coords.rs | ✓ | M3.3 precomputed spectral signatures | — | |
| spectral_hologram.rs | ✓ | Low-rank projection index | — | |
| spectral_stage.rs | ✓ | Stage 1: spectral dot re-rank + anomaly detection | — | |
| sphere_rotor_bank.rs | ✓ | SO(3) Rotor Bank for Crystal Sphere | sphere_rotor_bank_best/free/len/new/score/slerp/topk | |
| temporal_evolution.rs | ✗ | GHOST | — | |
| temporal_orchestrator.rs | ✓ | Milestone 2 Component 2 | — | |
| temporal_tracker.rs | ✓ | Disk-persistent history ring + trending (v3.6 Ph4) | — | |
| tensor_spectral.rs | ✓ | Tensor Spectral Index (power iteration, zero deps) | — | |
| versioned_tables.rs | ✓ | Milestone 2 Component 3 | — | |
| watchdog.rs | ✓ | Build-health watchdog state | — | |
| wedge_stage.rs | ✓ | Stage 2: wedge top-K contrastive re-rank | — | |
| wiring_registry.rs | ✓ | Phoenix Wiring Registry: scan/backup/verify/restore | — | |
| wiring_registry_crypto.rs | ✓ | SHA-256, AES-256-GCM, HMAC-SHA-256 | — | |
| wiring_registry_scanner.rs | ✓ | Project-file scanner → RegistryState | — | |
| wiring_registry_types.rs | ✓ | Registry data structures | — | |

**Ghost modules (26, on disk but NOT declared in lib.rs):** cross_reference, cun_disk, disk_paging, disk_query, dual_identity, encoder, ffi_congruence, ffi_flat, ffi_hierarchical, ffi_opq_pq, gf_a3, gf_b_kernel, gf_lg, gf_rot, intelligent, ism_ffi, mmap_shard, multi_base_confidence, multi_base_dynamic, opq_pq_index, proof_of_life, sc2_kernel, sc_core, shard_query_engine, slot, temporal_evolution. (gf_a3/gf_b_kernel/gf_lg/gf_rot are still exercised by same-named bins via `#[path = "../gf_*.rs"]`; ism_ffi.rs + ffi_flat.rs are stale duplicates of wired ffi_ism.rs/flat_ffi.rs. NOTE: cascade_index/exact/pq/dynamic_mesh carry STALE "GHOST MODULE" header comments but ARE wired at lib.rs:433–437.)

## A.2 Subdirectory modules (41 files)
- **algebra/**: conformal, dual (Hodge dual + gap detection), flow (geometric flow), meet_join (bitwise AND), mod, rotor, wedge (geometric wedge + novelty).
- **binary_hnsw/**: simd (SIMD Hamming for 512-bit hashes).
- **cgt/**: conjecture (Conjecture Generator & Tester), mod, model_verify (14 defining properties).
- **clockwork/**: clockwork_debug (auto-debugger), constitutional_loop.
- **core/**: encoder, geometric_autopoiesis (kernel wiring algebraic phases into Yellow's loop), hologram (signed wave accumulator), hologram_index, mod, resonance (4-tier query), sdm (Sparse Distributed Memory), simd (resonance-score trait), tiered_query.
- **math/**: functor_bounds, functor_bounds_float, tensor_spectral_512, tensor_spectral_float (YP Phase B functor-audit).
- **memory/**: layout (cache-line aware), mod, ring_buffer (lock-free SPSC).
- **trinity/**: auditor, canonicalization, cgt_bridge, executor, ffi, health, mod ("self-regulating mirror"), predictor (query_id→bucket memory), provenance, safety_invariants, shadow_validator, uncertainty.
- **types/**: graded (grade masks), mod, multivector (128-bit binary multivector XOR+popcount), ternary (±1).
- **ffi/**: EMPTY directory.

## A.3 lib.rs inline FFI
`mirror_mesh_add_paper, mirror_mesh_encode, mirror_mesh_init, mirror_mesh_init_with_thresholds, mirror_mesh_query, mirror_mesh_stats` (the original mirror-mesh C API) + `yp_rerank_engine_new/free/search` (std-gated). Also `pub mod pams { pub use intelligent_shard_manager::* }` re-export, gated on `intelligent_shard_manager`.

## A.4 Binaries (src/bin/, 110 files)
| Bin | Purpose |
|---|---|
| adaptive_ef_bench.rs | P20 adaptive ef per zone (steal A, 2026-10-05) |
| adc_coloc.rs | Build layer-0 colocated code blocks (QG-style) |
| adc_gate.rs | Paired recall gate for 2-bit SQ ADC walk |
| adc_micro.rs | ADC kernel microbench (SIMD/ILP sizing) |
| b27_codec_fidelity.rs | CODEC DUEL 1.5b gate 0 |
| b27_codec_pq_train.rs | CODEC DUEL 1.5b PQ trainer |
| b27_lightfoot_edges.rs | LIGHTFOOT builder |
| b27_lightfoot_fidelity.rs | LIGHTFOOT gate 0 |
| bench_1m_hnsw_ism.rs | 1M multi-edge HNSW vs ISM flat exact |
| bench_batch_insert_384.rs | Phase-3 sweet spot M=16 efC=200 efS=50 |
| bench_hnsw384.rs | 384 HNSW build bench |
| bench_hnsw384_recall.rs | 384 HNSW recall bench |
| bench_ism.rs | ISM bench (pure Rust, no FFI copy) |
| bench_mesh_384.rs | 384-bit mesh bench |
| bench_warm_up.rs | Cold-start warm-up measurement |
| bench_yp_889k.rs | BinaryHNSW ITQ-512 at 889K |
| benchmark_m3.rs | M3.1 speed validation harness |
| benchmark_sharded.rs | Sharded-mesh benchmark |
| bit1_micro.rs | 1-bit popcount path microbench |
| bit_gate.rs | THE COUNCIL RECALL GATE (BUILD PIVOT go/no-go 2026-10-15) |
| build_hnsw_from_flat_ism.rs | BinaryHNSW YPH5v4 from FlatIndex ISM file |
| build_hnsw_from_ism.rs | BinaryHNSW from synthetic ISM |
| cascade_service.rs | — (no header comment) |
| convert_hnsw_v5.rs | v4 → mmap-friendly v5 converter + verify |
| crown_bench.rs | P11 validation CLI for crown core |
| csr_check.rs | P33 equivalence harness + P35 divergence repro |
| dump_v5.rs | Print Rust-loaded v5 node0 hash vs file bytes |
| eval_graph.rs | Graph evaluator, kill-ceiling experiment B |
| functor_audit.rs | YP Phase B functor measurements on real mesh |
| functor_audit_float.rs | Float-embedding functor audit |
| fused2b_bench.rs | P23 2-bit popcount-plane filter on fusion |
| fusion_bench.rs | P21 FUSION: crown route → exact L2 verify |
| gf_a3_build.rs | — (A3 landmark-overlay builder) |
| gf_b_kernel.rs | — (B-phase-2 K1 kernel bench) |
| gf_b_walk.rs | — (73KB walk harness; newest file, Nov 30 02:21) |
| gf_cg_prep_bench.rs | GF_CG CELL #5 prep audit (2026-10-26) |
| gf_coloc_build.rs | — (colocation builder) |
| gf_f17_metric.rs | V17 Fisher-metric local metric store |
| gf_gather8_bench.rs | GLASSFOOT Stage A G0 gather8 |
| gf_landmarks.rs | GLASSFOOT X1 offline landmark picker |
| gf_lg_atlas.rs | — (Leech-Golay atlas) |
| gf_lg_micro.rs | LEECH-GOLAY L1 per-query decode-cost micro |
| gf_lg_pack.rs | LEECH-GOLAY L1 pack 1M SIFT payload |
| gf_lg_selftest.rs | LEECH-GOLAY L1 construction self-tests |
| gf_lg_signs.rs | LEECH-GOLAY L3 signs (gf-lg-v3) |
| gf_p2_fidelity.rs | GF_P2 phase-1 1-bit estimator FIDELITY GATE |
| gf_paris_build.rs | — (PARIS builder) |
| gf_rot_design.rs | ROTATION PROGRAM design writer (gf-rot-v1) |
| gf_rot_selftest.rs | ROTATION PROGRAM self-test |
| gf_sc1_fidelity.rs | — (SC1 fidelity) |
| gf_sc2_build.rs | — (SC2 builder) |
| gf_sc2_kernel.rs | — (SC2 kernel) |
| gf_se_build.rs | — (SE builder) |
| gf_sp_relabel.rs | — (spectral relabel) |
| gf_v_eps_sampler.rs | GF_V V2 empirical \|est−exact\| pair sampler |
| glove_dump_vectors.rs | Dump graph vectors to raw f32 (analysis) |
| glove_ef_sweep.rs | Smallest ef for recall@10 ≥ 0.95 on glove |
| glove_miss_autopsy.rs | H1-on-glove miss-surface autopsy |
| hnsw_check.rs | — (HNSW sanity check) |
| hnsw_extract_ism.rs | Extract hashes+IDs from BinaryHNSW → flat .ism |
| hybrid_ef_bench.rs | P20 corrected: adaptive ef per zone |
| init_m1_models.rs | Bootstrap default M1 component files |
| onebit_bench.rs | P22 1-bit two-tier pool filter on fusion |
| pq4_batch_micro.rs | Batch ADC over packed b=4 Lloyd-Max codes |
| pq4_micro.rs | P39 gate cond 2: PQ4 fastscan ns/cand d=384/768 |
| pq_gate.rs | Paired recall gate for 2-bit SQ ADC walk |
| pq_micro.rs | NEON batch-32 kernel prototype for PQ96 |
| pq_tcoloc.rs | Transposed layer-0 coloc blocks (NEON batch) |
| pq_vamana.rs | Vamana builder over PQ96 codes (81KB — champion builder) |
| probe_self_recall.rs | Exact-hash self-recall probe at given ef |
| query.rs | — (query CLI) |
| rabitq_gate.rs | STEP 4 paired recall/QPS gate (111KB) |
| rebuild_hnsw_from_ism.rs | Rebuild HNSW from ISM flat, ID-aligned |
| repro_v5.rs | 20K-node v4→v5 convert repro |
| rq1_fidelity.rs | BLOCK 23 D2: 1-bit YPT1 batch-kernel fidelity |
| rq1_fidelity_g.rs | SIZE-DIAL 1b: sub-48B 1-bit fidelity |
| rq1_tcoloc.rs | YPT1 transposed coloc builder |
| rq2_edgebytes.rs | BLOCK 7 P40 edge-bound pruning → YPFL v5 |
| rq2_fidelity.rs | Kernel-vs-scalar dot fidelity on real pack data |
| rq2_gorder.rs | — (GOrder relabel) |
| rq2_micro.rs | NEON batch-32 scoring for 2-bit RaBitQ (YPT2) |
| rq2_tcoloc.rs | YPT2 transposed coloc builder |
| rq2_x86_check.rs | Cross-arch validation for x86_64 kernel ports |
| rq2_ypt3.rs | BLOCK 9: YPT3 fused per-node records |
| rq2_ypt5.rs | MOAT M2: YPT3 v2 fused records |
| rq2_ypt6.rs | SIZE-DIAL P1: YPT3 variant |
| shootout_build_hnsw_106k.rs | Build 106K BinaryHNSW matching ISM source |
| step4_canddump.rs | — (Step-4 candidate dump) |
| step4_tripwire.rs | — (Step-4 tripwire) |
| strip_alt_edges.rs | — (alt-edge stripper) |
| test_abstracts_decode.rs | Verify AbstractStore vs papers_5m.db |
| test_gt_shootout.rs | Strict argmin R@1 probe on 10M graph |
| test_holo_empty.rs | — (empty-hologram test) |
| test_shootout.rs | — (shootout test) |
| u2_bench.rs | P24 2-bit popcount-plane filter on fusion |
| validate_m1.rs | M1 validation harness |
| validate_m2.rs | M2 throughput + zero-downtime harness |
| vamana_build.rs | Vamana construction over 512-bit hashes |
| verify_hnsw_alignment.rs | Verify HNSW IDs/hashes align with ISM |
| vibe_bench.rs | P25 VIBE-protocol bench (k=100, recall@100+QPS) |
| ypc_mt.rs | YPC multi-thread throughput + auto-calibration (P26c) |
| ypc_v1.rs | YPC v1: graph on CROWN CODEC reconstruction |
| ypc_v5_convert.rs | P40 spike: v2/v3 graph → v5 (adds quantized codes) |

## A.5 libpams.so exported symbols (nm -D --defined-only)
- **TOTAL exported: 294** — **224 `yp_*`** + 70 non-yp C symbols; **0 Rust-mangled** (clean C surface).
- **yp_* families (prefix → count):** yp_ism 16 · yp_shootout 15 · yp_cascade 13 · yp_binary(_hnsw) 12 · yp_float(_hnsw) 9 · yp_flat 9 · yp_holo(_cascade) 8 · yp_direct 8 · yp_temporal 7 · yp_pq 7 · yp_beacon(_index) 7 · yp_tuner 6 · yp_wave 5 · yp_mesh 5 · yp_hnsw 5 · yp_gold 5 · yp_energy 5 · yp_tensor(_spectral) 4 · yp_spectral(_holo) 4 · yp_shard 4 · yp_itq 4 · yp_engine(_context) 4 · yp_dynamic(_mesh) 4 · yp_rerank(_engine) 3 · yp_query 3 · yp_load 3 · yp_exm 3 · yp_abstracts 3 · then 2-each: soft, set, phyllotactic, linear(_hash), insert, hierarchical, golden(_hash), get, enable, confidence(_score), bipolar, abstract · 1-each: unified, thermal, save, sah, record, purge, proof, predictor, memory, last, itf, index, free, fast, encode, drift, detect, clockwork, build.
- **Non-yp families:** kernel_* 14 · sphere_rotor_bank_* 7 · mirror_mesh_* 6 · clockwork_* 5 · crown_ffi_* 5 · result_cache_* 5 · drift_detector_* 4 · hologram_* 4 · learned_router_* 4 · self_tuner_* 4 · engine_feeder_* 3 · query_* 3 · spectral_coords_* 3 · spectral_stage_* 3.

---

# PART B — Ancestors + recovered layers (Mac)

## B.1 `/Users/mac/yellow_phoenix/recovered_ism_flat/` — recovered ISM shard manager + Flat Array v0.4 + CGT tools
17 files. A recovered standalone package of the ISM (Intelligent Shard Manager v0.3) + Flat Array v0.4 era, with its own Python wrappers and CGT (Conjecture Generator & Tester) tooling. All 9 Rust files DIFFER from current `src/` counterparts (older standalone variants — recovered versions are shorter except parallel_builder):
- `src/intelligent_shard_manager.rs` (511 vs 531 lines) — ISM v0.3 core, 4×50M=200M max
- `src/ism_ffi.rs` (251 vs 256) — ISM ctypes-facing FFI
- `src/flat_array.rs` (280 vs 325) — Flat Array v0.4 O(1) cell-ID lookup
- `src/flat_ffi.rs` (194 vs 370) — Flat Array FFI (current grew the hnsw_* + shootout exports)
- `src/flat_query_engine.rs` (317 vs 320) — Flat query engine
- `src/parallel_builder.rs` (179 vs 80) — parallel builder (recovered version much larger)
- `src/shard.rs` (132 vs 135), `src/shard_query_engine.rs` (41 vs 46), `src/watchdog.rs` (307 vs 310)
- `yp_ism.py` — ctypes wrapper "Python wrapper for the Intelligent Shard Manager (ISM) v0.3" (loads `target/release/libpams.dylib`, learned params at `data/ism_learned.json`)
- `yp_flat.py` — ctypes wrapper "Flat Array v0.4 — O(1) query by sequential cell ID"
- `cgt_watcher.py` — CGT Repository Watcher: monitors src/docs/PROOF_OF_LIFE.md, feeds structural analysis to CGT digest (`logs/cgt/digest.md`); header cites "approved operator 033; no Hamming-only scorers; no proxy operators"
- `cgt_analyze.py` — CGT Flat Array Analyzer: parses flat_array.rs for invariants (sequential_ids, fixed_hash_len=32, checksum_verified, atomic_persist, memory_quota, no_hashmap), feeds conjecture engine
- `docs/cgt_flat_array_v04.md` — CGT analysis spec (2026-07-21): 5 immutable design invariants + baseline (200M PAPs: build 11.84s, p50 1.58µs, p99 3.75µs, 6.4GB)
- `examples/ism_bench.rs` — ISM bench example; `tests/flat_benchmark.rs` + `tests/ism_benchmark.rs` — feature-gated benches (old dash-style features `flat-array`, `intelligent-shard-manager`)

## B.2 ★ THE ORPHAN LIST — `.backups/spectral_wiring_pre/yp_bridge.py` vs current `yp_bridge.py` ★
Backup = pre-spectral-rewiring bridge: **381,684 bytes, 72 top-level defs/classes** (file dated Aug 15 13:31; `yp_bridge.py.pre-auto` has the identical 72-symbol top level). Current = **58,367 bytes, 10 top-level**. `yp_engine.py` (69KB, unified multi-hash engine: ITQ primary + MLP secondary + ITQ-tertiary, torch-based) survives only in this backup dir.

**67 ORPHANS — present in the pre-rewiring bridge, MISSING from the current bridge:**

### 29 orphaned classes
| Class | What it was |
|---|---|
| AccuracyTimer | Historical agreement tracker between TF-IDF and MiniLM top-5 sets |
| AutoEncoder | Automatically picks the best available encoder |
| CymaticsHologram | Metadata-enriched cymatics hologram — papers as frequencies w/ title/date/word metadata |
| DomainRouter | Domain classification wrapper (stub until domain_detector wired) |
| DriftDetector | Wraps Rust drift_detector or rolling-mean tracking |
| DriftMonitor | Python-side rolling R@1 production drift monitor |
| EngineFeeder | Logs every query to query_log.jsonl as paired attempt/result records |
| HybridMesh384 | Two-tier mesh: native HNSW384 on hashes + embedding cosine re-rank via FFI |
| HybridSpectralHNSW | HNSW candidate retrieval + spectral (low-rank) exact re-rank |
| ITQHasher | ITQ-based 512-bit hasher using MiniLM embeddings |
| LatencyBudget | Per-query latency budget: can we afford MiniLM after TF-IDF? |
| LearnedRouter | Wraps learned_router; picks path by domain + thresholds |
| Mesh384 | Honest 384-bit CrystalMesh via FFI (25% less memory, 1.6× faster) |
| NeuralHasher | MLP encoder: text → 512-bit hash in one forward pass |
| OpticalHologram | Complex optical hologram, 4 color channels, progressive harmonics |
| PatternHologram | Pattern multi-channel hologram (Power2/Prime/Fibonacci/Cube keys) |
| PredictorBridge | (predictor bridge) |
| PythonSemanticIndex | (pure-Python semantic index) |
| ResultCache | LRU cache for query results with TTL + metrics |
| RobustEncoder256 | Retrained 256-bit encoder: MiniLM embedding → 256-bit hash |
| SearchResult | Internal result container for SAH ghost scoring |
| SelfLearningTable | Wraps self_learning thresholds, hot-reload aware (`data/self_learning.json`) |
| SelfTuner | Rust self-tuner state machine (shadow mode) |
| SemanticCache | M4.1 LRU cache letting high-confidence hash results skip MiniLM |
| SpectralHologram | Low-rank spectral projection index |
| TrinityDeepWire | Replaces engine.search with Predictor-driven path |
| TrinityMonitor | (trinity monitor) |
| TrinityQueryEngine | Wraps YPEngine with Trinity live path: cache → search → audit feed |
| UnisonEngine | Dual-model unison: TF-IDF fast path + MiniLM-L3 checker |

### 38 orphaned functions
| Function | What it did |
|---|---|
| search(text, top_k=5, candidates=500) | Module-level production search: hash candidate filter + full embedding cosine re-rank |
| encode_paper(title, abstract="") / encode_papers(papers) | Paper → hash encoding entry points |
| get_encoder() / encoder_status() | Encoder selection + status |
| _get_minilm() | Lazy MiniLM loader |
| _cached_encode(query_text, encoder) | LRU-ish query-embedding cache (exact-string keyed) |
| _load_query_embed_cache / _save_query_embed_cache | Persist query embeddings to `data/query_embed_cache.pkl` |
| _load_lib(lib_path=None) | libpams.dylib loader (same search path as RustBridge) |
| _load_itq_embeddings() / _load_itq_search() / _itq_search(query_text, top_k=5) | ITQ search stack |
| hash_text(text, n_bits=256) / hex_to_bytes(h) / _stable_id(paper_id) | SHA-512/256 hashing + ID helpers |
| _search_keyword_fast / _search_beacon_fast / _search_with_fallback / _build_hnsw / _build_arxiv1m_hnsw / _save_hnsw_on_exit | Multi-tier search paths + HNSW fallback/builders (1M arXiv) |
| _finalize(route, results, query_text, engine) | Single point for logging, learning, gravity — once per search |
| _log_query_bucket / _rotate_log_if_needed | Query-bucket logging (50MB rotation) |
| _log_gravity / _flush_gravity_queue | Co-occurrence gravity tracking + flush |
| _run_rebucket_cycle / _propose_bucket_from_gravity / _is_landmark_paper | Gravity → bucket proposal → reinsert cycle (landmarks = gravity>100, never moved) |
| _predictor_learn(query, bucket, bridge) | Predictor feedback learning |
| _cascade_hit / _cascade_miss / _maybe_report_cascade / reset_cascade_counters | Cascade hit/miss telemetry |
| attach_trinity_monitor / enable_trinity_live_path / enable_trinity_deep_wire | Trinity wiring entry points |

### What the current bridge kept / gained
- **Kept (shared 5):** RustBridge, BinaryHNSW, YPEngine, HolographicCascade, _rust_id. **`search_with_sah` SURVIVED** — now a YPEngine method (current line 412; was line 5394 with `use_cascade/use_ghosts` args).
- **Gained (5):** MiniLMITQHasher (lazy MiniLM-L6 + ITQ-512), _BeaconEraHasher (recovered era key, beacon leg only), FlatArray (flat_ffi wrapper), GeometricBrain (view onto shared geometric runtime), get_shared_bridge().

## B.3 `~/Desktop/Phoenix All Folders/crystal_autopoiesis_export/` — crystal-era teaching docs (7 files)
- `YP_ANS_Architecture_Document_v1.0.pdf/.txt` (2026-08-08) — Yellow Phoenix Autonomic Nervous System architecture: port of the Phoenix SIE loop (2,054-line agent, 29 sensors/9 actuators → YP scope: ~8 sensors, 4 actuators; SENSE→CORRELATE→DECIDE→ACT).
- `crystal_growth_engine.txt` — Ray actor: watches `mesh:distress_queue` for NEW signal types, publishes capability_requests to `mesh:predictions` (self-expanding capability discovery).
- `crystal_immune_system.txt` — Ray actor: scrubs mesh streams of out-of-bounds confidence data (immune filter).
- `crystal_self_preservation.txt` — Ray actor: CPU/mem watchdog (>80% → resource_request distress signal).
- `self_healing_engine.txt` — Self-healing loop: auto-repairs /opt/alfred crystal SQLite DBs (integrity checks, auto-create tables).
- `sie_discovery_audit.txt` (57KB) — Read-only audit of alfred-v2 SIE primitives: Autonomic Agent = closest existing SIE heartbeat; 10-item recommended port order (Autonomic Agent → Master Orchestrator → Alert Bridge → Anomaly Detection → …).

## B.4 yp_bridge.py.bak.* archaeology (repo root, 12 variants vs current)
Marker counts (`encode_tabulated` / `SelfLearningTable` / `search_with_sah` occurrences; top-level def count):

| File | Size | Era | defs | encode_tabulated | SelfLearningTable | search_with_sah | Unique vs current |
|---|---|---|---|---|---|---|---|
| yp_bridge.py (CURRENT) | 58K | post-spectral | 10 | 0 | 0 | 1 (method) | — |
| .backup.20260715_141746 | 44K | Jul 15 ITQ era | 8 | 0 | 0 | 0 | 6: PythonSemanticIndex, _itq_search, _load_itq_search, _stable_id, hash_text, hex_to_bytes |
| .bak | 243K | Aug 15 23:05 | 62 | 0 | 2 | 0 | 62 (≈B.2 set minus SearchResult/_build_*/query-cache/search-fallback helpers) |
| .pre-auto | 316K | ≈ spectral_wiring_pre | 72 | 0 | 2 | 1 | 67 — IDENTICAL top-level to B.2 backup |
| .bak.20260811_220538 / _230555 | 419K | Aug 11 | 104 | 6 | 2 | 1 | 94 (see below) |
| .pre-cgt | 420K | pre-CGT | 104 | 6 | 2 | 1 | 94 (same set as Aug 11) |
| .bak.aug17 / .bak.constrained / .before_boot_noise_patch | 442–445K | Aug 17+ | 105 | 6 | 2 | 1 | 95 = Aug-11 set + RustRerankEngine |
| .bak.20260825 / .bak.rerank | 18K | Aug 25 minimal | 5 | 0 | 0 | 0 | 0 (byte-identical sizes; subsets) |
| .bak.autobind | 36K | autobind | 8 | 0 | 0 | 0 | 0 (subset) |

**The Aug-11/aug17 lineage uniquely holds the TABULATED/LATTICE/LUCAS era (never in current, never in the Aug-15 backup):**
- Tabulated: `encode_tabulated`, `encode_tabulated_batch`, `_init_tabulated`, `_get_tabulated_tokenizer` (def lines e.g. aug17:8833–8894)
- Lattice: `_init_lattice`, `hash_to_lattice_6byte`, `lattice_batch_convert`, `lattice_bruteforce_topk`, `lattice_l1_distance`
- Lucas: `_init_lucas`, `lucas_skeleton`, `lucas_reconstruct_512`
- Category routing: `_route_category`, `_route_category_from_embedding`, `_route_categories_from_embedding`, `_load_category_centroids`, `_category_scores`, `_safe_cat_name`
- Sharded/global HNSW: `_init_hnsw_lib`, `_load_global_hnsw`, `_load_hnsw_shard`, `_search_global_hnsw`, `_hnsw_search_category`, `_hnsw_search_multi`, `_ensure_r2`
- Query cache: `_encode_query_cached`, `_query_cache_key`, `query_cache_stats`, `_adaptive_candidates`, `_brute_force_candidates`, `_trinity_feedback`, `hamming_256`
- aug17/constrained/boot_noise only: `class RustRerankEngine`

**Timeline read:** Jul-15 ITQ bridge → Aug-11 tabulated/lattice/lucas full house (104) → Aug-15 slim autopoiesis bridge (72, = spectral_wiring_pre snapshot & .pre-auto) → Aug-17 tabulated restored + RustRerankEngine (105) → pre-cgt (104) → **spectral rewiring → current 10-symbol bridge** (58KB): only RustBridge/BinaryHNSW/YPEngine/HolographicCascade survive, plus new MiniLMITQHasher/_BeaconEraHasher/FlatArray/GeometricBrain/get_shared_bridge. The lost layers: (1) the 29-class autopoiesis suite (B.2), (2) the tabulated/lattice/lucas encoders + category routing + sharded-HNSW stack (B.4). `SelfLearningTable` existed in EVERY ancestor ≥62 defs and is gone now; `search_with_sah` is the one search API that survived (as a YPEngine method).
