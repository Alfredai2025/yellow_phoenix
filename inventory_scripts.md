# Server Inventory: /root/yellow_phoenix/scripts/ (+ special top-level items)
Cataloged 2026-11-29 (Mac Kimi, read-only via `ssh ssnodes`). Nothing modified.

## Totals
- **Top level: 428 entries = 421 script files (379 `.py`, 41 `.sh`, 1 `.rs` — `gf_b_fnv.rs`) + 7 subdirs**
- Subdirs hold 34 more scripts (`step4/` 22, `archive_july31/` 6, `_recovered/` 3, `predictor_sweep/` 3) + 7 launchd plists + logs/pycache
- **Recursive script total: 455** (the "500+" expectation includes the ~15 `yp_bridge.py.*` backup fossils and sidecar data at repo top level)
- Quarantine gate: `scripts/enforce_quarantine.py` is the gate module (`assert_not_quarantined(pid)`); **7 importers**: bench_quarantine_filter, build_index_10m, build_index_10m_shard, corpus_export, harvest_europepmc, salvage_shards, vines_build_10m
- mtime caveat: mass rsync stamps (2026-11-26 15:38 = server-prep batch touch; 2026-08-15 15:05 = Aug fossil batch). Genuinely live-touched: thought_loop.py, flask_api.py, join_citations_s2.py (all Nov-30), top-level autopoiesis harnesses (Nov 29-30)

## LIVE right now (ps + systemd verified)
| Process | Unit | Script |
|---|---|---|
| autopoiesis_full_server.py (13 senses, 5/7 hands) | yp-autopoiesis.service | top-level harness |
| flask_api.py (:5001, organism's face) | yp-portal.service | scripts/flask_api.py |
| thought_loop.py (the organism thinks on its own, Nov-30 user word) | (nohup) | scripts/thought_loop.py |
| yellow_command/server.py (:8377 dashboard) | yp-command.service | outside scripts/ |
| g2_probe_e2.py (E2 control probe — autopoiesis hands "process/rebuild_hnsw" tied until it finishes) | (nohup) | outside scripts/ |

## Family table
| Family | n | Purpose (from docstrings) | Exemplars | Era / state | Quarantine |
|---|---|---|---|---|---|
| bench_* | 39 | Engine benchmark batteries: 1M synthetic/real, PID A/B, cascade modes, FAISS head-to-heads, quarantine filter | bench_1m_fast, bench_pid_real_1m | Jul–Oct bench era; fleet-dormant (superseded by crown/glove harness) | bench_quarantine_filter |
| benchmark_* | 51 | Param sweeps + recall gates: 1M ef/m32 sweeps, ITQ/static-hash recall, predictor path v1/v2, phase5/6 sharded, unison dual-model | benchmark_1m_ef_sweep, benchmark_unison | same era; dormant | — |
| b1_/b23_/b_subset (b-series) | 6 | One-off mesh/gate experiments (MLP mesh rebuild + self-query recall; B23 gates/sweeps) | b1_rebuild_mlp_mesh, b23_gates.sh | Aug one-shots; complete | — |
| bge_* | 3 | BGE-small 5.65M-ceiling probe encodes (non-production challenger to MiniLM 87.8) | bge_encode_5m | Oct 5M-ceiling campaign; complete | — |
| build_* | 37 | Index/DB builders: true-5M shootout pair, 10M index+shard, unified 512-bit BinaryHNSW, vocab/spell/bigram sidecars, GT builders | build_5m_real, build_unified_binary_hnsw | Jul–Oct build era; dormant (products banked) | build_index_10m, build_index_10m_shard |
| chain_* + overnight + step4_b23 | 8 | Overnight pipeline runners w/ self-healing watchdog (rebuild→verify→extend; auto-resume; determinism stop) | chain_guardian.sh, overnight_ab_20260916.sh | Sep–Nov chain era; superseded by systemd units | — |
| sah_* | 31 | **SAH spectral-beacon alt-retrieval architecture**: stage2–12 smokes, safetensor harvester (bf16 via torch), beacon index/compass/route-probe, cascade prime, registry, self-analysis (detects gaps, requests shards), source finder, qwen15b reharvest | sah_harvester, sah_cascade, sah_self_analysis | Aug–Sep SAH era; **whole architecture shelved, fleet-dormant** | — |
| gf_* | 22 | Glassfoot rabitq gate campaign: track-B multi-rotation sign-voting packer + B1 fidelity, final-composition paired gates (champion vs h2ssg), tc ladders, mr/elp/x1 chains, 1 Rust kernel | gf_comp_gates.sh, gf_b_pack.py, gf_b_fnv.rs | Oct-25 pre-reg'd campaign; dormant since champion banked (ef5120 0.9528 = #7 CPU) | — |
| vines_* | 12 | Vine codes (OPQ64/PQ64/int8-ladder/f16-micro) + 13-weight linear gate at 1.27M/10M + **autonomic governor** (self-exam → hysteresis profile escalation, writes active_profile live) | vines_build, vines_governor, vines_selfexam | Sep–Oct; governor loop shelved; dormant | vines_build_10m |
| train_* + retrain_* | 16 | Model trainers: ITQ 384/512/v2/minilm-static, linear hash v1/v2 + weighted, bipolar, soft encoder, PQ encoder, Trinity predictor v1/v2; 1M retrains | train_itq_384, train_predictor | Jul–Oct; dormant | — |
| tune_* + tuners | ~10 | Hyperparameter tuning: hnsw ef, adaptive threshold, hybrid, soft encoder v1/v2, kfast, tuner comparison, autopoiesis cascade tuner, itq grid, overnight itq search | tune_hnsw_ef, autopoiesis_tuner | Aug–Oct; dormant | — |
| nightly_* | 3 | Nightly self-improvement: query-log-gated ITQ retrain, tuner v2 (NEVER auto-patches, proposes only), autopoiesis loop on real 1M index | nightly_tuner, nightly_autopoiesis | M3.6/M3.7 era; never armed on server; dormant | — |
| validate_* (+proper/big_n/trinity) | ~9 | Milestone + DB validations: M1/M2, end-to-end 512-bit ITQ, papers_5m db/sql, semantic | validate_m1, validate_end_to_end | milestone era; one-shot-complete | — |
| verify_* | 9 | Correctness checks: hnsw coverage + id alignment, cascade fix, functor, timer, wiring, abstracts bin | verify_wiring, verify_cascade_fix | Aug–Oct; one-shot-complete | — |
| zpor_* | 2 | Zero-Point Observer Retrieval — spectral warm-start experiment + recall test | zpor_experiment | Aug experiment; complete | — |
| tge_* | 3 | Trained Geometric Embedding: learned 384→5 projection, does the bivector carry retrievable signal (PyTorch autograd) | tge_prototype | Aug Phase-0; shelved | — |
| soak*/stress* | 5 | Constitutional 24h soak (thermal-aware) + curated 30m; 100k-search gravity stress via live API, 50k stress, adversarial title-corruption recall | soak_24h, adversarial_stress_test | Aug–Sep Mac era; dormant on server | — |
| reading-room cluster | 4 | Closed-loop full-text pipeline (constitutional laws: exam sealed, legal sources only, no daemons), split-pipe feeder, supervised meal.py, knowledge-graph first consumer | closed_loop_reading_room, graph_query | Oct Phase-3; dormant pending Phase-4 trigger | — |
| self-question/curiosity cluster | 5 | Gated self-query meals (LID+DISK gates), query-log seeder, **curiosity_engine (alfred-v2 port; 15,364 completed goals heritage; dormant since Jun 6)**, thought_loop (Nov-30: organism thinks on its own), brain_dryrun (API-brain proof on one banked proposal) | self_question, curiosity_engine, thought_loop | curiosity dormant; **thought_loop LIVE now** | — |
| audit cluster | 5 | Code self-audit (credentials/hot-path prints/bare except/eval), mesh-movement + threshold audits, audit→PDF, deep gap scanner | code_auditor, yp_deep_audit | Aug; dormant | — |
| ingestion cluster | 4 | auto_feed (gated meal wrapper), auto_ingest 6h daemon, unpause_ingestion, embed_new_batch | auto_feed, auto_ingest | Mac launchd era (plists disabled Oct-12 hard rule); dormant | — |
| corpus_export | 1 | Corpus-order pid/text/md5 reconstruction by replaying build rules; quarantine-aware | corpus_export | Oct 10M era; complete | ✓ |
| salvage_* | 1 | Shard forensics after 2026-10-02 kill-buffer losses (gap map + refill) | salvage_shards | Oct-02 incident; complete | ✓ |
| deploy_* | 1 | LEGACY 512-bit ITQ deploy — self-documented "DO NOT USE" (KeyError + shape mismatch) | deploy_512bit_itq | fossil | — |
| portal/telemetry | 12 | flask_api (YPEngine→browser), search_server (iOS app), live_telemetry dashboard, state_monitor, plot/CSV export, telemetry bus, phoenix_bench api+hybrid+update, yp_benchmark_monitor, narrative_translator (telemetry→story), query_logger | flask_api, narrative_translator | **flask_api LIVE (yp-portal :5001)**; rest dormant | — |
| learn/predictor | 4 + dir | learning_proof OFF/ON prereg harness (200 GT-backed queries), learned hash-space reranker (kill-the-float-store, 74 feats), predictor burn-in, predictor_sweep/ auto-tuner w/ state | learning_proof, learned_rerank_5m | Sep–Oct; dormant | — |
| generate_* | 9 | Embedding generators + synthetic corpora (1M/10M/20M Zipf-clustered), ITQ hash gen, engine-audit PDFs | generate_embeddings, generate_1m_synthetic | Jul–Sep; dormant | — |
| fill_missing_* | 5 | Full-text backfill v1–v4 + full_text (stdlib urllib only, no new APIs) | fill_missing_texts_v4 | Aug–Sep; complete | — |
| harvest/acquisition | 6 | EuropePMC PubMed harvest (TDM-legal, quarantine-gated), harvest_targets (diary-driven shopping list, PROPOSE-ONLY), pubmed serial downloader, 51-100 parser, S2 citation join (touched Nov-30), model download | harvest_europepmc, harvest_targets | Sep–Nov; harvest_targets = dormant gem | harvest_europepmc ✓ |
| judge/gt | 3 | Independent GT judges (BGE bi-encoder, Qwen3) + cross-encoder kill-test | judge_bge_gt, kill_test_ce_gt | Oct GT-verification era; complete | — |
| m38_* | 4 | M3.8 10K validation iterations (v1/v2/fixed/final) | m38_final_10k | Aug; complete | — |
| smoke/test | 6 | Wiring smoke 1M, sharded smoke, engine-init test, spectral active/512 smokes | smoke_1m_wiring | Aug–Sep; complete | — |
| sharded index | 4 | Phase-6 sharded HNSW v1/v2, shard merge, burst driver | sharded_index, shard_burst_driver | Aug–Oct; superseded | — |
| ITQ maintenance | ~10 | Hash regen 1M, hashes→bin converters, reload 512, refit hash gates, rebuild itq mesh, regen-from-embeddings | regen_hashes_1m, refit_hash_gate | Aug–Oct; dormant | — |
| ops/daemon | ~12 | start/stop/status_yellow, boot_resume, kill_switch, watchdog, thermal_guard, lid gate + lid sentinel (kill unguarded heavy jobs if lid closed), mark_golden, cleanup, hn_safety_check (iPhone ship gate) | start_yellow.sh, lid_sentinel | Mac ops era (Aug-07/08); dormant on server | — |
| stage/pathd + prism | 4 | Path-D domain fine-tune of MiniLM (train-quarantine docstring) + verdict; PRISM v2 pre-gates (near-tie spectral analysis, measurement-only) | stage1_pathd, prism_v2_pregate_a | Oct–Nov; measurement complete | — |
| step4/ (subdir) | 22 | **Crown/SIFT champion chains**: b20–b27 sweeps/gates/confirm, pack_rabitq v1/v2 (the convention gf_b_pack cites), brute/est probes, dgen/natived/siftgold chains | pack_rabitq.py, b27_siftgold_chain.sh | **Active-campaign family** (glove/champion era, synced from Mac) | — |
| predictor_sweep/ (subdir) | 3 + data | auto_tuner + threshold sweep + sweep-data gen (train/test jsonl) | auto_tuner.py | dormant | — |
| _recovered/ (subdir) | 3 + md | Recovered ops scripts (release_heartbeat, vines_governor_weekly, vpnwatch) + PHOENIX_AUTOPOIESIS_INVENTORY.md | — | recovered fossils | — |
| archive_july31/ (subdir) | 6 | July-31 archive: 10M bench, pq_reranker, routing_gate, shard_router, hnswlib deep validation | validate_hnswlib_deep | archived Jul-31 | — |
| launchd/ (subdir) | 7 plists | Mac launchd units (autofeed, autoingest, lidsentinel, selfquestion, watchtower, vinesgovernor) | — | DISABLED per 2026-10-12 hard rule; inert on server | — |
| misc singles | ~60 | Geometry lab (math_search 50+ formulas, skeptic_sweep exotic geometries, mdtc_gatekeeper math-decision-cascade, combined_geometric_orchestrator, prototype_spectral_diffusion, trajectory_search, ensemble_serendipity 47°-peak, bypass_stack, tail_energy, reverse_engineer_p, gen_lucas_mask, spectral_drift); cascade/PID tooling (pid_extensions, pid_search_path, scale_engine_pid, diagnose_cascade, ann_controller); evals (**eval_semantic_text_recall = "the paper's missing measurement"**, eval_title_author); prereg probes (**probe_e5m1** = 5.1M ef-sensitivity, chain Entry 746 OPEN; matched_bytes_a2_final = Entry-63 kill-the-floats close); integrity_demo (Merkle seal + CRC bit-corruption guard); prove_mesh_lives; encoder_hard_negatives; killceiling_report; head_to_head; two_tier; hybrid_veto pair; geo_effect_curve; hnsw_pareto_grid; incremental_clusters; yp100k_cascade_vs_faiss; exm_load_droplets; prepare_yp_889k; upgrade_fts; spell_correct; dedup_aware_r1; extract_queries; query_expand; measure_cross_check; profile/fast_path router | eval_semantic_text_recall, probe_e5m1, integrity_demo | mixed Aug–Nov; mostly one-shot-complete | — |

## Special top-level items
- **cgt_v2/ — the CGT idea engine: DATA ONLY, no code, no run_daemon.sh present.** Holds the engine's output state: `operator_matrix_real.npy` (8.7MB), `composer_winners.json` (1MB), `approved/independent_discoveries.jsonl` (692KB each), `theorem_candidates.jsonl` (286KB), `pair_queue/pair_rejected/pair_status`, `pending_discoveries.jsonl`, `digest.md` (batches 2026-07-17/18 — mostly FAIL gates; **one PASS: "Hash Byte Skew + Autopoiesis Proposal Diversity", 437.1 ns/call, +0.5% ΔR@10**), `logs/daemon.out` (24.7MB, ends Jul-18 00:37), `proposals/` EMPTY, `snapshots/` (Jul-14), archive = deprecated v4 db. Engine code scattered elsewhere: `cgt/` (src/model_verify.rs + docs), `cgt_v4/` (phase3/ + generated_tools/ — both EMPTY), `recovered_ism_flat/cgt_watcher.py` + `cgt_analyze.py`, top-level `cgt_rerank.py`, `src/trinity/cgt_bridge.rs`. **Verdict: frozen 2026-07-18→23; a complete-but-shelved idea-generation organ with one banked discovery.**
- **soak_wrapper.sh** (Aug-17; .bak Nov-26): Mac-side lid-aware soak supervisor — ioreg clamshell polling, SIGSTOP/SIGCONT pause/resume, never kills, nohup-starts `scripts/soak_24h.py`. Hardcoded `/Users/mac/yellow_phoenix` → **inert on server by design**.
- **enterprise_soak.py** (Nov-26, 175B): root shim re-exporting `EnterpriseSoakController` from `yp_autonomic.enterprise_soak` (alias `SoakTest`). Live import shim.
- **yp_bridge.py** (60KB, Nov-30; +14 backup fossils = engine-era record). Major classes: `MiniLMITQHasher`, `_BeaconEraHasher`, `RustBridge` (ctypes singleton `_YP_LIB_HANDLE` / `get_shared_bridge()`, loads itq_model_1m_512 into Rust statics once), `BinaryHNSW`, `FlatArray`, `YPEngine` (main engine, ~600 lines), `HolographicCascade`, `GeometricBrain`. **LIVE** — imported by flask_api, thought_loop, the autopoiesis stack.
- **autopoiesis_smoke_server.py** (Nov-29): first-breath harness — mirrors `scripts/run_autonomic.py` exactly but 4 sensors + notify-only actuator, time-boxed (default 30 min), SIGTERM-clean. Organism files untouched (foundation law).
- **autopoiesis_full_server.py** (Nov-30, user word): FULL BODY — 13 sensors (hygiene, db, service, resource, encoder-drift, improvement, safety-guardian, prevention, geometric-health, growth, wiring, module-discovery, query-load) + 5/7 actuators ON (notify, database, experiment, auto_rewire via Court+sandbox, throttle); process + rebuild_hnsw tied until E2 control probe finishes. **RUNNING NOW as yp-autopoiesis.service.**
- **proposal_processor.py** (Nov-30): "the evolution organ's right hand" — runs pending rows of `data/mutation_proposals.db` through the organism's own three-judge bench (Guardian risk verdict → MetaReview grade → FrankenClaw AST gate when a real diff exists). **--dry-run only; live mode deliberately unbuilt (requires Marc's word + git layer).**

## The 10 most interesting DORMANT families (powerful but unused)
1. **cgt_v2 CGT idea engine** — a full concept-composition discovery organ (operator matrix, theorem candidates, pair queue, digest) with one banked PASS (+0.5% R@10 @437ns); frozen Jul-18, code scattered, cgt_v4 dirs empty.
2. **sah_* (31)** — an entire alternate spectral-beacon retrieval architecture: harvester→beacon index→cascade→self-analysis→source-finder, with 10 staged smokes. Shelved wholesale.
3. **vines_* governor (12)** — a complete sense-decide-act quality governor (self-exam vs float oracle → hysteresis profile escalation → live active_profile). The organism's quality organ, unplugged.
4. **gf_* (22)** — pre-registered, P27-hardened rabitq gate-campaign harness incl. multi-rotation sign-voting packer + one Rust kernel; dormant since the champion was banked.
5. **curiosity_engine** — alfred-v2 port with 15,364 completed goals of provenance, modernized, never run here (dormant since Jun-6).
6. **reading-room closed loop + meal.py + graph_query** — constitutional full-text learning pipeline + knowledge graph + its first consumer; awaits the Phase-4 trigger word.
7. **learned_rerank_5m + predictor_sweep/** — the kill-the-float-store learned hash-space reranker (checkpointed) and the Trinity predictor auto-tuner with persistent state.
8. **nightly_* + learning_proof** — the whole self-improvement loop: query-gated retrain, propose-only tuner, OFF/ON prereg proof harness. Never armed on the server.
9. **The geometry lab (misc)** — tge bivector learner, zpor spectral warm-start, mdtc math-decision cascade, skeptic_sweep, ensemble_serendipity (47° peak), trajectory_search: a shelf of exotic-geometry experiments, all closed but intact.
10. **portal/telemetry minus flask_api** — live_telemetry dashboards, state_monitor, plot/CSV export, and narrative_translator (telemetry→story). Only flask_api was revived (yp-portal); the rest of the organism's face is asleep.

Honorable mentions: probe_e5m1 (PRE-REGISTERED 5.1M ef-sensitivity, chain Entry 746 OPEN), eval_semantic_text_recall (self-described "the paper's missing measurement"), bge_* 5.65M ceiling probe, harvest_targets (diary-driven acquisition proposer), integrity_demo (Merkle+CRC integrity demonstration).
