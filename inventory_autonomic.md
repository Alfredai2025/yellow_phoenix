# Autonomic Nervous System Inventory — `/root/yellow_phoenix/yp_autonomic/` (ssnodes)

*Cataloged 2026-11-30 by Mac-Kimi (read-only over ssh). 81 Python modules across 6 packages (+ `audit/`, which contains **no code** — only a 1.9 KB `proof_of_life_chain.txt` fragment, Aug 12). `.bak` files and `__pycache__` excluded (8 `agent.py.bak.*` snapshots + 3 other `.bak` files exist in root).*

**Liveness anchors (verified running at catalog time):**
- `yp-autopoiesis.service` → `/root/yellow_phoenix/autopoiesis_full_server.py` (nice 19, .venv) — imports `agent` + 12 sensors + 4 actuators
- `yp-portal.service` → `scripts/flask_api.py` (:5001) — imports `agent` + `orchestrator`
- `scripts/thought_loop.py` — **detached process PID 158299, PPID 1, running since Nov 30 12:02** (NOT a systemd unit) — imports `llm_consult`, `sandbox`, `cortex.court`
- `yp-command.service` (`/root/yellow_command/server.py`) — no `yp_autonomic` imports (string mentions only)

**Verdict legend:** LIVE = in the import graph of a running anchor (incl. transitive & eager package-`__init__` loading) · WIRED-DORMANT = imported, but every importer is itself inactive · ORPHAN = zero importers · FOSSIL = references missing files/symbols or won't parse.

**Counts: LIVE 63 · WIRED-DORMANT 6 · ORPHAN 12 · FOSSIL 0** (total 81)

## Root modules

| Module | Purpose (docstring L1) | Key classes / functions | Importers | State | Notes |
|---|---|---|---|---|---|
| `__init__.py` | 🧠 Yellow Phoenix Autonomic Nervous System | **C:** — · **F:** — | 1 | **LIVE** | pkg: sensors.wiring_health; 2026-08-15 |
| `adaptive_field.py` | MUSEUM — retired 2026-09-24 (chain Entry 760). R2 bipolar-field era. | **C:** AdaptiveField · **F:** — | 0 | **ORPHAN** | ⚠️ self-declared MUSEUM/retired; 2026-11-26 |
| `adversarial_stress.py` | adversarial_stress.py — Constitutional hardening via droplet perturbation | **C:** AdversarialStressTest · **F:** _search_bridge, _result_score, wire_adversarial_stress, run_adversarial_check | 1 | **WIRED-DORMANT** | dormant callers: scripts/soak_24h.py; 2026-08-15 |
| `agent.py` | 🧠 Yellow Phoenix Autonomic Agent | **C:** AutonomicAgent · **F:** — | 6 | **LIVE** | live svc: autopoiesis_full_server.py, flask_api.py; pkg: orchestrator; dormant callers: autopoiesis_smoke_server.py, scripts/run_autonomic.py, scripts/soak_curated_30m.py; 2026-11-26 |
| `autopoiesis_engine.py` | autopoiesis_engine.py — Feed droplets into the geometric mesh using existing FFI | **C:** AutopoiesisEngine · **F:** wire_autopoiesis | 2 | **WIRED-DORMANT** | dormant callers: scripts/soak_24h.py, test_autopoiesis.py; 2026-08-15 |
| `bipolar_rerank.py` | Bipolar re-rank: fast dot product on candidate pool. | **C:** BipolarRerank · **F:** — | 0 | **ORPHAN** | 2026-08-15 |
| `calibrator.py` | *(no docstring)* | **C:** SafetyAutoCalibrator · **F:** — | 0 | **ORPHAN** | 2026-08-15 |
| `change_validation.py` | Change validation gate: sanity-check code changes before they are applied. | **C:** ChangeValidation · **F:** — | 1 | **LIVE** | pkg: sandbox; 2026-11-26 |
| `circuit_breaker.py` | Enterprise Circuit Breaker | **C:** CircuitBreakerOpen, CircuitBreaker, CircuitBreakerRegistry · **F:** — | 2 | **LIVE** | pkg: actuators.process, sensors.wiring_health; 2026-08-15 |
| `clockwork_integration.py` | Yellow Phoenix — Constitutional Clockwork Python Integration | **C:** ConstitutionalEngine · **F:** get_engine, constitutional_tick | 0 | **ORPHAN** | 2026-08-15 |
| `engine_feeder.py` | Engine Feeder — Python bridge to Rust engine_feeder FFI. | **C:** EngineFeeder · **F:** — | 0 | **ORPHAN** | string-ref only (1 file(s)); 2026-08-15 |
| `enterprise_soak.py` | *(no docstring)* | **C:** EnterpriseSoakController · **F:** — | 2 | **LIVE** | pkg: agent; dormant callers: enterprise_soak.py; 2026-11-26 |
| `experiment_runner.py` | 🔬 Experiment Runner | **C:** ExperimentRunner · **F:** — | 1 | **LIVE** | pkg: actuators.experiment; 2026-08-15 |
| `feedback_loop.py` | Feedback loop for adaptive field learning. | **C:** FeedbackLoop · **F:** — | 0 | **ORPHAN** | 2026-08-15 |
| `governor.py` | 🔮 Yellow Phoenix Safety Governor | **C:** GovernanceDecision, SafetyGovernor · **F:** — | 1 | **LIVE** | pkg: agent; 2026-08-15 |
| `holographic_memory.py` | HolographicMemory — bridge to Rust HolographicCascade for autonomic resonant memory. | **C:** HolographicMemory · **F:** — | 1 | **LIVE** | pkg: agent; 2026-08-15 |
| `knowledge_seed.py` | knowledge_seed.py — Seed knowledge graph from droplet gold books | **C:** KnowledgeSeed · **F:** seed_knowledge_graph | 2 | **WIRED-DORMANT** | dormant callers: scripts/reading_room_feed.py, scripts/soak_24h.py; 2026-08-15 |
| `llm_consult.py` | llm_consult — the organism's API brain (connection-map nerve #16). | **C:** — · **F:** _load_key, _privacy_gate, _month_tokens, consult | 2 | **LIVE** | live svc: thought_loop.py; dormant callers: scripts/brain_dryrun.py; ⚠️ references missing `/root/crown`; 2026-11-30 |
| `log_janitor.py` | log_janitor.py — Intelligent, thermal-aware log retention for constitutional soak | **C:** IntelligentLogJanitor · **F:** wire_log_janitor | 1 | **WIRED-DORMANT** | dormant callers: scripts/soak_24h.py; 2026-08-15 |
| `memory.py` | 🧠 Yellow Phoenix Autonomic Memory | **C:** AutonomicEvent, Decision, CircuitBreaker, AutonomicMemory · **F:** rbac_check, _get_conn, init_db | 7 | **LIVE** | pkg: agent, cortex.correlation, cortex.decision, governor…; 2026-08-15 |
| `meta_review.py` | 🪞 Yellow Phoenix Meta-Cognitive Review | **C:** MetaReview · **F:** meta_review_decision, grade_action | 2 | **LIVE** | pkg: agent; dormant callers: proposal_processor.py; 2026-08-15 |
| `orchestrator.py` | 🎛️ Yellow Phoenix Autonomic Orchestrator | **C:** AutonomicOrchestrator · **F:** main | 1 | **LIVE** | live svc: flask_api.py; 2026-08-15 |
| `power_mode.py` | Power mode — the autopoiesis cycle's master gate. | **C:** PowerMode · **F:** get_power_mode, set_power_mode, autopoiesis_allowed | 2 | **LIVE** | pkg: agent; dormant callers: scripts/learning_proof.py; 2026-11-26 |
| `predictor_persist.py` | Predictor/causal web persistence — the brain's daily amnesia, cured. | **C:** — · **F:** _now, fed_key, _load_fed, _save_fed, export_web (+2) | 0 | **ORPHAN** | 2026-11-26 |
| `query_patterns.py` | query_patterns.py — Analyze droplet text to tune cascade router | **C:** QueryPatternAnalyzer · **F:** tune_cascade_router | 1 | **WIRED-DORMANT** | dormant callers: scripts/soak_24h.py; 2026-08-15 |
| `r2_field.py` | R2 Candidate Generator | **C:** R2Field · **F:** — | 0 | **ORPHAN** | 2026-08-15 |
| `r2_tuner.py` | Auto-equilibrium tuner for R2Field. | **C:** R2Tuner · **F:** — | 0 | **ORPHAN** | 2026-08-15 |
| `sandbox.py` | Self-modification sandbox — test code changes in isolation before promotion. | **C:** SelfModificationSandbox · **F:** — | 2 | **LIVE** | live svc: thought_loop.py; pkg: agent; 2026-11-26 |
| `semantic_memory.py` | Semantic Memory RAG — bridge from autonomic layer into Yellow Phoenix retrieval. | **C:** SemanticMemory · **F:** — | 0 | **ORPHAN** | 2026-08-15 |
| `shadow_drift.py` | shadow_drift.py — Shadow Query Drift Detection | **C:** ShadowDriftDetector · **F:** _search_bridge, _result_score, wire_shadow_drift, run_shadow_check | 1 | **WIRED-DORMANT** | dormant callers: scripts/soak_24h.py; 2026-08-15 |
| `startup_recovery.py` | 🛡️ Startup Recovery | **C:** StartupRecovery · **F:** — | 0 | **ORPHAN** | 2026-08-15 |
| `trend_monitor.py` | TrendMonitor — trend-aware, cross-signal diagnostic for soak testing. | **C:** TrendMonitor · **F:** — | 0 | **ORPHAN** | string-ref only (1 file(s)); 2026-11-26 |

## `sensors/`

| Module | Purpose (docstring L1) | Key classes / functions | Importers | State | Notes |
|---|---|---|---|---|---|
| `__init__.py` | 🔭 Yellow Phoenix Autonomic Sensors | **C:** Sensor, DummySensor · **F:** — | 14 | **LIVE** | pkg: agent, sensors.database_health, sensors.encoder_drift, sensors.geometric_health…; 2026-08-15 |
| `database_health.py` | 🔭 Database Health Sensor | **C:** DatabaseHealthSensor · **F:** — | 7 | **LIVE** | live svc: autopoiesis_full_server.py, flask_api.py; pkg: orchestrator, sensors; dormant callers: autopoiesis_smoke_server.py, scripts/run_autonomic.py, scripts/soak_curated_30m.py; 2026-11-26 |
| `disk_pressure.py` | Disk pressure sensor with autonomic throttle signal. | **C:** DiskPressureSensor · **F:** — | 2 | **LIVE** | pkg: sensors; dormant callers: scripts/soak_24h.py; 2026-08-15 |
| `encoder_drift.py` | 🔭 Encoder Drift Sensor | **C:** EncoderDriftSensor · **F:** — | 5 | **LIVE** | live svc: autopoiesis_full_server.py, flask_api.py; pkg: orchestrator, sensors; dormant callers: scripts/soak_curated_30m.py; 2026-08-15 |
| `event_driven.py` | Event-driven sensors — wake on actual system events instead of polling. | **C:** EventDrivenSensor, FileSystemSensor · **F:** — | 2 | **LIVE** | pkg: agent, sensors; 2026-08-15 |
| `geometric_health.py` | 🔭 Geometric Health Sensor | **C:** GeometricHealthSensor · **F:** — | 4 | **LIVE** | live svc: autopoiesis_full_server.py; pkg: orchestrator, sensors; dormant callers: scripts/soak_curated_30m.py; 2026-08-15 |
| `growth.py` | 🌱 Yellow Phoenix Growth Engine | **C:** GrowthSensor · **F:** — | 5 | **LIVE** | live svc: autopoiesis_full_server.py; pkg: experiment_runner, orchestrator, sensors; dormant callers: scripts/soak_curated_30m.py; 2026-08-15 |
| `health_sensor.py` | Health sensor: monitor system vitals and emit alerts. | **C:** HealthSensor · **F:** — | 1 | **LIVE** | pkg: agent; 2026-08-15 |
| `improvement.py` | 🔭 Improvement Sensor | **C:** ImprovementSensor · **F:** — | 5 | **LIVE** | live svc: autopoiesis_full_server.py, flask_api.py; pkg: orchestrator, sensors; dormant callers: scripts/soak_curated_30m.py; 2026-08-15 |
| `lid_sensor.py` | Lid state sensor for thermal protection on macOS. | **C:** LidSensor · **F:** — | 2 | **LIVE** | pkg: agent, sensors; 2026-08-15 |
| `module_discovery.py` | 🔍 Module Discovery Sensor | **C:** ModuleDiscoverySensor · **F:** — | 4 | **LIVE** | live svc: autopoiesis_full_server.py; pkg: orchestrator, sensors; dormant callers: scripts/soak_curated_30m.py; 2026-08-15 |
| `prevention.py` | 🔭 Prevention Sensor | **C:** PreventionSensor · **F:** — | 5 | **LIVE** | live svc: autopoiesis_full_server.py, flask_api.py; pkg: orchestrator, sensors; dormant callers: scripts/soak_curated_30m.py; 2026-08-15 |
| `query_load.py` | Query Load Sensor | **C:** QueryLoadSensor · **F:** — | 4 | **LIVE** | live svc: autopoiesis_full_server.py; pkg: orchestrator, sensors; dormant callers: scripts/soak_curated_30m.py; 2026-08-15 |
| `resource_pressure.py` | 🔭 Resource Pressure Sensor | **C:** ResourcePressureSensor · **F:** — | 7 | **LIVE** | live svc: autopoiesis_full_server.py, flask_api.py; pkg: orchestrator, sensors; dormant callers: autopoiesis_smoke_server.py, scripts/run_autonomic.py, scripts/soak_curated_30m.py; 2026-08-15 |
| `safety_guardian.py` | 🔭 Safety Guardian Sensor | **C:** SafetyGuardianSensor · **F:** — | 5 | **LIVE** | live svc: autopoiesis_full_server.py, flask_api.py; pkg: orchestrator, sensors; dormant callers: scripts/soak_curated_30m.py; 2026-11-26 |
| `service_health.py` | 🔭 Service Health Sensor | **C:** ServiceHealthSensor · **F:** — | 7 | **LIVE** | live svc: autopoiesis_full_server.py, flask_api.py; pkg: orchestrator, sensors; dormant callers: autopoiesis_smoke_server.py, scripts/run_autonomic.py, scripts/soak_curated_30m.py; 2026-08-15 |
| `system_hygiene.py` | 🔭 System Hygiene Sensor | **C:** SystemHygieneSensor · **F:** — | 7 | **LIVE** | live svc: autopoiesis_full_server.py, flask_api.py; pkg: orchestrator, sensors; dormant callers: autopoiesis_smoke_server.py, scripts/run_autonomic.py, scripts/soak_curated_30m.py; 2026-08-15 |
| `wiring_health.py` | 🔌 Enterprise Wiring Health Probe | **C:** WiringHealthSensor · **F:** — | 4 | **LIVE** | live svc: autopoiesis_full_server.py; pkg: orchestrator, sensors; dormant callers: scripts/soak_curated_30m.py; 2026-08-15 |

## `actuators/`

| Module | Purpose (docstring L1) | Key classes / functions | Importers | State | Notes |
|---|---|---|---|---|---|
| `__init__.py` | 🔧 Yellow Phoenix Autonomic Actuators | **C:** Actuator, DummyActuator · **F:** — | 17 | **LIVE** | live svc: autopoiesis_full_server.py, flask_api.py; pkg: actuators.auto_rewire, actuators.clean_disk, actuators.cool, actuators.database…; dormant callers: autopoiesis_smoke_server.py, scripts/run_autonomic.py, scripts/soak_curated_30m.py; 2026-08-15 |
| `auto_rewire.py` | 🔧 Auto-Rewire Actuator | **C:** AutoRewireActuator · **F:** — | 3 | **LIVE** | live svc: autopoiesis_full_server.py; pkg: actuators, orchestrator; 2026-08-15 |
| `clean_disk.py` | Disk cleanup actuator — purge old logs and temp files. | **C:** CleanDiskActuator · **F:** — | 2 | **LIVE** | pkg: actuators, agent; 2026-08-15 |
| `cool.py` | Thermal cooling actuator — throttle down to reduce heat. | **C:** CoolActuator · **F:** — | 2 | **LIVE** | pkg: actuators, agent; 2026-08-15 |
| `database.py` | 🔧 Database Actuator | **C:** DatabaseActuator · **F:** — | 1 | **LIVE** | loaded via package `__init__` only; pkg: actuators; 2026-08-15 |
| `experiment.py` | 🔧 Experiment Actuator | **C:** ExperimentActuator · **F:** — | 1 | **LIVE** | loaded via package `__init__` only; pkg: actuators; 2026-08-15 |
| `notify.py` | 🔧 Notify Actuator | **C:** NotifyActuator · **F:** — | 1 | **LIVE** | loaded via package `__init__` only; pkg: actuators; 2026-08-15 |
| `process.py` | 🔧 Process Actuator | **C:** ProcessActuator · **F:** — | 1 | **LIVE** | loaded via package `__init__` only; pkg: actuators; 2026-08-15 |
| `rebuild_hnsw.py` | 🔧 Rebuild HNSW Actuator | **C:** RebuildHNSWActuator · **F:** — | 2 | **LIVE** | pkg: actuators, orchestrator; 2026-08-15 |
| `release_memory.py` | Release memory pressure actuator. | **C:** ReleaseMemoryActuator · **F:** — | 2 | **LIVE** | pkg: actuators, agent; 2026-08-15 |
| `throttle.py` | Throttle Actuator | **C:** ThrottleActuator · **F:** — | 4 | **LIVE** | live svc: autopoiesis_full_server.py; pkg: actuators, orchestrator; dormant callers: scripts/soak_curated_30m.py; 2026-08-15 |

## `cortex/`

| Module | Purpose (docstring L1) | Key classes / functions | Importers | State | Notes |
|---|---|---|---|---|---|
| `__init__.py` | 🧠 Yellow Phoenix Decision Cortex | **C:** — · **F:** — | 0 | **LIVE** | executes as parent package of live `cortex.*` imports; 2026-08-15 |
| `causal.py` | Dynamic Causal Engine — links sensor events into cause-effect chains. | **C:** CausalLink, DynamicCausalEngine · **F:** — | 2 | **LIVE** | pkg: agent, predictor_persist; 2026-08-15 |
| `correlation.py` | 🔗 Yellow Phoenix Cross-Correlation Engine | **C:** Correlation, CrossCorrelationEngine · **F:** — | 1 | **LIVE** | pkg: agent; 2026-08-15 |
| `court.py` | Brain Validation Layer — lightweight court before actuator execution. | **C:** Verdict, Court · **F:** — | 2 | **LIVE** | live svc: thought_loop.py; pkg: agent; 2026-08-15 |
| `decision.py` | 🧠 Yellow Phoenix Decision Cortex | **C:** Decision, RuleBasedCortex · **F:** — | 2 | **LIVE** | pkg: agent, cortex; 2026-08-15 |
| `event_sensor.py` | Cortex-facing event-driven sensor wrapper (Phase 5). | **C:** EventDrivenSensor · **F:** — | 1 | **LIVE** | pkg: agent; 2026-08-15 |
| `preemption.py` | Cortex-facing PredictivePreemption wrapper (Phase 1). | **C:** PredictivePreemption · **F:** — | 1 | **LIVE** | pkg: agent; 2026-08-15 |
| `sandbox.py` | Cortex-facing self-modification sandbox wrapper (Phase 5). | **C:** SelfModificationSandbox · **F:** — | 1 | **LIVE** | pkg: agent; 2026-08-15 |

## `replication/`

| Module | Purpose (docstring L1) | Key classes / functions | Importers | State | Notes |
|---|---|---|---|---|---|
| `__init__.py` | Replication layer — architecture-level self-modification. | **C:** — · **F:** — | 0 | **LIVE** | executes as parent package of live `replication.*` imports; eagerly imports all 6 submodules; 2026-08-15 |
| `frankenclaw.py` | FrankenClaw — AST-based code mutation safety gate. | **C:** MutationReport, FrankenClaw · **F:** — | 2 | **LIVE** | pkg: actuators.auto_rewire, replication; 2026-08-15 |
| `guardian.py` | Guardian — safety escalation and auto-remediation. | **C:** RemediationAction, Guardian · **F:** — | 3 | **LIVE** | pkg: enterprise_soak, replication; dormant callers: proposal_processor.py; 2026-08-15 |
| `mutator.py` | Mutator — proposes architecture changes based on fitness history. | **C:** MutationProposal, Mutator · **F:** — | 2 | **LIVE** | pkg: agent, replication; 2026-11-30 |
| `nursery.py` | Nursery — isolated test runner for proposed mutations. | **C:** NurseryResult, Nursery · **F:** — | 1 | **LIVE** | loaded via package `__init__` only; pkg: replication; 2026-08-15 |
| `predictor.py` | Predictor — anticipatory monitoring and pre-warming. | **C:** Predictor · **F:** — | 2 | **LIVE** | pkg: agent, replication; 2026-08-15 |
| `promoter.py` | Promoter — atomic promotion of validated mutations. | **C:** Promoter · **F:** — | 1 | **LIVE** | loaded via package `__init__` only; pkg: replication; 2026-08-15 |

## `immune/`

| Module | Purpose (docstring L1) | Key classes / functions | Importers | State | Notes |
|---|---|---|---|---|---|
| `__init__.py` | 🛡️ Yellow Phoenix Immune System | **C:** — · **F:** — | 1 | **LIVE** | pkg: agent; 2026-08-15 |
| `disk.py` | 💾 Disk Pressure Immunity — Phase 6B Immune System | **C:** DiskPressureImmunity · **F:** — | 1 | **LIVE** | loaded via package `__init__` only; pkg: immune; 2026-08-15 |
| `predictive_preemption.py` | PredictivePreemption — causal-aware failure prediction for the immune layer. | **C:** PredictivePreemption · **F:** — | 1 | **LIVE** | pkg: agent; 2026-08-15 |
| `preemption.py` | 🔮 Predictive Preemption — Phase 6A Immune System | **C:** PredictivePreemption · **F:** — | 1 | **LIVE** | loaded via package `__init__` only; pkg: immune; 2026-08-15 |
| `reflex.py` | ⚡ Reflex Arc — Phase 1 Immune System | **C:** ReflexArc · **F:** — | 1 | **LIVE** | loaded via package `__init__` only; pkg: immune; 2026-08-15 |
## Summary of states

| State | Count | Modules |
|---|---|---|
| **LIVE** | 63 | `__init__.py`, `actuators/__init__.py`, `actuators/auto_rewire.py`, `actuators/clean_disk.py`, `actuators/cool.py`, `actuators/database.py`, `actuators/experiment.py`, `actuators/notify.py`, `actuators/process.py`, `actuators/rebuild_hnsw.py`, `actuators/release_memory.py`, `actuators/throttle.py`, `agent.py`, `change_validation.py`, `circuit_breaker.py`, `cortex/__init__.py`, `cortex/causal.py`, `cortex/correlation.py`, `cortex/court.py`, `cortex/decision.py`, `cortex/event_sensor.py`, `cortex/preemption.py`, `cortex/sandbox.py`, `enterprise_soak.py`, `experiment_runner.py`, `governor.py`, `holographic_memory.py`, `immune/__init__.py`, `immune/disk.py`, `immune/predictive_preemption.py`, `immune/preemption.py`, `immune/reflex.py`, `llm_consult.py`, `memory.py`, `meta_review.py`, `orchestrator.py`, `power_mode.py`, `replication/__init__.py`, `replication/frankenclaw.py`, `replication/guardian.py`, `replication/mutator.py`, `replication/nursery.py`, `replication/predictor.py`, `replication/promoter.py`, `sandbox.py`, `sensors/__init__.py`, `sensors/database_health.py`, `sensors/disk_pressure.py`, `sensors/encoder_drift.py`, `sensors/event_driven.py`, `sensors/geometric_health.py`, `sensors/growth.py`, `sensors/health_sensor.py`, `sensors/improvement.py`, `sensors/lid_sensor.py`, `sensors/module_discovery.py`, `sensors/prevention.py`, `sensors/query_load.py`, `sensors/resource_pressure.py`, `sensors/safety_guardian.py`, `sensors/service_health.py`, `sensors/system_hygiene.py`, `sensors/wiring_health.py` |
| **WIRED-DORMANT** | 6 | `adversarial_stress.py`, `autopoiesis_engine.py`, `knowledge_seed.py`, `log_janitor.py`, `query_patterns.py`, `shadow_drift.py` |
| **ORPHAN** | 12 | `adaptive_field.py`, `bipolar_rerank.py`, `calibrator.py`, `clockwork_integration.py`, `engine_feeder.py`, `feedback_loop.py`, `predictor_persist.py`, `r2_field.py`, `r2_tuner.py`, `semantic_memory.py`, `startup_recovery.py`, `trend_monitor.py` |
| **FOSSIL** | 0 | — |

## Surprising discoveries

1. **`scripts/thought_loop.py` is a live, unsupervised self-modification loop.** Detached (PPID 1), not under systemd, started Nov 30 12:02 — it wires `llm_consult` (API brain) + `SelfModificationSandbox` + `cortex.Court`. If it dies nothing restarts it; if it misbehaves nothing gates it. It is the sole thing keeping `llm_consult` LIVE.
2. **`llm_consult.py` (created Nov 30, root-owned — newest organ) references `/root/crown`, which does not exist on this box.** Live code with a dangling path (may be an optional branch, but unverified).
3. **`soak_24h.py` is the sole life-support for 5 organs** (`adversarial_stress`, `autopoiesis_engine`, `log_janitor`, `query_patterns`, `shadow_drift` — plus `knowledge_seed` shared with `reading_room_feed.py`). None of those callers are running → the whole constitutional-soak sensorium is WIRED-DORMANT.
4. **The entire R2/bipolar era is orphaned in place:** `adaptive_field` (self-declared "MUSEUM — retired 2026-09-24, chain Entry 760"), `r2_field`, `r2_tuner`, `bipolar_rerank`, `feedback_loop` — zero importers, kept as museum pieces inside the live package.
5. **Organs that look important but are ORPHANs:** `startup_recovery.py` (🛡️ startup crash recovery — nothing calls it at boot!), `calibrator.py` (`SafetyAutoCalibrator`, no docstring, nothing calls it), `semantic_memory.py` (RAG bridge into YP retrieval), `clockwork_integration.py` (Constitutional clockwork engine), `predictor_persist.py` ("the brain's daily amnesia, cured" — Nov 26, but unwired), `trend_monitor.py`, `engine_feeder.py` (Rust FFI bridge).
6. **Every sensor/actuator is LIVE only because the package `__init__` files eagerly import all submodules** — `agent` imports the packages, so even never-instantiated organs (e.g. `sensors/lid_sensor.py`, a Mac lid-close sensor on a headless server) load at runtime. Verdicts of "loaded via package `__init__` only" flag the shallowest wiring.
7. **`audit/` is a code-less stub** — just a `proof_of_life_chain.txt` fragment (Aug 12), not the real chain (which lives Mac-side).
8. **8 `agent.py.bak.*` snapshots** (phase2–5, holo, thermal, pre-restart) sit inside the package root — dead weight, excluded from this catalog but worth a cleanup decision.
