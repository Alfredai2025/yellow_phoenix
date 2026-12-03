# YELLOW AUTOPOIESIS — CONNECTION MAP (LIVING DOCUMENT — update on EVERY new nerve found)
# Rule (user-mandated 2026-11-30): every newly discovered nerve/connection attempt gets a row
# the moment it is found; regenerate the Desktop PDF; sync the server copy. Born 2026-11-30
# from the first server breath.
Every nerve the organism tried to connect during its first breath, who requested it,
what the job is, where it points, and its status on BOTH machines.
Legend: ✅ connected · 🔌 unconnected (buildable) · 💤 dormant on BOTH (skeleton-era) · 🛡️ holstered by design · 🚫 Mac-only forever

| # | Nerve | Requester | Job | Target | Mac | Server | How to connect |
|---|---|---|---|---|---|---|---|
| 1 | Search API health | sensors/service_health.py | health-check + restart the YP search API | http://127.0.0.1:5001/health | ✅ ran on Mac | ✅ CONNECTED 2026-11-30 21:55 — yp-portal.service live, /health ok, FIRST SEARCH SERVED (3 real papers); organism self-cleared its alarm (critical 1→0) | done — refactors aligned (YPEngine sig, _log_error, search iface) |
| 2 | arxiv 1M database | sensors/database_health.py | integrity/schema/WAL checks | data/phoenix_arxiv_1m.db | ✅ present as papers_arxiv_1m.db (1.75GB unified) — sensor name STALE (false alarm on Mac too) | ✅ CONNECTED 2026-11-30 02:10 UTC via symlink phoenix_arxiv_1m.db→papers_arxiv_1m.db; alarms 17→0 live mid-run | done; server-side sensor code fix = optional cosmetics later |
| 3 | autonomic state DB | database_health + agent memory | its own state store | data/yp_autonomic.db | ✅ | ✅ transferred | CONNECTED |
| 4 | hnsw index freshness | staleness check → rebuild_hnsw actuator | rebuild the 1M binary-hnsw when stale | data/binary_hnsw_arxiv1m_m16.bin | present (stale by rule) | ✅ present, flagged stale | index rebuild job (actuator holstered; can run manually) |
| 5 | Holographic cascade FFI | holographic_memory.py | holographic memory layer (mirror insert/query, 8 symbols yp_holo_cascade_*) | libpams.{dylib,so} | 💤 still dormant (feature never built on Mac) | ✅ CONNECTED 2026-11-30 10:14 — built with --features holographic-cascade, 8/8 symbols exported, HolographicMemory loads with NO fallback; server now AHEAD of the Mac foundation on this nerve | done (server); Mac stays dormant per foundation law |
| 6 | mesh health FFI | sensors/geometric_health.py | geometric mesh health snapshot | yp_health_snapshot / yp_free_health_snapshot | 💤 dormant (absent from ALL current source, Mac incl.) | 💤 dormant — verified 0 symbols after the #5 build; symbol exists in NO current .rs | muscles-phase: write/port the health-snapshot FFI (real new code, not a flag) |
| 7 | Lid sensor | sensors/lid_sensor.py | lid state (MacBook pause policy) | ioreg (macOS) | ✅ | 🚫 N/A on server | harmless error line; server variant = constant "open" (muscles phase, optional) |
| 8 | ProcessActuator | actuators/process.py | kill stale procs / restart flask+bridge | pgrep, service mgr | ✅ | 🛡️ not passed to smoke | enable per-run when the world exists + trust established |
| 9 | DatabaseActuator | actuators/database.py | DB maintenance actions | sqlite files | ✅ | 🛡️ not passed | same |
| 10 | Operator escalation | actuators/notify.py | report to Marc | data/operator_inbox.txt | ✅ | ✅ WORKING (live now) | future wire: inbox → yp_notify.sh → phone push |
| 11 | Flask restart target | agent decision (api_unresponsive) | restart flask_api:5001 | process mgr | ✅ | 🛡️ blocked live (proved the safety) | follows #1 + #8 |
| 12 | yp_bridge module | agent imports | Rust bridge wrapper | yp_bridge.py | ✅ | ✅ present | CONNECTED (loads; full function depends on #5/#6) |

| 13 | Evolution: mutator→proposals | replication/mutator.py (in agent loop) | propose self-improvements from fitness history | data/mutation_proposals.db | ✅ | ✅ LIVE — 7,413 proposals, new rows THIS breath; diffs are TODO-stubs (skeleton-grade) | real-diff generation = muscles phase |
| 14 | Evolution: safety gates | replication/guardian.py + frankenclaw.py | auto-apply safe fixes, 5-layer AST gate, escalate unsafe to Marc | proposals db / code tree | ✅ | present but OUTSIDE the live pipeline (guardian: dead import in enterprise_soak; frankenclaw: zero callers) | role decision needed: join or retire (user word) |
| 17b | SANDBOX BLOCKER (found+fixed 2026-11-30) | scripts/join_citations_s2.py line 45 | stray `")` broke py_compile → sandbox's tree-wide syntax gate rejected ALL promotions since the file was written (Mac included — self-modification was NEVER possible) | — | broken | ✅ FIXED (2 chars, commit bd18816) — found by the sandbox itself on the first surgery attempt | done |
| 21 | MUTATION-001 (the first self-modification) | mutator.py via SelfModificationSandbox | dedup gate (identical pending idea → seen_count++, never refiled) + Rule-3 honest metric (event_decay_rates, was cycle_count) | data/mutation_proposals.db | old code | ✅ PROMOTED 2026-11-30 (sandbox tag pre-sandbox-mutator-dedup-001; commits bd18816+84bc921); drawer FROZEN at 7,524 — verified zero growth post-restart | done — fossils' archival awaits user word |
| 18 | Self-modification pipeline (Phase 5) — THE EXISTING SYSTEM | cortex/decision.py:62 → agent.py:412-419 → sandbox.py → change_validation.py | missing_bridge event → auto_rewire → isolation test → validation gate → git-tag → promote | data/rewire_proposals/ + yp_bridge.py | ✅ wired (rewire dir empty — never fed) | ✅ wired; git dependency satisfied TODAY (baseline 083ef4f) | JOIN mutator proposals into sandbox.propose = the one missing link (needs user word) |
| 19 | The Court (2nd-opinion judge) | cortex/court.py (agent.py:104) | validates every decision pre-actuator; Rule 3: auto_rewire needs sandbox success | decisions | ✅ | ✅ LIVE in breaths | connected |
| 20 | Golden Hash Constitutional Clockwork | clockwork_integration.py → Rust ffi_clockwork.rs | adjudicate(telemetry: p50/p99, recall, temp, RAM, autopoiesis score, exam+GIT violations) → override_level + gear | libpams FFI (3 symbols) | ✅ | ✅ 3/3 symbols IN server lib — loadable | wire a telemetry feeder = muscles phase |
| 15 | Evolution: experiment actuator | actuators/experiment.py + experiment_runner.py | execute queued experiments | experiment queue | ✅ | 🛡️ holstered (not passed to smoke) | enable per-run with user word |
| 16 | Evolution: external-AI consultation | (absent — ancestor alfred-v2 had it) | LLM-designed mutations / gap analysis | DeepSeek/SiliconFlow keys in .alfred_secrets | ❌ not in code | ❌ not in code | muscles phase: wire mutator/curiosity to an LLM |
| 17 | ~~Evolution: simulator harness~~ CORRECTED 2026-11-30 | yp_autonomic/sandbox.py (SelfModificationSandbox) | FULL isolation tester: tempdir copy → apply → test → _promote() | project tree + git tags | ✅ EXISTS — my scan missed it (searched 'simulat', not 'sandbox') | ✅ present | WIRED via agent.py:419; needs git repo in root — server got one TODAY |

| 22 | The organism's portal (:5001) | yp-portal.service → scripts/flask_api.py | its own face: /search /health /mesh/* /autonomic/* | waitress 127.0.0.1:5001 | ✅ Mac-era | ✅ LIVE 2026-11-30 (caged 1.5core/8G) | done |
| 23 | Tabulated light encoder | yp_bridge.encode_tabulated (restored from aug17 lineage) | torch-free query encoding, bit-for-bit with MiniLM+ITQ | 62MB token table + local tokenizer | 💤 orphaned by rewiring | ✅ RESTORED + wired first-choice 2026-11-30 | done |
| 24 | The brain (thought_loop) | scripts/thought_loop.py + llm_consult.py (user+server-Kimi build) | autonomous idea→design→gates→promote loop | drawer + sandbox + SiliconFlow | n/a (born on server) | ✅ LIVE + HARNESSED 2026-11-30 (yp-brain.service, caged, gatus) | done |
| 25 | Full-body R1 | autopoiesis_full_server.py | all 13 senses + 5/7 hands (process+rebuild_hnsw untie after E2 control) | the organism itself | ✅ Mac design | ✅ LIVE 2026-11-30 21:37 — critical=0, growth awake, wiring_health seeing | done; 2 hands pending control |

| 26 | Ops: state snapshot | yp-snapshot.timer → /root/yp_state/snapshot.sh | STATE_server.md every 30min + attack watch | /root/yp_state/ | n/a | ✅ LIVE (timer) | done |
| 27 | Ops: morning digest | yp-digest.timer → daily_digest.sh | 07:00 AI-written digest email | Resend | n/a | ✅ LIVE (timer) | done |
| 28 | Ops: gatus heartbeats | yp-gatus-push.timer → gatus_push.sh | service heartbeats → gatus | gatus :3001 | n/a | ✅ LIVE (timer) | done |
| 29 | Ops: command center | yp-command.service → /root/yellow_command/server.py | the live dashboard (:8377) + self-discovery + self-policing | localhost:8377 | n/a | ✅ LIVE | done — self-evolving (layer 1+2) |
| 30 | Ops: the organism service | yp-autopoiesis.service → autopoiesis_full_server.py | the full-body continuous run | the organism | n/a | ✅ LIVE (caged 2core/12G) | done |

| 31 | Golden Hash constitutional pulse | yp-clockwork.timer (hourly :15) → clockwork_live.py | gears advance, G9 drill, sovereign witnesses | libpams FFI | ✅ Mac-era | ✅ LIVE 2026-11-30 (first pulse passed: self-production + self-referentiality) | done; executive arm (engine policy) connects with soak (R2) |
| 32 | Nightly self-tuner | yp-tuner.timer (03:30) → nightly_tuner.py | latency tuning + code audit + knowledge digest (proposes only) | reports | ✅ fleet-era | ✅ ARMED 2026-11-30 | done |
| 33 | Setpoint governor | yp-governor.timer (Mon 03:00) → vines_governor.py --setpoint 75 | weekly profile escalation below setpoint | vines profiles | ✅ fleet-era | ✅ ARMED (first run Mon 12-07) | done |
| 34 | Daily self-quiz | yp-selfq.timer (04:00) → self_question.py | 500 self-queries → inner diary → curiosity fuel | engine + diary | ✅ fleet-era | ✅ ARMED | done |
| 35 | SafetyAutoCalibrator | adopted into the full-body harness (own process watch) | CPU window + drift calibration alerts | self pid | 💤 born orphan | ✅ ADOPTED 2026-11-30 | done |
| 36 | Growth loop organ (FrankenClaw evolution port) | yp-growth.timer (02/10/18:00 UTC) → scripts/growth_cycle.py | pending proposal → mutation_engine variants → sandbox-testbed → fitness_evaluator → winner gates → sandbox.propose (PROPOSE-ONLY, never bypassed) | yp_autonomic/evolution/ + data/growth_results.jsonl | ✅ FrankenClaw source (May-era Mac backup) | ✅ LIVE 2026-12-01 in DRY-RUN mode — sandbox-vetted (tags pre-sandbox-growth-stack-port-1796104909 + r2), first cycles logged, commit 6a95538; live promotion awaits user word | source frankenclaw/evolution (ported 2026-12-01); colima→sandbox substitution: SelfModificationSandbox isolation replaces the Mac/colima container testbed (no VMs on server) |

| 37 | THE SWITCH: master controller | yp-autopoiesis.service → yp_autonomic/orchestrator.py start | the organism runs under its OWN designed lifecycle (PID/signals/status); scaffold harness retired | the body | ✅ Mac design | ✅ LIVE 2026-12-01 (commit 84d5eab) | done |
| 38 | The scholar | thought_loop idea-prompt → phoenix_knowledge.db (7.9M keyword index) | ideas informed by the 100k-paper library | knowledge DB | n/a | ✅ LIVE 2026-12-01 (wire 1) | done |
| 39 | Experiment pipeline | promotions → experiment_queue → yp-experiments.timer (hourly :20) → ExperimentRunner | the designed idea→experiment→validate stage | data/experiment_queue.jsonl | ✅ designed | ✅ LIVE — first 3 experiments ran success:true (queue had waited since Nov 27) | done |
| 40 | The curriculum | scripts/curriculum.py → reading-room pick_from_search → fetch_batch → shelf | curiosity goals become study queries; the room fetches its own weaknesses | curiosity_goals.jsonl → shelf | n/a | ✅ WIRED 2026-12-01 (hnswlib dep added; chained before meals) | first full study-run at the 02:00 meal |
| 41 | Self-digest (the return leg) | scripts/self_digest.py + yp-selfdigest.timer (07:30 CST daily) | the organism's own experience (growth, learnings, goals) rendered → shelved → digested into its library | data/reading_room/texts/self/* | ❌ never existed | ✅ LIVE 2026-12-01 — first digest shelved (self/2026-12-01) | done |
| 42 | Flow audit | yp-flowaudit.timer (06:30 CST daily) → verify_wiring + validate_end_to_end + prove_mesh_lives | the designed validators run daily; digest carries the verdict | /root/yp_state/flow_audit.txt | ✅ scripts existed | ✅ ARMED 2026-12-01 | done |
| 43 | Growth loop (fluid-1) | yp-growth-loop.service → scripts/growth_loop.py (continuous, work-driven) | pending distinct drawer ideas → full growth cycle back-to-back (50s breath), idle backoff 60→900s, event wake; guards: wrap2 scoring window (orch armed AND organism stopped; fluid-4 249fc4a) →idle, load1>10→idle; flock vs timer batch; LLM share guard unchanged | growth_cycle.run_cycles + data/.growth_cycle.lock | n/a (server organ) | ✅ LIVE 2026-12-03 (bd3bd0b + fluid-4) — guard + fast/idle pacing demonstrated; yp-growth.timer stays as fallback until user word | done |
| 44 | Diagnosis watcher (fluid-2) | yp-diagnosis-loop.service → scripts/diagnosis_loop.py | mirror regenerates on CHANGE: failed-units flip/soak change→now, ledger rowid→paced 300s, stale floor 6h; self_diagnosis.json writes only on content change (brain edge-trigger protected), freshness in self_diagnosis_lastcheck.json; fluid-4 window guard | data/self_diagnosis.json | n/a | ✅ LIVE 2026-12-03 (5aac512 + fluid-4) — regen→fast→idle backoff observed live; yp-diagnosis.timer stays as 6h backstop | done |
| 45 | Study loop (fluid-3) | yp-study-loop.service → scripts/study_loop.py | debt-driven selfq/learnings/experiments via their EXISTING services: experiment queue pending (drains), ledger-grew→distill, ≥200 new rows+1500s→selfq meal; budget-paced from llm_consult ledger; fluid-4 window guard + load guard; STOP_FLUID parks all three fluid loops | yp-selfq/yp-learnings/yp-experiments.services | n/a | ✅ LIVE 2026-12-03 (8ce4b9c + 518f8fa + fluid-4) — experiment batches firing on queue debt; timers stay as backstops | done |
| 46 | WAL watchdog nerve (fluid-5) | WalWatchSensor thread (yp-autopoiesis, sensors/event_driven.py) | stats yp_autonomic.db-wal every 5s; fires database_health/wal_bloat at the poll sensor's own 50MB threshold the MOMENT it crosses (hysteresis 25MB, 300s cooldown) → designed consolidate path minus poll latency | cortex.decide via _on_sensor_event | n/a | ✅ LIVE 2026-12-03 (commit 559e35b) — registered 03:58:48; offline fire/hysteresis/re-arm tested | done |
| 47 | Failed-organ nerve (fluid-5) | FailedUnitsSensor thread (yp-autopoiesis) | systemctl --failed yp-* every 30s, baselined at arm, edge-fires service_health/unit_failed per unit ENTERING failed → notify (NEVER auto-restart — F2 territory) | cortex.decide, new map row | n/a | ✅ LIVE 2026-12-03 (559e35b) — registered 03:58:48; baseline-quiet/edge-only tested | done |
| 48 | Phase-5 wrapper → cortex (fluid-6) | run-loop Phase-5 block → _on_sensor_event | cortex/event_sensor.py file_change events (.py only, quiet-by-design) now route through the SAME enrich→record→correlate→decide pipeline (was print-only); paths BASE_DIR-relative; log-once guarded | data/+logs/ .py changes → cortex.decide | n/a | ✅ LIVE 2026-12-03 (commit 76bae53) — pipeline shared with proven fs_rewire_proposals path | done |

## Reading
- The organism's first-breath alarms (api_unresponsive, arxiv_db_missing, hnsw_stale) map to
  rows 1, 2, 4 — its shopping list is exactly rows 1→2→4 in priority order.
- Rows 2, 5, 6 are dormant on the MAC TOO — connecting them grows NEW muscle beyond the
  foundation (user's "muscles in coming months"), not restoration.
- The notify channel (row 10) already works end-to-end on the server.

## Database family (verified byte-complete on server 2026-11-30)
papers_arxiv_1m.db 1.75GB (unified) · phoenix_knowledge.db 762MB · titles_3m.db 356MB ·
droplet_papers_106298.db 179MB · vocab_5m.db 61MB · yp_autonomic.db 12MB · mutation_proposals.db 2MB

## First-breath run record
2026-11-30 02:02–02:32 UTC, 30-min caged (2core/4G), observe-only: stable ~10s cycles,
~64MB RAM, <8% of one core, zero crashes, safety holster proven live (2 blocked restarts).
Nerve #2 connected LIVE mid-run (symlink) — its alarm count froze at 17, zero after.

## PDF regeneration (run after EVERY map update)
    pandoc ~/yp_ann/CONNECTION_MAP_20261130.md --standalone --metadata title="YP Autopoiesis Connection Map" -o /tmp/connmap.html && \
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge" --headless --disable-gpu \
      --print-to-pdf="/Users/mac/Desktop/YP_Autopoiesis_Connection_Map.pdf" /tmp/connmap.html
| 49 | yp-autopoiesis sensors/actuators (service_health, rebuild_hnsw, +YP_BASE_DIR family) | base-dir config for all paths | YP_BASE_DIR env (the organism's own designed override) | was UNSET on server → Mac-path fallbacks (hnsw jam root) | ✅ WIRED 2026-12-03 via systemd drop-in `/etc/systemd/system/yp-autopoiesis.service.d/base-dir.conf` = /root/yellow_phoenix | drop-in + daemon-reload + restart |
