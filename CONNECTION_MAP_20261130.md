# YELLOW AUTOPOIESIS — CONNECTION MAP (LIVING DOCUMENT — update on EVERY new nerve found)
# Rule (user-mandated 2026-11-30): every newly discovered nerve/connection attempt gets a row
# the moment it is found; regenerate the Desktop PDF; sync the server copy. Born 2026-11-30
# from the first server breath.
Every nerve the organism tried to connect during its first breath, who requested it,
what the job is, where it points, and its status on BOTH machines.
Legend: ✅ connected · 🔌 unconnected (buildable) · 💤 dormant on BOTH (skeleton-era) · 🛡️ holstered by design · 🚫 Mac-only forever

| # | Nerve | Requester | Job | Target | Mac | Server | How to connect |
|---|---|---|---|---|---|---|---|
| 1 | Search API health | sensors/service_health.py | health-check + restart the YP search API | http://localhost:5001/health | ✅ ran on Mac | 🔌 nothing on :5001 | run scripts/flask_api.py as a systemd service (needs its DB, #2) — THE core muscle |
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
| 14 | Evolution: safety gates | replication/guardian.py + frankenclaw.py | auto-apply safe fixes, 5-layer AST gate, escalate unsafe to Marc | proposals db / code tree | ✅ | present; activation in cycle UNVERIFIED (no log lines yet) | verify on next breath |
| 15 | Evolution: experiment actuator | actuators/experiment.py + experiment_runner.py | execute queued experiments | experiment queue | ✅ | 🛡️ holstered (not passed to smoke) | enable per-run with user word |
| 16 | Evolution: external-AI consultation | (absent — ancestor alfred-v2 had it) | LLM-designed mutations / gap analysis | DeepSeek/SiliconFlow keys in .alfred_secrets | ❌ not in code | ❌ not in code | muscles phase: wire mutator/curiosity to an LLM |
| 17 | Evolution: simulator harness | (absent) | test mutations in simulation before production | — | ❌ none found (soak/stress tests are the closest) | ❌ | muscles phase: build or port from red-phoenix ancestors |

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
