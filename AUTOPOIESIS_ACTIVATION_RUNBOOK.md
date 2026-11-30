# AUTOPOIESIS SERVER ACTIVATION RUNBOOK (2026-11-29)
State: PREPPED — NOT started, nothing scheduled. Start requires the user's explicit word.

## What's ready (all verified tonight)
- **Python**: 3.14.10 venv at /root/yellow_phoenix/.venv (uv-managed; numpy 2.5.5, psutil 7.2.2,
  watchdog). Matches Mac's 3.14 series — organism .pyc caches prove Mac ran cpython-314.
  Zero organism files modified; the 3.12 import error vanished by itself on 3.14 (byte-parity proof).
- **Paths**: symlink /Users/mac/yellow_phoenix → /root/yellow_phoenix covers all 17 hardcoded
  Mac paths. Organism byte-identical to the Mac foundation.
- **Genesis**: YP_GENESIS_PHRASE recovered from ~/yp_ann/COG2_TOPM_RESULT.md and
  SEED-VERIFIED against the Mac binary's embedded seed (0xfd09cb3985864a65) — the server
  organism is born with the SAME genesis identity as the Mac. Stored:
  /root/.yp_genesis_phrase (600) and ~/.alfred_secrets/yp_genesis_phrase (600). Never print it.
- **Engine lib**: cargo build --release (root crate, [lib] name="pams", cdylib) with the
  genesis phrase in env — log /root/pams_build.log. After build:
  ln -sf libpams.so /root/yellow_phoenix/target/release/libpams.dylib
  (loaders look for the .dylib NAME; ctypes/dlopen don't care about extensions — zero code change).
- **Driver**: /root/yellow_phoenix/autopoiesis_smoke_server.py (NEW server-side harness in the
  organism's own run_autonomic.py pattern; notify-only actuators passed in).
- **Caged runner**: /root/yp_autopoiesis_run.sh [minutes] — systemd-run scope: CPUQuota=200%,
  MemoryMax=4G, IOWeight=10, nice 19 + email/push on start/finish/fail.
- **Trial breath PASSED** 2026-11-29 14:51 UTC: 1-min caged, 6 cycles, rc=0, campaign unaffected
  (load steady ~2.7 of 8). Agent self-registered its reflexes (thermal_sleep, release_memory,
  cool, clean_disk) — all pressure-gated; box is healthy (446G free disk, 29G free RAM) → quiet.

## Tomorrow's 30-minute run (USER WORD REQUIRED)
    ssh ssnodes
    /root/yp_autopoiesis_run.sh 30
  Watch:  tail -f /root/yellow_phoenix/logs/autopoiesis_smoke.log
  Stop early:  systemctl stop yp-autopoiesis-smoke.scope
  Window rule: NEVER during a campaign PROBE (timing contamination). BUILD phases are fine caged.
  Current campaign rhythm: builds ~4-6.5h, probes ~2.7h — pick a build window.

## Known gaps = the MUSCLES phase (not blockers for observe-only breaths)
- service_health sensor flags Mac-era services as CRITICAL → operator_inbox spam (expected on
  foreign soil; on Mac those services exist). Silencing = wiring real server services later.
- Feeding (droplet engine): docstring symbol yp_unified_mesh_insert_512 is a fossil (absent from
  ALL current sources, Mac included); real FFI family = mirror_mesh_* (282 exported symbols in
  Mac binary). Wiring feeding = muscles milestone with its own verification.
- Lid/thermal sensors report Mac-isms on Linux; harmless reads.
- Full actuator enablement (process/database) deliberately NOT passed in the smoke harness;
  decide per-run when the time comes.

## Laws (user-mandated)
1. Mac foundation: NEVER remove/change anything (2026-11-29). Server copy is the adaptable home.
2. Autopoiesis starts ONLY on the user's explicit word. Nothing auto-starts, ever.
3. Never during probe windows. Caged always (2 cores / 4G max).
4. The genesis phrase is a crown secret: env-from-file only, never on command lines, never printed.
