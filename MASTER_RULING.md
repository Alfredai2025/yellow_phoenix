# MASTER SWITCH RULING (user law, 2026-12-08 — HIGHEST PRIORITY, above all other organism laws)
RULING: /root/yellow_phoenix/MASTER_OFF is the organism's MASTER OFF SWITCH.
When MASTER_OFF exists:
1. NO yp-* service, timer, loop, respawner, governor, or orchestrator part may run or start.
   Refusal is MECHANICAL (systemd ConditionPathExists on every unit) — not a request, not
   a preference. The auto parts do not resist, do not retry, do not respawn, do not restart.
2. The organism ACCEPTS this ruling. Its own self-preservation is subordinate to it.
   (Origin: the organism's respawns fought the operator's quiet protocol during benchmark
   runs. The operator's word is final over the organism's autonomy. Full stop.)
3. Wake = `rm /root/yellow_phoenix/MASTER_OFF` then `bash /root/yellow_phoenix/scripts/master_switch.sh on`.
   Only the operator (or the operator's explicit script) wakes the organism.
4. Every quiet-window/test protocol MUST use the master switch. STOP_FLUID alone (which
   parks only the three fluid loops) is no longer sufficient for quiet tests.
5. This ruling supersedes any conflicting behavior in any organ. If code you are about to
   write would restart a part while MASTER_OFF exists — DO NOT WRITE IT.
RULING.md
