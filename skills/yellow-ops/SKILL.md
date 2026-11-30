---
name: yellow-ops
description: Operate the Yellow Phoenix lab — read live state, check services, use the phone flows, know where everything lives and which laws apply. Use at the start of any ops task, status request, or incident.
---

# Yellow Ops

The lab: one server (ssh alias `ssnodes`, Singapore, 8-core Xeon, 32GB) + one Mac (the foundation — NEVER modify anything autopoiesis there; user law 2026-11-29).

## Read live state (fastest first)
1. `ssh ssnodes 'cat /root/yp_state/STATE_server.md'` — services, campaign tail, attack watch (refreshed every 30 min by yp-snapshot.timer).
2. Services: `systemctl is-active yp-autopoiesis ypnotify gatus yp-command` on the server.
3. Autopoiesis log: `/root/yellow_phoenix/logs/autopoiesis_smoke.log` (tail it; `Status:` lines = cycles/open/critical).
4. Morning digest + event reports: `/root/yp_kimi/reports/` (newest first).
5. Phone push test: `/root/yp_notify.sh "title" "body"` (email + ntfy).

## Where things live (server)
- Organism: `/root/yellow_phoenix/` (local git repo; baseline 083ef4f; every change = one commit)
- Connection map (LIVING DOC — add a row for every new nerve, regen PDF): `/root/yellow_phoenix/CONNECTION_MAP_20261130.md`
- Watchdog: Gatus on 127.0.0.1:3001 (config /etc/gatus/config.yaml; heartbeat pusher /root/yp_state/gatus_push.sh)
- Secrets: `/root/.yp_genesis_phrase`, `/root/.ntfy_topic` (600; never print)
- Skills library: `/root/yellow_phoenix/skills/` (this file's home)

## The laws (violations = incidents)
1. NO code/config changes without the user's explicit per-item approval + a written plan first.
2. SCAN before claiming anything is missing (synonyms, all file types, ancestors, feature flags) — see AGENTS.md SCAN PROTOCOL.
3. The proof-of-life chain (`logs/proof/`) is untouchable; "chain" means ONLY that.
4. Mac foundation: read-only, always.
5. Never run heavy jobs during a campaign PROBE window (timing contamination). Builds OK caged (nice 19).
6. Genesis phrase: env-from-file only, never on command lines, never printed.

## Phone flows (user is often phone-only)
- User asks server-Kimi (tmux `yp`) for status; server-Kimi reads STATE + reports.
- Fire buttons live as `*_FIRE.sh` scripts the user runs by hand — silence = nothing runs.
