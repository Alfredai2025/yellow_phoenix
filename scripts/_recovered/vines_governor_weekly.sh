#!/bin/bash
# vines_governor_weekly.sh — launchd entry point (Mon 03:00):
# 1) run the vines governor self-exam (autonomic self-tuning)
# 2) heartbeat-commit the health ledger to the public release repo (JOSS clock)
cd /Users/mac/yellow_phoenix
mkdir -p logs
/Users/mac/yellow_phoenix/.venv/bin/python scripts/vines_governor.py --setpoint 75 --queries 500 >> logs/vines_governor.out 2>&1
/Users/mac/yellow_phoenix/scripts/release_heartbeat.sh >> logs/vines_governor.out 2>&1 || echo "[weekly] heartbeat failed (non-fatal)"
