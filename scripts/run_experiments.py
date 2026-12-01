#!/usr/bin/env python3
"""Hourly experiment-runner driver (2026-12-01) — works the organism's own queue."""
import sys
sys.path.insert(0, "/root/yellow_phoenix")
from yp_autonomic.experiment_runner import ExperimentRunner

r = ExperimentRunner().run_pending(3)
print(f"experiments run: {len(r)}")
for x in r[:3]:
    print(" -", str(x)[:110])
