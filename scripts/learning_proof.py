#!/usr/bin/env python3
"""Learning Proof harness — OFF vs ON, fresh runs, GT-backed.

Per PREREG (data/learning_proof/PREREG.md):
- Fixed 200 queries (GT-backed, from query_log.db's first 200).
- Ground truth: source pid in top-1. The query→pid map is recovered
  from seed_query_log's seed-42 sample (same papers, same order).
- OFF: YP_POWER_MODE=paused (autopoiesis cycle does not fire).
- ON:  YP_POWER_MODE=high, one full autopoiesis cycle (nightly
  autopoiesis PID tune) completes between runs.
- 3 repetitions per condition, median + spread reported.
- Cold-cache scoring (use_cache=False).
"""
import json
import os
import random
import sqlite3
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from yp_bridge import YPEngine  # noqa: E402
from yp_autonomic.power_mode import set_power_mode  # noqa: E402

FIXED_IDS = ROOT / "data" / "learning_proof" / "fixed_200_ids.txt"
HEART = ROOT / "data" / "phoenix_arxiv_1m.db"
REPS = 3


def load_fixed_200():
    """The fixed set: query_text + source pid from the frozen GT file."""
    return json.load(open(ROOT / "data" / "learning_proof" / "fixed_200_gt.json"))


def recover_pid_map():
    """Not used — GT file carries source_pid directly."""
    return {}


def run_condition(engine, fixed, pid_map, label):
    """Fresh-run R@1: score each query, source pid in top-1."""
    hits = 0
    scored = 0
    lat = []
    for e in fixed:
        q = e["query"]
        t0 = time.perf_counter()
        results = engine.search(q, top_k=5, use_cache=False)
        lat.append((time.perf_counter() - t0) * 1000)
        src = e.get("source_pid")
        if src is None:
            continue
        scored += 1
        top_ids = [r.get("id") for r in results if isinstance(r, dict)]
        if src in top_ids[:1]:
            hits += 1
    r1 = 100.0 * hits / max(1, scored)
    return r1, scored, statistics.median(lat)


def autopoiesis_cycle():
    """One full cycle: the nightly PID tune (ingest + tune)."""
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "nightly_autopoiesis.py")],
        capture_output=True, text=True, timeout=1800, cwd=str(ROOT),
    )
    tail = (r.stdout or "").strip().splitlines()[-2:]
    return r.returncode, " | ".join(tail)


def main():
    fixed = load_fixed_200()
    pid_map = {}
    print(f"fixed set: {len(fixed)} queries, GT-backed")

    engine = YPEngine()
    results = {}

    for mode, label in (("paused", "OFF"), ("high", "ON")):
        set_power_mode(mode)
        reps = []
        for rep in range(REPS):
            r1, scored, p50 = run_condition(engine, fixed, pid_map, label)
            reps.append(r1)
            print(f"  {label} rep {rep+1}: R@1 {r1:.1f}% ({scored} scored, p50 {p50:.2f}ms)")
            if mode == "high" and rep == 0:
                rc, tail = autopoiesis_cycle()
                print(f"  ON autopoiesis cycle: rc={rc} {tail}")
        med = statistics.median(reps)
        spread = max(reps) - min(reps)
        results[label] = {"median": med, "spread": spread, "reps": reps}
        print(f"{label}: median {med:.1f}%, spread ±{spread:.1f}")

    delta = results["ON"]["median"] - results["OFF"]["median"]
    print(f"\nDELTA (ON - OFF): {delta:+.1f} points (pass criterion: ≥ +2.0)")
    out = {"off": results["OFF"], "on": results["ON"], "delta": delta,
           "fixed_set_size": len(fixed)}
    with open(ROOT / "data" / "learning_proof" / "results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("results → data/learning_proof/results.json")


if __name__ == "__main__":
    main()
