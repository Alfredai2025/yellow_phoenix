#!/usr/bin/env python3
"""Self-questioning meal — the bird asks itself questions, gated.

Runs seed_query_log.py (500 perturbed-title queries through
YPEngine.search → inner diary) behind the standing gates:
  1. LID GATE: abort if the lid is closed (thermal protection)
  2. DISK GATE: abort if free space < 15GB
Logs honestly to logs/self_question.log. Never crashes the bird.
"""
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
LOG = BASE / "logs" / "self_question.log"
DISK_FLOOR_GB = 15


def log(msg):
    line = f"{datetime.now().isoformat()}  {msg}"
    print(line)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def lid_closed() -> bool:
    try:
        r = subprocess.run(["ioreg", "-r", "-k", "AppleClamshellState"],
                           capture_output=True, text=True, timeout=5)
        return "AppleClamshellState = Yes" in r.stdout
    except Exception:
        return False  # sensor failure = assume open, don't block


def main():
    log("Self-questioning cycle start")

    if lid_closed():
        log("LID CLOSED — thermal gate, cycle skipped")
        return

    import shutil
    du = shutil.disk_usage(str(BASE))
    free_gb = du.free / (1024 ** 3)
    log(f"Disk check: {free_gb:.1f} GB free / {du.total / (1024 ** 3):.1f} GB total "
        f"(floor {DISK_FLOOR_GB} GB)")
    if free_gb < DISK_FLOOR_GB:
        log(f"ABORT: {free_gb:.1f} GB free below {DISK_FLOOR_GB} GB floor")
        return

    t0 = time.time()
    r = subprocess.run(
        [sys.executable, str(BASE / "scripts" / "seed_query_log.py")],
        capture_output=True, text=True, timeout=3600, cwd=str(BASE),
    )
    tail = (r.stdout or "").strip().splitlines()[-3:]
    log(f"seed_query_log rc={r.returncode} ({time.time()-t0:.0f}s): {' | '.join(tail)}")
    if r.returncode != 0:
        log(f"stderr tail: {(r.stderr or '')[-300:]}")

    log("Self-questioning cycle complete")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stderr)
        log("SOFT_UNKNOWN: self-question data source missing or empty?")
        sys.exit(0)
