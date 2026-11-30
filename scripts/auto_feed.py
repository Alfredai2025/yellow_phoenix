#!/usr/bin/env python3
"""Auto-feed meal — runs auto_ingest.py (the heart feed) behind the
standing gates.

Same gate pattern as scripts/self_question.py:
  1. LID GATE: abort if the lid is closed (thermal protection)
  2. DISK GATE: abort if free space < 15GB
Logs honestly to logs/auto_feed.log. Never crashes the bird.
"""
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
LOG = BASE / "logs" / "auto_feed.log"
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
    log("Auto-feed cycle start")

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
        [sys.executable, str(BASE / "scripts" / "auto_ingest.py")],
        capture_output=True, text=True, timeout=7200, cwd=str(BASE),
    )
    tail = (r.stdout or "").strip().splitlines()[-3:]
    log(f"auto_ingest rc={r.returncode} ({time.time()-t0:.0f}s): {' | '.join(tail)}")
    if r.returncode != 0:
        log(f"stderr tail: {(r.stderr or '')[-300:]}")

    log("Auto-feed cycle complete")


if __name__ == "__main__":
    main()
