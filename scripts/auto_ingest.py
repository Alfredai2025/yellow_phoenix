#!/usr/bin/env python3
"""Auto-ingestion daemon — runs every 6 hours to pull new papers."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time
import json
from pathlib import Path
from datetime import datetime

LOG = Path("logs/auto_ingest.log")
LOG.parent.mkdir(exist_ok=True)

BASE = Path(__file__).resolve().parent.parent

def log(msg):
    line = f"{datetime.now().isoformat()}  {msg}"
    print(line)
    with open(LOG, "a") as f:
        f.write(line + "\n")

def main():
    log("Starting auto-ingestion cycle")

    # Disk gate: never endanger the device for a harvest.
    # Fixed 15GB floor — macOS degrades badly under ~10GB free.
    import shutil
    FLOOR_GB = 15
    du = shutil.disk_usage(str(BASE))
    free_gb = du.free / (1024 ** 3)
    log(f"Disk check: {free_gb:.1f} GB free / {du.total / (1024 ** 3):.1f} GB total "
        f"(floor {FLOOR_GB} GB)")
    if free_gb < FLOOR_GB:
        log(f"ABORT: {free_gb:.1f} GB free is below the {FLOOR_GB} GB floor — "
            f"harvest cancelled to protect the device")
        return

    # EuropePMC harvester (PubMed-family metadata; writes directly to the
    # heart DB). CLI script — invoked with a bounded per-meal target.
    try:
        import subprocess
        r = subprocess.run(
            [sys.executable, str(BASE / "scripts" / "harvest_europepmc.py"),
             "--target", "1000", "--workers", "2"],
            capture_output=True, text=True, timeout=7200, cwd=str(BASE),
        )
        tail = (r.stdout or "").strip().splitlines()[-3:]
        log(f"EuropePMC harvest rc={r.returncode}: {' | '.join(tail)}")
        if r.returncode != 0:
            log(f"EuropePMC stderr tail: {(r.stderr or '')[-300:]}")
    except Exception as e:
        log(f"EuropePMC harvest FAILED: {e}")

    # Quarantine gate: REAL, and it lives INSIDE harvest_europepmc.py
    # (rows are filtered BEFORE insert — filtering here would be too late).
    # The harvester logs "quarantined N excluded" in its done line.

    du2 = shutil.disk_usage(str(BASE))
    log(f"Disk after: {du2.free / (1024 ** 3):.1f} GB free / "
        f"{du2.used / (1024 ** 3):.1f} GB used / {du2.total / (1024 ** 3):.1f} GB total")
    log("Cycle complete")

if __name__ == "__main__":
    main()
