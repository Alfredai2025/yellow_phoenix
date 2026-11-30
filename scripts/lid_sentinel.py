#!/usr/bin/env python3
"""Lid sentinel — the belt-and-suspenders for UNGUARDED heavy jobs.

Every run: if lid open → exit 0 immediately. If lid closed → kill any
unguarded heavy build (the safety net if the in-script check ever
hangs mid-encode). Touches nothing else — the wrappers already skip
themselves; the sentinel only covers unguarded jobs.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lid_gate import lid_closed

GUARDED = ["build_index_10m.py"]


def main():
    if not lid_closed():
        return 0  # lid open — nothing to do
    for job in GUARDED:
        subprocess.run(["pkill", "-f", job], capture_output=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
