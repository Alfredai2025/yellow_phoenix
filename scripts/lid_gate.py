#!/usr/bin/env python3
"""Lid gate — the single source of truth for lid state across Yellow.

Same ioreg pattern proven in auto_feed.py / self_question.py.
SAFETY RULE: on sensor failure, assume CLOSED (fail safe) — a dead
sensor must never let heavy work run unattended.
"""
import subprocess


def lid_closed() -> bool:
    """True if the lid is closed (or the sensor fails — fail safe)."""
    try:
        r = subprocess.run(["ioreg", "-r", "-k", "AppleClamshellState"],
                           capture_output=True, text=True, timeout=5)
        return "AppleClamshellState = Yes" in r.stdout
    except Exception:
        return True  # fail safe: sensor failure = treat as closed
