#!/usr/bin/env python3
"""Watchtower — the Mac status banner. Reports, never acts.

YELLOW bg (normal): heart count + last-feed age + disk free + soak
state + temp — every 20 min when the lid is open.
RED bg (abnormal): what's wrong, in words.

The watchtower NEVER acts, only reports. The bird's existing guardian
and gates keep doing the protecting — this is the lighthouse, not the
lifeboat.

Run with python3.13 (tkinter): /opt/homebrew/bin/python3.13 scripts/watchtower.py
Flags: --alert "message" (immediate red mode) · --test-red (forced red)
"""
import os
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
HEART = BASE / "data" / "phoenix_arxiv_1m.db"
FEED_LOG = BASE / "logs" / "auto_feed.log"
DISK_FLOOR_GB = 15
HOT_CPU_PCT = 90.0


def lid_closed() -> bool:
    try:
        r = subprocess.run(["ioreg", "-r", "-k", "AppleClamshellState"],
                           capture_output=True, text=True, timeout=5)
        return "AppleClamshellState = Yes" in r.stdout
    except Exception:
        return False


def heart_count():
    try:
        db = sqlite3.connect(f"file:{HEART}?mode=ro", uri=True)
        n = db.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
        db.close()
        return n
    except Exception:
        return None


def last_feed_age_min():
    try:
        mtime = FEED_LOG.stat().st_mtime
        return int((time.time() - mtime) / 60)
    except Exception:
        return None


def disk_free_gb():
    import shutil
    return shutil.disk_usage(str(BASE)).free / (1024 ** 3)


def soak_state():
    """Three-state soak check: alive / parked / died (not binary pgrep).
    Reads data/soak_state.json freshness — parked is a normal state."""
    state_file = BASE / "soak_state.json"
    if not state_file.exists():
        return "parked"
    try:
        import json
        s = json.loads(state_file.read_text())
        status = s.get("status", "")
        tick_time = s.get("timestamp", 0)
        age = time.time() - tick_time
        if status == "running" and age < 300:
            return "alive"
        if status == "running" and age >= 300:
            return "died"  # says running but ticks stopped — the real alarm
        return "parked"  # stopped/complete/absent — normal state
    except Exception:
        return "parked"


def cpu_pct():
    r = subprocess.run(["ps", "-A", "-o", "%cpu"],
                       capture_output=True, text=True)
    vals = [float(x) for x in r.stdout.splitlines()[1:] if x.strip()]
    total = sum(vals) if vals else 0.0
    cores = os.cpu_count() or 8
    return total / cores  # 100% = all cores saturated


def health_checks():
    """Returns (ok: bool, lines: list[str])."""
    lines = []
    ok = True
    hc = heart_count()
    if hc is None:
        lines.append("HEART unreadable")
        ok = False
    else:
        lines.append(f"heart {hc:,}")
    age = last_feed_age_min()
    if age is not None:
        lines.append(f"fed {age} min ago" if age < 120 else f"fed {age//60}h ago")
    free = disk_free_gb()
    lines.append(f"disk {free:.0f}GB free")
    if free < DISK_FLOOR_GB:
        lines.append(f"DISK LOW — {free:.0f}GB left")
        ok = False
    state = soak_state()
    if state == "alive":
        lines.append("soak alive")
    elif state == "died":
        lines.append("SOAK DIED — ticks stopped")
        ok = False
    else:
        lines.append("soak parked")
    cpu = cpu_pct()
    if cpu > HOT_CPU_PCT:
        lines.append(f"HOT — cpu {cpu:.0f}%")
        ok = False
    else:
        lines.append(f"cpu {cpu:.0f}%")
    return ok, lines


def show_banner(bg, lines, alert_msg=None):
    import tkinter as tk
    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    w, h = 460, 40 + 22 * (len(lines) + (1 if alert_msg else 0))
    x = (root.winfo_screenwidth() - w) // 2
    y = 60
    root.geometry(f"{w}x{h}+{x}+{y}")
    root.configure(bg=bg)
    frame = tk.Frame(root, bg=bg)
    frame.pack(fill="both", expand=True)
    if alert_msg:
        tk.Label(frame, text=alert_msg, bg=bg, fg="white",
                 font=("Menlo", 14, "bold")).pack(pady=(10, 2))
    for ln in lines:
        tk.Label(frame, text=ln, bg=bg, fg="white",
                 font=("Menlo", 12)).pack(anchor="w", padx=14)
    root.after(8000, root.destroy)
    root.mainloop()


def main():
    if "--alert" in sys.argv:
        i = sys.argv.index("--alert")
        msg = sys.argv[i + 1] if i + 1 < len(sys.argv) else "ALERT"
        if not lid_closed():
            show_banner("#c0392b", [], alert_msg=msg)
        return

    if lid_closed():
        return  # closed lid = skip, no pointless rendering

    if "--test-red" in sys.argv:
        show_banner("#c0392b", ["SOAK DEAD — pid gone (test)",
                                "DISK LOW — 11GB left (test)"],
                    alert_msg="TEST RED")
        return

    ok, lines = health_checks()
    show_banner("#2ecc71" if ok else "#c0392b", lines)


if __name__ == "__main__":
    main()
