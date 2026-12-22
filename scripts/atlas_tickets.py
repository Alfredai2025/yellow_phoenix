#!/usr/bin/env python3
"""ATLAS TICKETS loader (2026-12-22, Marc-approved ATLAS_TICKETS_PLAN.md).

One `beat()` per study-loop beat:
- scans data/atlas_tickets/*.json
- launches QUEUED math tickets that have a worker script on ssnodes (transient
  unit f4-ticket-<id>, Nice=19, durable logs) -> state "running"
- engine tickets: NEVER auto-run; they await a quiet window + Marc (sandbox law)
- dependency tickets wait for their depends_on to reach state "measured"
- tickets without a runnable worker are marked "blocked" with an honest reason
Grading verdicts stays a human/agent step; the loader only moves paper.
"""
import json, subprocess, sys, time
from pathlib import Path

REPO = Path("/root/yellow_phoenix")
TDIR = REPO / "data" / "atlas_tickets"
WORKERS = Path("/root/crown_step1/frontier4/scripts/tickets")  # <ticket-id>.py
LOGS = Path("/root/crown_step1/frontier4/logs")
LOCK = TDIR / ".loader.lock"

def _unit_running(uid):
    r = subprocess.run(["systemctl", "is-active", uid], capture_output=True, text=True)
    return r.stdout.strip() == "active"

def beat():
    if LOCK.exists() and time.time() - LOCK.stat().st_mtime < 60:
        return  # another beat is mid-flight
    LOCK.write_text(str(time.time()))
    try:
        for f in sorted(TDIR.glob("*.json")):
            try:
                t = json.loads(f.read_text())
            except Exception as e:
                continue
            st = t.get("state", "queued")
            tid = t.get("id", f.stem)
            if st in ("measured", "blocked", "failed"):
                # blocked/failed tickets stay put until a human resets them
                if st == "blocked":
                    selfcheck = t.get("blocked_reason", "")
                    worker = WORKERS / (tid + ".py")
                    if worker.exists() and "no worker script" in selfcheck:
                        t["state"] = "queued"; t.pop("blocked_reason", None)
                        f.write_text(json.dumps(t, indent=1))
                continue
            if st == "running":
                if not _unit_running("f4-ticket-" + tid):
                    t["state"] = "finished"   # exit grading is a separate step
                    f.write_text(json.dumps(t, indent=1))
                continue
            # queued:
            dep = t.get("depends_on")
            if dep:
                d = TDIR / (dep + ".json")
                if not (d.exists() and json.loads(d.read_text()).get("state") == "measured"):
                    continue  # wait quietly
            if t.get("kind") == "engine":
                t["state"] = "blocked"
                t["blocked_reason"] = "engine ticket: awaits quiet window + Marc (sandbox law); loader never auto-runs engine work"
                f.write_text(json.dumps(t, indent=1))
                continue
            worker = WORKERS / (tid + ".py")
            if not worker.exists():
                t["state"] = "blocked"
                t["blocked_reason"] = ("no worker script on ssnodes at "
                                       f"{worker} (worker field says: {t.get('worker','?')})")
                f.write_text(json.dumps(t, indent=1))
                continue
            LOGS.mkdir(parents=True, exist_ok=True)
            uid = "f4-ticket-" + tid
            subprocess.run(["systemd-run", "--unit=" + uid, "-p", "Nice=19",
                            "--same-dir", "--",
                            "/root/yellow_phoenix/.venv/bin/python", str(worker)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            t["state"] = "running"; t["unit"] = uid
            t["started_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            f.write_text(json.dumps(t, indent=1))
            with open(TDIR / "loader.log", "a") as lg:
                lg.write(f"launched {uid} at {t['started_at']}\n")
    finally:
        LOCK.unlink(missing_ok=True)

if __name__ == "__main__":
    beat()
    print("beat done")
