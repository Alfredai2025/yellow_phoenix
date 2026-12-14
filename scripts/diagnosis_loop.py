#!/usr/bin/env python3
"""Continuous self-diagnosis watcher (fluid-2, 2026-12-03).

User word 2026-12-03: "yellow should be fluid and not scheduled — scheduled
is scaffolding." The mirror (scripts/self_diagnosis.py) no longer waits for
its 6h timer — it regenerates on CHANGE:

  TRIGGERS (checked each <=15s breath):
    - failed-units SET (systemctl --failed yp-*) changed -> regenerate NOW
      (a new organ failure is the sharpest signal; bypasses the min-gap);
    - soak-state file (chronic sensor scores) changed -> regenerate NOW;
    - data/self_diagnosis.json missing -> regenerate NOW;
    - actions-ledger max-rowid moved -> regenerate, paced by
      YP_DIAG_MIN_GAP_S (default 300s) so a busy ledger refreshes the
      mirror every few minutes, not every breath (self_diagnosis.py itself
      writes only on real content change, so quiet storms cost nothing);
    - last regeneration older than YP_DIAG_STALE_S (default 6h) -> regen
      (the old cadence survives as the floor).
  PACE: a regeneration -> fast gap YP_DIAG_FAST_GAP_S (default 50s);
    nothing owed -> backoff 60/120/300 -> YP_DIAG_IDLE_MAX_S (default 900).
  GUARDS (every beat): wrap2 scoring window OPEN (wrap2-orch armed AND
    yp-autopoiesis stopped — fluid-4 refinement; the build phase runs
    normally) -> idle; probe failure fails closed; load1 >
    YP_FLUID_LOAD_CAP (default 10) -> idle. STOP file /root/yellow_phoenix/STOP_FLUID parks the loop (work stops; the process waits and resumes when it clears — Restart=always would flap on exit).

Regeneration runs self_diagnosis.py as a subprocess (isolated; the 1.6s
aggregation never blocks the watch). The 6h yp-diagnosis.timer stays
enabled as backstop.
"""
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DB = REPO_ROOT / "data" / "yp_autonomic.db"
OUT = REPO_ROOT / "data" / "self_diagnosis.json"
SOAK = REPO_ROOT / "data" / "enterprise_soak_state.json"
STOP = REPO_ROOT / "STOP_FLUID"

FAST_GAP = int(os.environ.get("YP_DIAG_FAST_GAP_S", "50"))
IDLE_MAX = int(os.environ.get("YP_DIAG_IDLE_MAX_S", "900"))
MIN_GAP = int(os.environ.get("YP_DIAG_MIN_GAP_S", "300"))
STALE_S = int(os.environ.get("YP_DIAG_STALE_S", str(6 * 3600)))
LOAD_CAP = float(os.environ.get("YP_FLUID_LOAD_CAP", "10"))
GUARD_RECHECK = int(os.environ.get("YP_DIAG_GUARD_RECHECK_S", "300"))
BREATH = 15


def say(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] diagnosis-loop: {msg}", flush=True)


# ---------------- cheap signals ----------------

def _sig(path):
    try:
        s = os.stat(path)
        return [int(s.st_mtime), s.st_size]
    except Exception:
        return None


def _camp_health_sig():
    """Health-relevant campaign fields ONLY (never last_heartbeat — that updates every 15s)."""
    try:
        import json as _json
        st = _json.loads((REPO_ROOT / "data" / "research_campaign" / "state.json").read_text())
        return (bool(st.get("breaker_tripped")), int(st.get("consecutive_infra_errors") or 0),
                int(st.get("deadman_wakes") or 0), str(st.get("status", "")).split(":", 1)[0])
    except Exception:
        return None


def _failed_units():
    """Set of failed yp-* unit names, or None when the probe fails (a failed
    probe must never look like a set change)."""
    try:
        out = subprocess.run(["systemctl", "list-units", "--failed",
                              "--no-legend", "--no-pager", "yp-*", "camp-*"],
                             capture_output=True, text=True, timeout=10).stdout
        return {l.replace("●", " ").split()[0]
                for l in out.splitlines()
                if l.strip() and l.replace("●", " ").split()[0].startswith(("yp-", "camp-"))}
    except Exception:
        return None


def _actions_rowid():
    try:
        con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
        n = con.execute("SELECT MAX(rowid) FROM actions").fetchone()[0]
        con.close()
        return n or 0
    except Exception:
        return None


def _load1():
    try:
        return os.getloadavg()[0]
    except Exception:
        return 0.0


def _scoring_window_active():
    """wrap2* scoring-window guard (fluid-4, 2026-12-03 refinement): the
    window is OPEN only when the orchestrator is armed AND the organism is
    stopped — wrap2-orch stops the yp services when scoring truly begins.
    Orch active + yp-autopoiesis active = build phase -> loops run normally
    (the load1 cap stays as the contention guard). Probe failure fails
    CLOSED (idle): quiet is the safe side when we cannot tell."""
    try:
        r = subprocess.run(["systemctl", "is-active", "wrap2-orch"],
                           capture_output=True, text=True, timeout=10)
        if (r.stdout or "").strip() not in ("active", "activating", "reloading"):
            return False
        r2 = subprocess.run(["systemctl", "is-active", "yp-autopoiesis"],
                            capture_output=True, text=True, timeout=10)
        return (r2.stdout or "").strip() not in ("active", "activating")
    except Exception:
        return True


def _guard_reason():
    if _scoring_window_active():
        return "wrap2 scoring window OPEN (orch armed + organism stopped)"
    load = _load1()
    if load > LOAD_CAP:
        return f"load1={load:.1f} > cap {LOAD_CAP}"
    return None


# ---------------- triggers + regeneration ----------------

def _regen(st, why):
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable,
                            str(REPO_ROOT / "scripts" / "self_diagnosis.py")],
                           capture_output=True, text=True, timeout=180,
                           cwd=str(REPO_ROOT))
        tail = (r.stdout or "").strip().splitlines()
        say(f"regen rc={r.returncode} dur={time.time() - t0:.1f}s why={why}"
            + (f" | {tail[0][:100]}" if tail else ""))
        if r.returncode != 0:
            say(f"stderr tail: {(r.stderr or '')[-200:]}")
    except Exception as e:
        say(f"=== REGEN ERROR (loud, loop survives): {e} ===")
    st["last_regen"] = time.time()
    st["regen_rowid"] = _actions_rowid()


def one_beat(st):
    """Check triggers; regenerate when owed. Returns True if a regen ran."""
    now = time.time()
    triggers = []

    failed = _failed_units()
    if failed is not None:
        prev = st.get("last_failed")
        if prev is not None and failed != prev:
            triggers.append("failed-units:" +
                            ",".join(sorted(failed ^ prev))[:60])
        st["last_failed"] = failed

    soak = _sig(SOAK)
    if soak != st.get("last_soak"):
        if st.get("last_soak") is not None:
            triggers.append("soak-changed")
        st["last_soak"] = soak

    camp = _camp_health_sig()
    if camp != st.get("last_camp"):
        if st.get("last_camp") is not None:
            triggers.append(f"camp-health:{camp}")
        st["last_camp"] = camp

    if not OUT.exists():
        triggers.append("mirror-missing")

    rowid = _actions_rowid()
    if (rowid is not None and st.get("regen_rowid") is not None
            and rowid != st["regen_rowid"]
            and now - st.get("last_regen", 0) >= MIN_GAP):
        triggers.append(f"ledger:{st['regen_rowid']}->{rowid}")

    if now - st.get("last_regen", 0) >= STALE_S:
        triggers.append("stale")

    if not triggers:
        return False
    _regen(st, "+".join(triggers))
    return True


def decide_pace(st, regenerated):
    if regenerated:
        st["idle_streak"] = 0
        return "fast", FAST_GAP, "mirror refreshed"
    streak = int(st.get("idle_streak", 0))
    ladder = [60, 120, 300, IDLE_MAX]
    delay = ladder[min(streak, len(ladder) - 1)]
    st["idle_streak"] = streak + 1
    return "idle", delay, f"backoff-step={streak + 1} reason=quiet"


def _interruptible_sleep(delay, st, full=True):
    """Sleep in <=15s breaths. Always wakes on STOP or a wrap2-orch flip;
    with full=True also on a failed-set flip, a soak change, or ledger
    movement ONCE the min-gap allows a regen (the ledger moves every few
    seconds on a live organism — waking on every row would be a treadmill,
    so row movement only interrupts when it can actually trigger work).
    Guard sleeps pass full=False: only STOP/wrap2 matter there."""
    deadline = time.time() + delay
    while True:
        remaining = deadline - time.time()
        if remaining <= 0:
            return "elapsed"
        if os.path.exists(STOP):
            return "stop"
        if _scoring_window_active() != st.get("last_window"):
            return "event"
        if full:
            failed = _failed_units()
            if failed is not None and failed != st.get("last_failed"):
                return "event"
            if _sig(SOAK) != st.get("last_soak"):
                return "event"
            if _camp_health_sig() != st.get("last_camp"):
                return "event"
            if (_actions_rowid() != st.get("regen_rowid")
                    and time.time() - st.get("last_regen", 0) >= MIN_GAP):
                return "event"
        time.sleep(min(BREATH, remaining))


def main():
    st = {"idle_streak": 0, "last_regen": 0.0, "regen_rowid": _actions_rowid(),
          "last_failed": _failed_units(), "last_soak": _sig(SOAK),
          "last_camp": _camp_health_sig(),
          "last_window": _scoring_window_active()}
    if "--probe" in sys.argv:
        print(f"probe: failed_units={sorted(st['last_failed'] or [])} "
              f"rowid={st['regen_rowid']} mirror_exists={OUT.exists()} "
              f"window_open={st['last_window']} load1={_load1():.2f} "
              f"guard={_guard_reason()!r} stop={os.path.exists(STOP)}")
        return
    say(f"=== DIAGNOSIS LOOP ARMED (fluid-2) — regen on change, ledger min-gap "
        f"{MIN_GAP}s, stale floor {STALE_S}s, idle backoff 60s→{IDLE_MAX}s, "
        f"wrap2-guard on, stop file {STOP} ===")
    while True:
        if os.path.exists(STOP):
            say("STOP_FLUID present — parked (no work until it clears)")
            while os.path.exists(STOP):
                time.sleep(15)
            say("STOP_FLUID cleared — resuming")
            st["idle_streak"] = 0
            continue
        guard = _guard_reason()
        if guard:
            st["idle_streak"] = 0
            say(f"pace=guarded next={GUARD_RECHECK}s reason={guard}")
            st["last_window"] = _scoring_window_active()
            if _interruptible_sleep(GUARD_RECHECK, st, full=False) == "event":
                say("pace=wake — state changed during guard sleep")
            continue
        regenerated = one_beat(st)
        st["last_window"] = _scoring_window_active()
        pace, delay, why = decide_pace(st, regenerated)
        say(f"pace={pace} next={int(delay)}s {why}")
        if _interruptible_sleep(delay, st) == "event":
            say("pace=wake — event during sleep, re-checking now")


if __name__ == "__main__":
    main()
