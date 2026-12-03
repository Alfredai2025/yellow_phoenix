#!/usr/bin/env python3
"""Continuous growth loop (fluid-1, 2026-12-03).

User word 2026-12-03: "yellow should be fluid and not scheduled — scheduled
is scaffolding. When problems arrive yellow deals with them; yellow
continuously evolves."

The yp-growth.timer 20-min batch becomes a work-driven loop with the brain's
cal-8 adaptive pattern (scripts/thought_loop.py — same pace semantics):

  FAST LANE: pending distinct ideas in the drawer (level-triggered) -> run a
    full growth cycle via growth_cycle.run_cycles — the SAME machinery,
    gates and sandbox promotion path as the timer batch, flock-serialized
    against it — then breathe YP_GROWTH_FAST_GAP_S (default 50s).
  INTELLIGENT IDLE: no pending ideas + no state change -> backoff
    60/120/300s -> YP_GROWTH_IDLE_MAX_S (default 900s).
  EVENT WAKE: every sleep breathes in <=15s polls — STOP file, drawer
    pending-count/mtime change, wrap2-orch state flip cut the sleep short.
  GUARDS (checked every beat, before any cycle):
    - wrap2* scoring window (fluid-4 refinement): idle only while
      wrap2-orch is armed AND yp-autopoiesis is stopped (the orchestrator
      stops the yp services when scoring truly opens); orch active +
      organism active = build phase -> run normally. Probe failure fails
      CLOSED — quiet is safe;
    - load1 > YP_FLUID_LOAD_CAP (default 10) -> idle;
    - yp-growth.service (the timer fallback batch) mid-run -> skip the beat
      (growth_cycle's flock is the hard mutex; this is the soft check).
  LLM BUDGET: unchanged — growth_cycle's own YP_GROWTH_LLM_SHARE guard
    paces LLM variant design inside every cycle; this loop adds no spend
    path of its own.

STOP file: /root/yellow_phoenix/STOP_FLUID parks the loop at the next
breath; the process waits and resumes when it clears (shared with the diagnosis/study loops).

The yp-growth.timer stays ENABLED as fallback while the loop proves itself;
disabling it is the user's word only.
"""
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import growth_cycle  # noqa: E402  — run_cycles/pick_proposals: the gated machinery

DB = REPO_ROOT / "data" / "mutation_proposals.db"
STOP = REPO_ROOT / "STOP_FLUID"

FAST_GAP = int(os.environ.get("YP_GROWTH_FAST_GAP_S", "50"))
IDLE_MAX = int(os.environ.get("YP_GROWTH_IDLE_MAX_S", "900"))
LOAD_CAP = float(os.environ.get("YP_FLUID_LOAD_CAP", "10"))
GUARD_RECHECK = int(os.environ.get("YP_GROWTH_GUARD_RECHECK_S", "300"))
BREATH = 15  # event-poll cadence inside any sleep


def say(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] growth-loop: {msg}", flush=True)


# ---------------- cheap signals (each breath) ----------------

def _sig(path):
    try:
        s = os.stat(path)
        return [int(s.st_mtime), s.st_size]
    except Exception:
        return None


def _drawer_sig():
    """Drawer file + WAL mtime — a write anywhere shows up here."""
    return [_sig(DB), _sig(str(DB) + "-wal")]


def _drawer_distinct():
    try:
        con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
        n = con.execute("SELECT COUNT(*) FROM (SELECT 1 FROM proposals "
                        "WHERE status='pending' GROUP BY target, description)"
                        ).fetchone()[0]
        con.close()
        return n
    except Exception:
        return 0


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


def _timer_batch_active():
    """The fallback timer's oneshot mid-run? (Soft check; flock is the hard one.)"""
    try:
        r = subprocess.run(["systemctl", "is-active", "yp-growth.service"],
                           capture_output=True, text=True, timeout=10)
        return (r.stdout or "").strip() in ("active", "activating")
    except Exception:
        return False


def _guard_reason():
    if _scoring_window_active():
        return "wrap2 scoring window OPEN (orch armed + organism stopped)"
    load = _load1()
    if load > LOAD_CAP:
        return f"load1={load:.1f} > cap {LOAD_CAP}"
    if _timer_batch_active():
        return "yp-growth.service batch in flight (timer fallback)"
    return None


# ---------------- pace decision ----------------

def _refresh_sigs(st):
    st["last_drawer_sig"] = _drawer_sig()
    st["last_distinct"] = _drawer_distinct()
    st["last_window"] = _scoring_window_active()


def decide_pace(st, ran_cycle):
    """One pace decision per beat. Returns (pace, delay_s, why)."""
    if ran_cycle:
        st["idle_streak"] = 0
        return "fast", FAST_GAP, f"agenda=drawer:{st.get('last_distinct')}"
    streak = int(st.get("idle_streak", 0))
    ladder = [60, 120, 300, IDLE_MAX]
    delay = ladder[min(streak, len(ladder) - 1)]
    st["idle_streak"] = streak + 1
    return "idle", delay, f"backoff-step={streak + 1} reason=quiet"


def _interruptible_sleep(delay, st):
    """Sleep in <=15s breaths; STOP, drawer movement, or a wrap2-orch state
    flip cuts the sleep short."""
    deadline = time.time() + delay
    while True:
        remaining = deadline - time.time()
        if remaining <= 0:
            return "elapsed"
        if os.path.exists(STOP):
            return "stop"
        if (_drawer_sig() != st.get("last_drawer_sig")
                or _drawer_distinct() != st.get("last_distinct")
                or _scoring_window_active() != st.get("last_window")):
            return "event"
        time.sleep(min(BREATH, remaining))


# ---------------- one beat ----------------

def one_beat(st):
    """Guards -> work check -> maybe one growth cycle. Returns ran_cycle."""
    ideas = growth_cycle.pick_proposals(2)
    if ideas is None:  # drawer DB missing — loud, back off (cycle would fail too)
        say("drawer DB missing — cannot work; idling")
        return False
    if not ideas:
        return False
    t0 = time.time()
    try:
        rc = growth_cycle.run_cycles(ideas, num_variants=3, dry_run=False)
        say(f"cycle rc={rc} dur={time.time() - t0:.0f}s ideas="
            f"{[str(i['id'])[:28] for i in ideas]}")
    except Exception as e:
        say(f"=== CYCLE ERROR (loud, loop survives): {e} ===")
    return True


def main():
    st = {"idle_streak": 0}
    if "--probe" in sys.argv:
        _refresh_sigs(st)
        print(f"probe: distinct_pending={st['last_distinct']} "
              f"window_open={st['last_window']} load1={_load1():.2f} "
              f"timer_batch={_timer_batch_active()} "
              f"guard={_guard_reason()!r} stop={os.path.exists(STOP)}")
        return
    say(f"=== GROWTH LOOP ARMED (fluid-1) — fast gap {FAST_GAP}s, idle backoff "
        f"60s→{IDLE_MAX}s, load cap {LOAD_CAP}, wrap2-guard on, stop file {STOP} ===")
    _refresh_sigs(st)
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
            st["idle_streak"] = 0  # guarded is not backoff — recheck on a fixed cadence
            say(f"pace=guarded next={GUARD_RECHECK}s reason={guard}")
            _refresh_sigs(st)
            if _interruptible_sleep(GUARD_RECHECK, st) == "event":
                say("pace=wake — state changed during guard sleep")
            continue
        ran = one_beat(st)
        _refresh_sigs(st)
        pace, delay, why = decide_pace(st, ran)
        say(f"pace={pace} next={int(delay)}s {why}")
        if _interruptible_sleep(delay, st) == "event":
            say("pace=wake — event during sleep, re-checking work now")


if __name__ == "__main__":
    main()
