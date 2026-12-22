#!/usr/bin/env python3
"""Continuous study loop (fluid-3, 2026-12-03).

User word 2026-12-03: "yellow should be fluid and not scheduled — scheduled
is scaffolding." selfq / learnings / experiments stop waiting for their
clocks and run when there is DEBT. One lightweight loop drives them; the
organs' entrypoints are untouched — the loop starts their EXISTING systemd
services (so the units' own CPUQuota/MemoryMax/Nice still apply, a start on
an already-active oneshot is a no-op, and the 30-min/30-min/hourly timers
stay enabled as backstops — whoever starts an organ, the debt clock resets).

Debt signals (checked each beat):
  experiments: pending rows in data/experiment_queue.jsonl (LEVEL — the
    queue drains; fast lane until empty). Re-arm YP_STUDY_EXP_GAP_S
    (default 60s) between batches.
  learnings:   actions-ledger grew since the last distill (new experience
    to distill; the distiller is idempotent). Re-arm
    YP_STUDY_LEARN_GAP_S (default 120s).
  selfq:       actions-ledger grew by >= YP_STUDY_SELFQ_MIN_NEW rows
    (default 200 — roughly the experience volume of one old 30-min meal)
    AND the last meal started >= YP_STUDY_SELFQ_GAP_S ago (default 1500s;
    a meal itself runs ~35min). On a quiet box meals are skipped — nothing
    new to ask about.
  curiosity_goals.jsonl sig change = EVENT WAKE (re-check debts now).

Pace: any organ started -> fast gap YP_STUDY_FAST_GAP_S (default 50s);
nothing owed -> backoff 60/120/300 -> YP_STUDY_IDLE_MAX_S (default 900).
Budget pacing from llm_consult's own ledger (the organs' LLM ceilings stay
the hard stop; this only paces): >=60% of the day cap -> steady (>=180s);
>=85% -> slow (idle-max); at cap -> idle until the UTC reset.
Guards (every beat): wrap2 scoring window OPEN (wrap2-orch armed AND
yp-autopoiesis stopped — fluid-4 refinement; the build phase runs normally)
-> idle (quiet box for scoring; probe failure fails closed); load1 >
YP_FLUID_LOAD_CAP (default 10) -> idle; no NEW starts while guarded (runs already in flight finish — the
wrap2 orchestrator's own heavy-job wait handles the window). STOP file
/root/yellow_phoenix/STOP_FLUID parks the loop (work stops; the process waits and resumes when it clears — Restart=always would flap on exit).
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
EXP_QUEUE = REPO_ROOT / "data" / "experiment_queue.jsonl"
GOALS = REPO_ROOT / "data" / "curiosity_goals.jsonl"
STOP = REPO_ROOT / "STOP_FLUID"

FAST_GAP = int(os.environ.get("YP_STUDY_FAST_GAP_S", "50"))
IDLE_MAX = int(os.environ.get("YP_STUDY_IDLE_MAX_S", "900"))
EXP_GAP = int(os.environ.get("YP_STUDY_EXP_GAP_S", "60"))
LEARN_GAP = int(os.environ.get("YP_STUDY_LEARN_GAP_S", "120"))
SELF_Q_GAP = int(os.environ.get("YP_STUDY_SELFQ_GAP_S", "1500"))
SELF_Q_MIN_NEW = int(os.environ.get("YP_STUDY_SELFQ_MIN_NEW", "200"))
LOAD_CAP = float(os.environ.get("YP_FLUID_LOAD_CAP", "10"))
GUARD_RECHECK = int(os.environ.get("YP_STUDY_GUARD_RECHECK_S", "300"))
BREATH = 15

ORGANS = {  # name -> systemd unit (the EXISTING entrypoints, unchanged)
    "experiments": "yp-experiments.service",
    "learnings": "yp-learnings.service",
    "selfq": "yp-selfq.service",
    "rival_study": "yp-rival-study.service",
    "campaign": "yp-research-campaign.service",
}
RIVAL_STATE = REPO_ROOT / "data" / "rival_study" / "state.json"
RIVAL_GAP = int(os.environ.get("YP_STUDY_RIVAL_GAP_S", "120"))
CAMP_STATE = REPO_ROOT / "data" / "research_campaign" / "state.json"
CAMP_GAP = int(os.environ.get("YP_STUDY_CAMP_GAP_S", "1200"))


def _rival_due():
    """Active engine_speed / rival-study goal in curiosity_goals.jsonl not yet completed."""
    try:
        if RIVAL_STATE.exists() and json.loads(RIVAL_STATE.read_text()).get("goal26_completed"):
            return False
        if not GOALS.exists():
            return False
        for line in GOALS.read_text().splitlines():
            if not line.strip():
                continue
            try:
                g = json.loads(line)
            except Exception:
                continue
            if (g.get("domain") in ("engine_speed", "rival_study")
                    and g.get("status") in ("active", "proposed", "pending")):
                return True
    except Exception:
        return False
    return False


def _campaign_due():
    """Goal #26 finished + untested allowlisted rival cards remain + campaign budget available."""
    try:
        if STOP.exists() or (REPO_ROOT / "MASTER_OFF").exists():
            return False
        if not (RIVAL_STATE.exists() and json.loads(RIVAL_STATE.read_text()).get("goal26_completed")):
            return False
        if not (REPO_ROOT / "scripts" / "research_campaign.py").exists():
            return False
        import fcntl
        lock_p = REPO_ROOT / "data" / "research_campaign" / ".campaign.lock"
        if lock_p.exists():
            fd = os.open(str(lock_p), os.O_RDWR)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fd, fcntl.LOCK_UN)
            except BlockingIOError:
                return False  # detached campaign worker is mid-batch
            finally:
                os.close(fd)
        sys.path.insert(0, str(REPO_ROOT))
        from scripts import research_campaign as rc
        st = rc.load_state()
        if rc.breaker_cooling(st):
            return False
        if float(st.get("next_batch_after", 0)) > time.time():
            return False
        ok, _ = rc.budget_ok(st)
        if not ok:
            return False
        return bool(rc.load_candidates(rc.load_ledger()))
    except Exception:
        return False


def say(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] study-loop: {msg}", flush=True)


# ---------------- cheap signals ----------------

def _sig(path):
    try:
        s = os.stat(path)
        return [int(s.st_mtime), s.st_size]
    except Exception:
        return None


def _exp_pending():
    try:
        n = 0
        with open(EXP_QUEUE, "r", encoding="utf-8") as f:
            for line in f:
                if '"status": "pending"' in line:
                    n += 1
        return n
    except FileNotFoundError:
        return 0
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


def _svc_active(unit):
    try:
        r = subprocess.run(["systemctl", "is-active", unit],
                           capture_output=True, text=True, timeout=10)
        return (r.stdout or "").strip() in ("active", "activating")
    except Exception:
        return False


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


def _budget_frac():
    """Day spend vs cap from llm_consult's ledger — paces only; the organs'
    own ceilings stay the hard stop."""
    try:
        sys.path.insert(0, str(REPO_ROOT))
        from yp_autonomic import llm_consult as lc
        return lc._day_tokens() / max(1, lc.DAILY_TOKEN_CAP)
    except Exception:
        return 0.0


def _guard_reason():
    if _scoring_window_active():
        return "wrap2 scoring window OPEN (orch armed + organism stopped)"
    load = _load1()
    if load > LOAD_CAP:
        return f"load1={load:.1f} > cap {LOAD_CAP}"
    return None


# ---------------- debt + beat ----------------

def _debts(st, now):
    """[(organ, why)] owed right now. Organs already running (started by
    anyone — timer backstop included) reset their debt clock instead."""
    out = []
    rowid = _actions_rowid()

    if _svc_active(ORGANS["experiments"]):
        st["exp_last_start"] = now
    else:
        pend = _exp_pending()
        if pend and now - st.get("exp_last_start", 0) >= EXP_GAP:
            out.append(("experiments", f"queue:{pend}"))

    if _svc_active(ORGANS["learnings"]):
        st["learn_last_start"] = now
        if rowid is not None:
            st["learn_rowid"] = rowid
    elif (rowid is not None and st.get("learn_rowid") is not None
          and rowid != st["learn_rowid"]
          and now - st.get("learn_last_start", 0) >= LEARN_GAP):
        out.append(("learnings", f"ledger:{st['learn_rowid']}->{rowid}"))

    if _svc_active(ORGANS["selfq"]):
        st["selfq_last_start"] = now
        if rowid is not None:
            st["selfq_rowid"] = rowid
    elif (rowid is not None and st.get("selfq_rowid") is not None
          and rowid - st["selfq_rowid"] >= SELF_Q_MIN_NEW
          and now - st.get("selfq_last_start", 0) >= SELF_Q_GAP):
        out.append(("selfq", f"experience+{rowid - st['selfq_rowid']}"))

    if _svc_active(ORGANS["rival_study"]):
        st["rival_last_start"] = now
    elif _rival_due() and now - st.get("rival_last_start", 0) >= RIVAL_GAP:
        out.append(("rival_study", "engine_speed"))

    if _svc_active(ORGANS["campaign"]):
        st["camp_last_start"] = now
    elif now - st.get("camp_last_start", 0) >= CAMP_GAP and _campaign_due():
        out.append(("campaign", "rival_pool+budget_ok"))

    return out, rowid


# debt-clock state keys are short prefixes (exp_/learn_/selfq_/rival_/camp_), matching _debts
_PREFIX = {"experiments": "exp", "learnings": "learn", "selfq": "selfq", "rival_study": "rival",
           "campaign": "camp"}


def _entry_domain(e):
    try:
        for p in (str(REPO_ROOT / "data"), str(REPO_ROOT / "scripts")):
            if p not in sys.path:
                sys.path.insert(0, p)
        from harvest_targets import extract_terms, map_to_domain
        terms = extract_terms(e.get("query", ""))
        return map_to_domain(terms) if terms else e.get("domain")
    except Exception:
        return e.get("domain")


def close_curiosity_goals(goals_path=GOALS, diary_path=None, now=None):
    """Wave 3B: exit conditions — completed on metric recovery, rejected after 3 failed
    attempts, expired after 7d. Pinned/user goals are never auto-closed."""
    now = time.time() if now is None else now
    if not goals_path.exists():
        return []
    diary_path = diary_path or (REPO_ROOT / "data" / "reading_room" / "query_diary.jsonl")
    recent = []
    try:
        if diary_path.exists():
            for l in diary_path.read_text(encoding="utf-8", errors="replace").splitlines()[-200:]:
                try:
                    recent.append(json.loads(l))
                except Exception:
                    pass
    except Exception:
        pass
    rows, changed, closed = [], False, []
    for line in goals_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            g = json.loads(line)
        except Exception:
            continue
        st = g.get("status", "proposed")
        if st in ("proposed", "active", "pending") and not (g.get("source") == "user" or g.get("pinned") is True):
            new_st, reason = None, None
            if int(g.get("attempts", 0) or 0) >= 3:
                new_st, reason = "rejected", "3 failed study attempts"
            else:
                dom = g.get("domain")
                confs = sorted(float(e["confidence"]) for e in recent
                               if e.get("confidence") is not None and dom and _entry_domain(e) == dom)
                if len(confs) >= 5:
                    med = confs[len(confs) // 2]
                    if med >= float(g.get("threshold", 0.5)):
                        new_st = "completed"
                        reason = f"metric recovered: median confidence {med:.3f} >= {g.get('threshold', 0.5)}"
                if new_st is None:
                    try:
                        from datetime import datetime
                        age = now - datetime.fromisoformat(str(g.get("created_at", "")).replace("Z", "+00:00")).timestamp()
                        if age > 7 * 86400:
                            new_st, reason = "expired", "7d TTL exceeded"
                    except Exception:
                        pass
            if new_st:
                g["status"] = new_st
                g["closed_at"] = now
                g["close_reason"] = reason
                changed = True
                closed.append(f"{g.get('domain', '?')}->{new_st}")
        rows.append(g)
    if changed:
        tmp = goals_path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        os.replace(tmp, goals_path)
        say(f"curiosity goals closed: {', '.join(closed)}")
    return closed


def one_beat(st):
    now = time.time()
    if now - st.get("last_goal_close_ts", 0) >= 300:
        st["last_goal_close_ts"] = now
        try:
            close_curiosity_goals(now=now)
        except Exception as e:
            say(f"goal closer warning: {e}")
    if now - st.get("last_guardian_ts", 0) >= 3600:
        st["last_guardian_ts"] = now
        try:
            if str(REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(REPO_ROOT))
            from yp_autonomic.replication.guardian import Guardian
            Guardian(yp_root=str(REPO_ROOT)).apply_safe_remediation()
        except Exception as e:
            say(f"guardian housekeeping warning: {e}")
    debts, rowid = _debts(st, now)
    started = []
    for organ, why in debts:
        unit = ORGANS[organ]
        try:
            cmd = (["systemctl", "start", unit] if organ not in ("rival_study", "campaign")
                   else ["systemctl", "start", "--no-block", unit])
            r = subprocess.run(cmd,
                               capture_output=True, text=True, timeout=30)
            if r.returncode == 0:
                started.append(f"{organ}({why})")
                p = _PREFIX[organ]
                st[f"{p}_last_start"] = now
                if rowid is not None and organ in ("learnings", "selfq"):
                    st[f"{p}_rowid"] = rowid
            else:
                say(f"START FAILED {unit}: {(r.stderr or '').strip()[:120]}")
        except Exception as e:
            say(f"=== START ERROR {unit} (loud, loop survives): {e} ===")
    if started:
        say(f"started: {', '.join(started)}")
    return started


def decide_pace(st, started):
    frac = _budget_frac()
    b = f"budget={frac * 100:.0f}%"
    if frac >= 1.0:
        st["idle_streak"] = 0
        return "capped", IDLE_MAX, f"{b} ceiling — idle until UTC day reset"
    if started:
        st["idle_streak"] = 0
        agenda = "+".join(s.split("(")[0] for s in started)
        if frac >= 0.85:
            return "slow", min(900, IDLE_MAX), f"agenda={agenda} {b} (tight)"
        if frac >= 0.60:
            return "steady", max(FAST_GAP * 4, 180), f"agenda={agenda} {b} (watch)"
        return "fast", FAST_GAP, f"agenda={agenda} {b}"
    streak = int(st.get("idle_streak", 0))
    ladder = [60, 120, 300, IDLE_MAX]
    delay = ladder[min(streak, len(ladder) - 1)]
    st["idle_streak"] = streak + 1
    return "idle", delay, f"backoff-step={streak + 1} {b} reason=quiet"


def _debt_due(st):
    """Masked wake check: would any debt fire right now? (Used to decide if
    ledger movement during a sleep is worth waking for.)"""
    now = time.time()
    rowid = _actions_rowid()
    if rowid is None:
        return False
    if (st.get("learn_rowid") is not None and rowid != st["learn_rowid"]
            and now - st.get("learn_last_start", 0) >= LEARN_GAP):
        return True
    if (st.get("selfq_rowid") is not None
            and rowid - st["selfq_rowid"] >= SELF_Q_MIN_NEW
            and now - st.get("selfq_last_start", 0) >= SELF_Q_GAP):
        return True
    pend = _exp_pending()
    if pend and now - st.get("exp_last_start", 0) >= EXP_GAP:
        return True
    return False


def _interruptible_sleep(delay, st, full=True):
    """<=15s breaths. Always wakes on STOP or a wrap2 flip; with full=True
    also on experiment-queue/curiosity-goals changes and on ledger movement
    ONCE a debt is actually due (a live ledger moves every few seconds —
    waking per row would be a treadmill). Guard sleeps pass full=False."""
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
            if _sig(GOALS) != st.get("last_cg_sig"):
                return "event"
            if _exp_pending() != st.get("last_exp_pending"):
                return "event"
            if _debt_due(st):
                return "event"
        time.sleep(min(BREATH, remaining))


def _refresh(st):
    st["last_window"] = _scoring_window_active()
    st["last_cg_sig"] = _sig(GOALS)
    st["last_exp_pending"] = _exp_pending()


def main():
    now = time.time()
    st = {"idle_streak": 0,
          "exp_last_start": 0.0,
          "learn_last_start": now, "learn_rowid": _actions_rowid(),
          "selfq_last_start": now, "selfq_rowid": _actions_rowid()}
    _refresh(st)
    if "--probe" in sys.argv:
        debts, _ = _debts(st, now)
        print(f"probe: exp_pending={st['last_exp_pending']} "
              f"debts={[f'{o}:{w}' for o, w in debts]} "
              f"budget={_budget_frac() * 100:.0f}% "
              f"window_open={st['last_window']} load1={_load1():.2f} "
              f"guard={_guard_reason()!r} stop={os.path.exists(STOP)}")
        return
    say(f"=== STUDY LOOP ARMED (fluid-3) — debt-driven selfq/learnings/experiments, "
        f"fast gap {FAST_GAP}s, idle backoff 60s→{IDLE_MAX}s, exp-gap {EXP_GAP}s, "
        f"learn-gap {LEARN_GAP}s, selfq {SELF_Q_MIN_NEW}new/{SELF_Q_GAP}s, "
        f"load cap {LOAD_CAP}, wrap2-guard on, stop file {STOP} ===")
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
            _refresh(st)
            if _interruptible_sleep(GUARD_RECHECK, st, full=False) == "event":
                say("pace=wake — state changed during guard sleep")
            continue
        started = one_beat(st)
        try:
            sys.path.insert(0, "/root/yellow_phoenix/scripts")
            import atlas_tickets
            atlas_tickets.beat()
        except Exception as _e:
            say(f"atlas_tickets beat skipped: {_e}")
        _refresh(st)
        pace, delay, why = decide_pace(st, started)
        say(f"pace={pace} next={int(delay)}s {why}")
        if _interruptible_sleep(delay, st) == "event":
            say("pace=wake — event during sleep, re-checking debts now")


if __name__ == "__main__":
    main()
