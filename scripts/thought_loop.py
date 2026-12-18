#!/usr/bin/env python3
"""thought_loop.py — the organism thinks on its own, continuously (cal-8).

User word 2026-11-30: "wire last loop let yellow think on its own."

cal-8 (2026-12-03, user word: "brain needs to function continuously and was
designed intelligently to run like this") — the fixed interval is replaced by
an adaptive, work-driven scheduler:
  FAST LANE: while open work exists (unprocessed drawer ideas, un-attempted
    self-diagnosis problems/work_orders, changed curiosity goals, changed
    failed-units count, a fresh target-gate rejection to reroute) — think
    back-to-back with a breathing gap (THOUGHT_FAST_GAP_SEC, default 50s).
  INTELLIGENT IDLE: no open work and no state change — exponential backoff
    1m -> 2m -> 5m -> 15m (cap THOUGHT_IDLE_MAX_SEC, default 900, falling
    back to the legacy THOUGHT_INTERVAL_SEC).
  EVENT WAKE: every sleep breathes in <=15s polls (STOP file, diagnosis /
    goals file sigs, failed-units count, drawer pending count) — any change
    wakes the loop straight back into the fast lane.
  BUDGET PACING: pace follows llm_consult's own daily ledger — rich: fast
    lane; >=60% spent: steady (~4x gap); >=85%: slow (idle-max ticks); at
    cap: idle until the UTC day resets. llm_consult's ceilings stay the
    hard stop — never bypassed.
  Runaway brake: THOUGHT_LOOP_MAX_PER_DAY default 200 (STOP file unchanged,
    instant halt). Every cycle logs one pace line so the portal shows the
    brain's rhythm (pace=fast agenda=drawer:3+agenda:2 budget=12%).
  Gates unchanged: pre-court (cal-7) -> sandbox -> post-court -> honest
    fitness (cal-3). Speed lives in thinking, never in gates.

Each cycle:
  1. STOP file check — /root/yellow_phoenix/STOP_THOUGHTS halts the loop instantly.
  2. Pick ONE pending drawer proposal: distinct description, lowest risk, never processed.
  3. The brain designs the fix (llm_consult.consult) — reuses data/brain_designed/<id>.py
     when it already exists (cost discipline; the drawer's ideas repeat).
  4. Local py_compile gate (fast fail, no sandbox spend).
  5. Court.validate() on the INTENT (cal-7 2026-12-03: pre-write review — a
     veto means no write; Rules 1/2/4 apply pre-write).
  6. SelfModificationSandbox.propose() — the EXISTING pipeline, gates untouched:
     syntax sweep → import smoke → change validation → git tag → promote —
     then Court.validate() on the outcome (Rule 3 semantics: auto_rewire
     needs sandbox success).
  7. Log + operator inbox line per thought. Loud banners on failure (P27).

Sidecar by design: the running smoke server's code is NOT modified; promoted changes take
effect on its next natural restart. Drawer DB is read-only to this loop; processed ids live
in data/thought_loop_state.json. Extra brakes: THOUGHT_LOOP_MAX_PER_DAY (default 200);
llm_consult's monthly token ceiling applies inside every brain call.
"""
import difflib
import ast
import hashlib
import json
import os
import py_compile
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from types import SimpleNamespace

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from yp_autonomic.llm_consult import consult          # noqa: E402
from yp_autonomic.sandbox import SelfModificationSandbox  # noqa: E402
from yp_autonomic.cortex.court import Court            # noqa: E402

DB = os.path.join(BASE, "data", "mutation_proposals.db")
STATE = os.path.join(BASE, "data", "thought_loop_state.json")
DESIGNED = os.path.join(BASE, "data", "brain_designed")
INBOX = os.path.join(BASE, "data", "operator_inbox.txt")
LOG = os.path.join(BASE, "logs", "thought_loop.log")
STOP = os.path.join(BASE, "STOP_THOUGHTS")
# cal-8: adaptive scheduler knobs (the fixed INTERVAL survives only as the
# idle-backoff cap fallback for older unit files)
FAST_GAP = int(os.environ.get("THOUGHT_FAST_GAP_SEC", "50"))
IDLE_MAX = int(os.environ.get("THOUGHT_IDLE_MAX_SEC",
                              os.environ.get("THOUGHT_INTERVAL_SEC", "900")))
MAX_PER_DAY = int(os.environ.get("THOUGHT_LOOP_MAX_PER_DAY", "200"))
SD_JSON = os.path.join(BASE, "data", "self_diagnosis.json")
GOALS = os.path.join(BASE, "data", "curiosity_goals.jsonl")


def say(msg):
    line = f"[{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}Z] {msg}"
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def inbox(level, msg):
    with open(INBOX, "a") as f:
        f.write(f"[{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}] [{level}] thought_loop: {msg}\n")


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return {"processed": {}, "thoughts_today": {"date": "", "count": 0}}


_REVIEWED_SYNCED = set()


def _sync_reviewed_proposals(st):
    """Wave 3C: mark drawer proposals reviewed in SQLite once processed.
    Option C: UPDATE status + reviewed_at only — NEVER deletes rows."""
    proc = st.get("processed") or {}
    todo = [pid for pid in proc if pid not in _REVIEWED_SYNCED]
    if not todo:
        return
    try:
        con = sqlite3.connect(DB, timeout=10)
        for pid in todo:
            res = proc[pid]
            new_st = "promoted" if (isinstance(res, dict) and res.get("court_passed")) else "archived_processed"
            con.execute(
                "UPDATE proposals SET status=?, reviewed_at=COALESCE(reviewed_at, ?) WHERE id=? AND status='pending'",
                (new_st, time.time(), pid))
        con.commit()
        con.close()
        _REVIEWED_SYNCED.update(todo)
    except Exception as e:
        say(f"proposal review-sync warning: {e}")


def save_state(st):
    _sync_reviewed_proposals(st)
    json.dump(st, open(STATE, "w"), indent=1)


def pick_proposal(st, commit=True):
    """Next unprocessed drawer idea. commit=False (cal-8): read-only preview
    for the pace scheduler — identical filter, no state writes."""
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT id, target, mutation_type, description, rationale, risk_score "
        "FROM proposals WHERE status='pending' ORDER BY risk_score ASC").fetchall()
    con.close()
    seen_desc = set(st.get("processed_desc", []))
    for pid, target, mtype, desc, rationale, risk in rows:
        if pid in st["processed"] or desc in seen_desc:
            continue
        seen_desc.add(desc)
        path = os.path.join(BASE, target)
        if not os.path.exists(path) or os.path.getsize(path) > 50_000:
            if commit:
                st["processed"][pid] = "skipped: target missing or >50KB"
            continue
        return pid, target, mtype, desc, rationale, risk
    return None


def generate_idea(st):
    """Drawer empty → ask the brain for ONE new idea from telemetry (propose-only).
    Filed into the drawer as a pending proposal (mutation_type='brain_idea');
    the normal design→sandbox→Court path handles it on later cycles.
    cal-8: sets st['last_gen_outcome'] so the scheduler can pace the retry
    (a target-gate rejection re-arms one immediate reroute; a repeat or an
    unparseable answer goes to intelligent idle — no token hammering)."""
    st["last_gen_outcome"] = "gen_failed"
    try:
        soak = json.load(open(os.path.join(BASE, "data", "enterprise_soak_state.json")))
    except Exception:
        soak = {}
    scores = {k: {"score": v.get("score"), "runs": v.get("runs"), "fp": v.get("fp")}
              for k, v in soak.get("sensor_scores", {}).items() if isinstance(v, dict)}
    tried = list(st.get("processed_desc", []))[-20:]
    fails = st.get("target_fails", {})
    benched = sorted(t for t, c in fails.items() if c >= 3)
    recent_fails = [f"{k}: {str(v)[:80]}" for k, v in list(st["processed"].items())[-6:]]
    # 2026-12-03 (cal-2): target-gate rejections are recorded now — show them
    # to the brain so it stops re-filing hallucinated paths (the 53x
    # 'scripts/yp_governor.py' loop: real script is vines_governor.py).
    rejected = st.get("rejected_targets", [])[-20:]
    payload = (
        "The organism's mutation drawer is EMPTY — no pending ideas. Based on this live "
        "telemetry, propose ONE concrete, safe, single-file improvement.\n\n"
        f"sensor scores (score/runs/false-positives): {json.dumps(scores)[:3000]}\n"
        f"sleep_current: {soak.get('sleep_current')}\n"
        f"ideas already tried (do NOT repeat): {json.dumps(tried)}\n"
        f"benched targets (repeated failures — do NOT use): {json.dumps(benched)}\n"
        f"rejected targets (the target gate REFUSED these paths — they do not exist "
        f"or are not legal; do NOT refile them or invent similar names): {json.dumps(rejected)}\n"
        f"recent failed/rejected attempts (do NOT refile): {json.dumps(recent_fails)[:1500]}\n\n"
        "Rules: target must be ONE existing Python file under yp_autonomic/ or scripts/ "
        "(small, stdlib-only change). Answer in EXACTLY this format:\n"
        "TARGET: <relative path>\nDESCRIPTION: <one line>\nRATIONALE: <one line>"
    )
    # 2026-12-01 rut-breaker: the idea prompt sees the map + recent rejections
    try:
        ctx = []
        cm = os.path.join(BASE, "CONNECTION_MAP_20261130.md")
        if os.path.exists(cm):
            ctx.append("CONNECTION MAP (the organism's wiring, current):")
            ctx.append(open(cm, encoding="utf-8", errors="replace").read()[:1200])
        st_prev = load_state()
        done_desc = st_prev.get("processed_desc", [])[-10:]
        if done_desc:
            ctx.append("ALREADY PROPOSED (do NOT repeat these, propose something DIFFERENT):")
            ctx += ["- " + d[:100] for d in done_desc]
        payload = "GAP CONTEXT:\n" + "\n".join(ctx) + "\n\n" + payload
    except Exception:
        pass
    # 2026-12-02 SELF-DIAGNOSIS feed (user word: teach Yellow to fix its own
    # problems) — its own ranked chronic wounds become the PRIORITY agenda.
    try:
        sd = json.load(open(os.path.join(BASE, "data", "self_diagnosis.json")))
        probs = sd.get("problems", [])[:4]  # busy-knobs 2026-12-03: wider agenda (was 3)
        if probs:
            lines = ["YOUR OWN CHRONIC PROBLEMS (self-diagnosed from your action "
                     "ledger — a fix for one of THESE outranks any other idea):"]
            for p in probs:
                lines.append(f"- [{p.get('kind')}] {str(p.get('what'))[:110]} "
                             f"(x{p.get('count_7d')}) — hint: {str(p.get('hint'))[:90]}")
            payload = "\n".join(lines) + "\n\n" + payload
            # cal-8: the prompt-visible agenda slice counts as attempted now —
            # the scheduler's fast lane stands down until the agenda changes
            # or the 24h re-arm expires (no hammering the same wounds).
            att = st.setdefault("agenda_attempted", {})
            for p in probs:
                att[_prob_key(p)] = time.time()
            if len(att) > 50:
                for k in sorted(att, key=att.get)[:len(att) - 50]:
                    att.pop(k, None)
    except Exception:
        pass
    # 2026-12-01 fresh fuel (user word "fix rut"): steer ideas toward the
    # study frontier instead of re-humming the finished hygiene/ledger tune
    try:
        fuel = []
        cg = os.path.join(BASE, "data", "curiosity_goals.jsonl")
        if os.path.exists(cg):
            active_fuel = []
            for l in open(cg, encoding="utf-8", errors="replace").read().strip().splitlines():
                try:
                    g = json.loads(l)
                    if g.get("status", "proposed") in ("proposed", "active", "pending"):
                        active_fuel.append("- " + str(g.get("description", g))[:110])
                except Exception:
                    pass
            fuel.extend(active_fuel[-4:])
        if fuel:
            payload = ("FRESH FUEL (the organism's current study frontier - prefer an idea from THIS "
                       "territory; hygiene/dedup/ledger bookkeeping ideas are DONE, never propose them "
                       "again):\n" + "\n".join(fuel) + "\n\n") + payload
    except Exception:
        pass
    # 2026-12-01 scholar wire (R2.2, user word): ideas informed by the library
    try:
        import sqlite3 as _sq, re as _re
        words = [w for w in dict.fromkeys(_re.findall(r"[a-z]{6,}", payload.lower()))
                 if w not in ("sensor", "status", "unknown", "category", "context", "connection")][:8]
        if words:
            kdb = _sq.connect("file:" + os.path.join(BASE, "data", "phoenix_knowledge.db") + "?mode=ro", uri=True)
            q = ",".join("?" * len(words))
            rows = kdb.execute(
                "SELECT DISTINCT p.title FROM keyword_index k JOIN papers p ON p.arxiv_id = k.arxiv_id "
                "WHERE k.word IN (" + q + ") LIMIT 6", words).fetchall()
            kdb.close()
            if rows:
                payload = ("LIBRARY KNOWLEDGE (the organism's own knowledge base - let it inform a NON-obvious idea):\n"
                           + "\n".join("- " + (r[0] or "")[:110] for r in rows) + "\n\n") + payload
    except Exception:
        pass
    # 2026-12-03 (cal-6) reading-room wire: the organism's own study graph,
    # persisted by reading_room_feed (rm.export_graph -> knowledge_graph.json)
    # after each meal, informs ideas. Same pattern as the library wire; the
    # room's existing filename is reused (never duplicated).
    try:
        kg = os.path.join(BASE, "data", "reading_room", "knowledge_graph.json")
        if os.path.exists(kg):
            g = json.load(open(kg))
            ents = sorted(g.get("entities", {}).items(),
                          key=lambda kv: -(kv[1].get("sources", 0)))[:5]
            if ents:
                payload = ("READING ROOM (the organism's own study graph — the entities it has been "
                           "reading most; let them inform a NON-obvious idea):\n"
                           + "\n".join(f"- {name} ({e.get('kind', 'concept')}, sources {e.get('sources', 0)})"
                                       for name, e in ents) + "\n\n") + payload
    except Exception:
        pass
    out = consult("gap_analysis", payload[:4500])  # cap prompt ~1.1k tok so local 7B finishes in <240s
    m = {}
    for line in out.splitlines():
        for key in ("TARGET", "DESCRIPTION", "RATIONALE"):
            if line.strip().upper().startswith(key + ":"):
                m[key] = line.split(":", 1)[1].strip()
    if not all(k in m for k in ("TARGET", "DESCRIPTION", "RATIONALE")):
        say(f"idea generation unparseable (logged, skipped): {out[:150]!r}")
        st["last_gen_outcome"] = "gen_unparseable"
        return None
    target = m["TARGET"].lstrip("/")
    path = os.path.join(BASE, target)
    if (not target.endswith(".py") or not os.path.exists(path) or os.path.getsize(path) > 50_000
            or ".." in target or not (target.startswith("yp_autonomic/") or target.startswith("scripts/") or target.startswith("command/"))  # 2026-11-30: the portal is a legal brain target (self-improving face)
            or _benched(st, target)):
        say(f"brain idea rejected by target gate: {target!r}")
        _record_rejected(st, target, m["DESCRIPTION"])  # cal-2: rejections are remembered
        st["last_gen_outcome"] = "gen_rejected"  # cal-8: one immediate reroute
        return None
    if m["DESCRIPTION"] in st.get("processed_desc", []):
        say(f"brain idea is a repeat, skipped: {m['DESCRIPTION']!r}")
        st["last_gen_outcome"] = "gen_repeat"
        return None
    pid = f"brain_{int(time.time())}"
    con = sqlite3.connect(DB, timeout=30)
    con.execute(
        "INSERT INTO proposals (id, target, mutation_type, description, diff, risk_score, "
        "rationale, status, created_at, seen_count) VALUES (?,?,?,?,?,?,?,?,?,1)",
        (pid, target, "brain_idea", m["DESCRIPTION"], "# brain-designed at selection time",
         0.3, m["RATIONALE"], "pending", time.time()))
    con.commit(); con.close()
    say(f"=== BRAIN FILED IDEA {pid}: {m['DESCRIPTION']} (target {target}) ===")
    inbox("MEDIUM", f"brain filed new idea {pid}: {m['DESCRIPTION']} (target {target})")
    st["last_gen_outcome"] = "gen_filed"
    return pid


def _surface(src):
    """Top-level names a module exposes (classes, functions, assigned constants)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
    return names


def _benched(st, target):
    return st.get("target_fails", {}).get(target, 0) >= 3


def _record_fail(st, target):
    tf = st.setdefault("target_fails", {})
    tf[target] = tf.get(target, 0) + 1


def _record_rejected(st, target, desc):
    """2026-12-03 (cal-2): persist target-gate rejections (cap 20) so the idea
    prompt can show the brain what NOT to refile — before this, rejections
    evaporated and the brain re-hallucinated the same path every cycle."""
    rt = st.setdefault("rejected_targets", [])
    entry = f"{target} :: {str(desc)[:80]}"
    if entry not in rt:
        rt.append(entry)
    del rt[:-20]


# 2026-11-30 skill-draft hook: every successful promotion leaves a lesson draft
def _draft_skill(pid, target, desc):
    try:
        d = os.path.join(BASE, "skills", "_drafts")
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, pid + ".md")
        with open(p, "w") as f:
            f.write("---\nname: " + pid + "\ndescription: DRAFT lesson from autonomous promotion of "
                    + target + " — review and promote into a real skill or delete.\n---\n\n"
                    "# Lesson: " + desc + "\n\nPromoted autonomously by the thought loop ("
                    + pid + "). What worked, what the gates caught, and the reusable procedure "
                    "belong here — human review required before this becomes a live skill.\n")
        say(f"skill draft written: skills/_drafts/{pid}.md")
    except Exception as e:
        say(f"skill draft failed (non-fatal): {e}")

def design(pid, target, mtype, desc, rationale, risk):
    cached = os.path.join(DESIGNED, pid + ".py")
    if os.path.exists(cached):
        say(f"reusing existing design for {pid} (0 tokens)")
        return open(cached).read()
    src = open(os.path.join(BASE, target)).read()
    orig_names = _surface(src)
    # wire-2/3/4 (2026-12-03, user word 'wire them'): consult OWN EXPERIENCE first —
    # learnings + what-worked + own promotions, before any external LLM call.
    experience_ctx = ""
    try:
        import sqlite3 as _sq
        _db = _sq.connect("file:" + os.path.join(BASE, "data", "yp_autonomic.db") + "?mode=ro", uri=True)
        _lines = []
        for r in _db.execute("SELECT sensor, category, action_type, attempts, ROUND(success_rate,2) "
                             "FROM learnings ORDER BY attempts DESC LIMIT 8"):
            _lines.append(f"- learning: {r[0]}:{r[1]} -> {r[2]}: {r[4]} success over {r[3]} attempts")
        for r in _db.execute("SELECT action_type, substr(target,1,40), MAX(timestamp) FROM actions "
                             "WHERE success=1 AND timestamp > datetime('now','-7 days') "
                             "GROUP BY action_type, target ORDER BY 3 DESC LIMIT 6"):
            _lines.append(f"- worked: {r[0]} on {r[1]} (last {r[2]})")
        _db.close()
        for p in (st.get("promoted") or [])[-4:]:
            _lines.append(f"- own promoted fix: {str(p)[:70]}")
        if _lines:
            experience_ctx = ("OWN EXPERIENCE (this organism's measured history — consult BEFORE proposing; "
                              "prefer what worked, do not re-propose what failed):\n"
                              + "\n".join(_lines) + "\n\n")
    except Exception:
        pass
    skills_ctx = ""
    try:
        idx = []
        sk = os.path.join(BASE, "skills")
        for d in sorted(os.listdir(sk)):
            p = os.path.join(sk, d, "SKILL.md")
            if os.path.isfile(p):
                for line in open(p, encoding="utf-8", errors="replace"):
                    if line.startswith("description:"):
                        idx.append("- " + d + ": " + line.split(":", 1)[1].strip()[:100])
                        break
        skills_ctx = ("SKILLS LIBRARY (inherited procedures — sandbox-surgery discipline applies: "
                      "smallest safe diff, preserve ALL public names, patch never rewrite):\n"
                      + "\n".join(idx[:40]) + "\n\n")
    except Exception:
        pass
    payload = (
        experience_ctx + skills_ctx +
        f"MUTATION PROPOSAL {pid}\n"
        f"target file: {target}\nmutation_type: {mtype}\nrisk_score: {risk}\n"
        f"description: {desc}\nrationale: {rationale}\n\n"
        f"CURRENT CONTENT of {target}:\n{src}\n\n"
        f"REQUIRED: your output must still define ALL of these existing top-level "
        f"names: {sorted(orig_names) if orig_names else []} — other modules import them.\n"
        "Output the complete new content of the file with the smallest safe change "
        "that realizes this proposal."
    )
    out = consult("mutation_design", payload)
    if out.strip().startswith("CANNOT_REALIZE"):
        return None
    text = out.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    if not text.endswith("\n"):
        text += "\n"
    new_names = _surface(text)
    if orig_names and new_names is not None and not orig_names <= new_names:
        missing = sorted(orig_names - new_names)
        raise ValueError(f"brain did not preserve public surface, missing: {missing[:6]}")
    os.makedirs(DESIGNED, exist_ok=True)
    open(cached, "w").write(text)
    return text


def one_cycle(st):
    if os.path.exists(STOP):
        say("=== STOP FILE PRESENT — thought loop halting loudly ===")
        inbox("HIGH", "STOP file present — thought loop halted")
        sys.exit(0)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if st["thoughts_today"]["date"] != today:
        st["thoughts_today"] = {"date": today, "count": 0}
    if st["thoughts_today"]["count"] >= MAX_PER_DAY:
        say(f"daily thought cap reached ({MAX_PER_DAY}) — sleeping")
        return "daily_cap"
    picked = pick_proposal(st)
    if not picked:
        # cal-8c: a quiet idle tick with NO new context since the last idea
        # attempt does not spend tokens — with identical inputs the brain
        # just re-derives the same (repeat-skipped) answer. Any context
        # change (agenda/goals/failed-units/drawer/history) re-arms the call;
        # event wake already cuts the sleep short when that happens.
        if (st.get("last_gen_outcome") in ("gen_repeat", "gen_unparseable",
                                           "gen_failed", "gen_error", "quiet_breath")
                and st.get("last_gen_sig") == _context_sig(st)):
            say("quiet breath — no new context since the last idea attempt; brain call skipped")
            st["last_gen_outcome"] = "quiet_breath"
            return "quiet_breath"
        st["last_gen_sig"] = _context_sig(st)
        say("drawer exhausted — asking the brain for one new idea")
        try:
            gen = generate_idea(st)
        except SystemExit:
            raise
        except Exception as e:
            say(f"=== IDEA GENERATION FAILED (loud, loop survives): {e} ===")
            inbox("MEDIUM", f"idea generation failed: {e}")
            return "gen_error"
        return "idea_filed" if gen else st.get("last_gen_outcome", "gen_failed")
    pid, target, mtype, desc, rationale, risk = picked
    st.setdefault("processed_desc", []).append(desc)
    say(f"=== THOUGHT {pid}: {desc} (target {target}, risk {risk}) ===")
    try:
        new_content = design(pid, target, mtype, desc, rationale, risk)
    except SystemExit as e:
        say(f"=== BRAIN CEILING/STOP: {e} ==="); inbox("HIGH", f"brain halted: {e}")
        raise
    except Exception as e:
        st["processed"][pid] = f"design failed: {e}"
        _record_fail(st, target)
        say(f"=== DESIGN FAILED for {pid}: {e} ==="); inbox("MEDIUM", f"design failed {pid}: {e}")
        return "design_failed"
    if new_content is None:
        st["processed"][pid] = "brain declined (CANNOT_REALIZE)"
        say(f"brain declined {pid} honestly"); return "declined"

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(new_content); tmp = tf.name
    try:
        py_compile.compile(tmp, doraise=True)
    except py_compile.PyCompileError as e:
        st["processed"][pid] = f"compile fail: {str(e)[:200]}"
        _record_fail(st, target)
        say(f"=== COMPILE GATE FAILED {pid}: {e} ==="); inbox("MEDIUM", f"compile gate failed {pid}")
        os.unlink(tmp); return "compile_fail"
    os.unlink(tmp)

    # 2026-12-03 (cal-7): the court reviews the INTENT before the sandbox
    # writes anything — a veto means NO write. Previously validate() ran
    # after propose(), so a court veto could only label an already-written
    # change. Rule 3 binds action_type 'auto_rewire' to sandbox_result.success
    # (it would veto every pre-write call), so the pre-write review uses the
    # intent action_type — Rules 1/2/4 (evidence, severity, confidence) apply
    # pre-write; Rule 3 keeps its post-write meaning, unchanged, below. The
    # rollback-to-tag alternative was rejected: git reset --hard under a live
    # organism races the lkg snapshot commits, and with the pre-write gate a
    # post-write veto on a successful sandbox cannot occur (severity LOW,
    # confidence 0.9, no enterprise link — court.py rules verified).
    court = Court()
    pre = court.validate(SimpleNamespace(
        action_type="auto_rewire_intent", target=target,
        context={"severity": "LOW", "sensor": "thought_loop", "confidence": 0.9,
                 "description": desc[:120]},
        approved_by="system"))
    if not pre.passed:
        st["processed"][pid] = {"court_pre_veto": pre.reason, "ts": time.time()}
        say(f"=== COURT PRE-WRITE VETO {pid}: {pre.reason} — no files written ===")
        inbox("MEDIUM", f"court pre-write veto {pid}: {pre.reason}")
        return "court_veto"
    # cal-7b: read the pre-write content BEFORE propose() writes — reading it
    # after made every promotion log a fictitious +0/-0 diff.
    old = open(os.path.join(BASE, target)).read() if os.path.exists(os.path.join(BASE, target)) else ""
    result = SelfModificationSandbox(project_root=BASE).propose(
        change_id=f"thought-{pid}", description=f"{desc} [brain-designed]", files={target: new_content})
    verdict = court.validate(SimpleNamespace(
        action_type="auto_rewire", target=target,
        context={"sandbox_result": result, "severity": "LOW", "sensor": "thought_loop"},
        approved_by="system"))
    st["processed"][pid] = {"sandbox": result, "court_passed": verdict.passed,
                            "court_reason": verdict.reason, "ts": time.time()}
    st["thoughts_today"]["count"] += 1
    if result.get("success") and verdict.passed:
        st.setdefault("target_fails", {}).pop(target, None)
        diff = list(difflib.unified_diff(old.splitlines(), new_content.splitlines(), lineterm=""))
        adds = sum(1 for l in diff if l.startswith("+") and not l.startswith("+++"))
        dels = sum(1 for l in diff if l.startswith("-") and not l.startswith("---"))
        say(f"=== PROMOTED {pid} (+{adds}/-{dels} in {target}) court=PASS ===")
        _draft_skill(pid, target, desc)
        try:
            from yp_autonomic.experiment_runner import ExperimentRunner
            ExperimentRunner().add_experiment("post_promotion_validation",
                                              {"pid": pid, "target": target, "desc": desc[:120]})
        except Exception as _e:
            say(f"experiment queue failed (non-fatal): {_e}")
        inbox("MEDIUM", f"PROMOTED {pid}: {desc} (+{adds}/-{dels} {target}); git tag pre-sandbox-thought-{pid}-*")
        return "promoted"
    _record_fail(st, target)
    say(f"=== NOT PROMOTED {pid}: sandbox={result} court={verdict.reason} ===")
    inbox("MEDIUM", f"not promoted {pid}: {result.get('stage')} / {verdict.reason}")
    return "not_promoted"


# ---------------- cal-8: adaptive work-driven scheduler -------------------

def _prob_key(p):
    return hashlib.sha1((str(p.get("kind")) + "|" + str(p.get("what"))).encode()).hexdigest()[:10]


def _context_sig(st):
    """cal-8c: everything the idea prompt can see, in one comparable value —
    if none of it changed since the last generation attempt, a new attempt
    would produce the same answer (observed live: repeat-skip burn)."""
    return [_sig(SD_JSON), _sig(GOALS), _failed_units(), _drawer_pending(),
            len(st.get("processed_desc", [])), len(st.get("rejected_targets", []))]


def _sig(path):
    try:
        s = os.stat(path)
        return [int(s.st_mtime), s.st_size]
    except Exception:
        return None


def _failed_units():
    try:
        out = subprocess.run(["systemctl", "list-units", "--failed", "--no-legend",
                              "--no-pager", "yp-*"],
                             capture_output=True, text=True, timeout=10).stdout
        return sum(1 for l in out.splitlines() if l.strip())
    except Exception:
        return -1


def _drawer_pending():
    try:
        con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
        n = con.execute("SELECT COUNT(*) FROM proposals WHERE status='pending'").fetchone()[0]
        con.close()
        return n
    except Exception:
        return -1


def _drawer_distinct():
    try:
        con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
        n = con.execute("SELECT COUNT(*) FROM (SELECT 1 FROM proposals "
                        "WHERE status='pending' GROUP BY target, description)").fetchone()[0]
        con.close()
        return n
    except Exception:
        return 0


def _budget_frac():
    """Day spend vs cap, straight from llm_consult's own ledger. This only
    PACES the brain; llm_consult's ceilings stay the hard stop, never
    bypassed (growth's cal-4 share guard reads the same ledger)."""
    try:
        from yp_autonomic import llm_consult as lc
        return lc._day_tokens() / max(1, lc.DAILY_TOKEN_CAP)
    except Exception:
        return 0.0


def _open_work(st, outcome):
    """Fast-lane triggers. The drawer is LEVEL-triggered (unprocessed ideas
    deplete); diagnosis/goals/failed-units are EDGE-triggered (a state change
    is work — otherwise the brain could never idle); the top-3 diagnosis
    problems (the prompt-visible agenda slice: work orders F2/F3 & co.) are
    work until attempted once (24h re-arm); a fresh target-gate rejection
    re-arms one immediate reroute with the enriched prompt context."""
    reasons = []
    try:
        if pick_proposal(st, commit=False):
            reasons.append(f"drawer:{_drawer_distinct()}")
    except Exception:
        pass
    try:
        probs = json.load(open(SD_JSON)).get("problems", [])[:6]  # busy-knobs
        att = st.get("agenda_attempted", {})
        now = time.time()
        # fluid-remind 2026-12-03: work orders re-mind after 45 min (unresolved
        # homework re-arms the fast lane); other problems keep the 24h cooldown.
        _REARM_WO = int(os.environ.get("THOUGHT_REARM_WORK_ORDER_SEC", "900"))
        pending = [p for p in probs if now - float(att.get(_prob_key(p), 0))
                   > (_REARM_WO if p.get("kind") == "work_order" else 86400)]
        if pending:
            reasons.append(f"agenda:{len(pending)}")
    except Exception:
        pass
    if _sig(SD_JSON) != st.get("last_sd_sig"):
        reasons.append("diag-changed")
    if _sig(GOALS) != st.get("last_cg_sig"):
        reasons.append("goals-new")
    fu = _failed_units()
    if fu != st.get("last_failed_units"):
        reasons.append(f"failed-units:{fu}")
    if outcome == "gen_rejected":
        reasons.append("reroute")
    return reasons


def _refresh_sigs(st):
    st["last_sd_sig"] = _sig(SD_JSON)
    st["last_cg_sig"] = _sig(GOALS)
    st["last_failed_units"] = _failed_units()
    st["last_drawer_pending"] = _drawer_pending()


def decide_pace(st, outcome):
    """One pace decision per cycle. Compares agenda sigs against the stored
    ones, THEN stores current sigs (the cycle that just ran has seen this
    state). Returns (pace, delay_sec, log_context)."""
    frac = _budget_frac()
    b = f"budget={frac * 100:.0f}%"
    if frac >= 1.0 or outcome == "budget_capped":
        _refresh_sigs(st)
        st["idle_streak"] = 0
        return "capped", IDLE_MAX, f"{b} ceiling — idle until UTC day reset"
    if outcome == "daily_cap":
        _refresh_sigs(st)
        return "idle", IDLE_MAX, f"daily-cap={MAX_PER_DAY} {b}"
    reasons = _open_work(st, outcome)
    _refresh_sigs(st)
    if reasons:
        st["idle_streak"] = 0
        agenda = "+".join(reasons)
        if frac >= 0.90:  # busy-knobs (was 0.85)
            return "slow", min(900, IDLE_MAX), f"agenda={agenda} {b} (tight)"
        if frac >= 0.75:  # busy-knobs (was 0.60)
            return "steady", max(FAST_GAP * 4, 180), f"agenda={agenda} {b} (watch)"
        return "fast", FAST_GAP, f"agenda={agenda} {b}"
    streak = int(st.get("idle_streak", 0))
    ladder = [60, 120, 300, IDLE_MAX]
    delay = ladder[min(streak, len(ladder) - 1)]
    st["idle_streak"] = streak + 1
    return "idle", delay, f"backoff-step={streak + 1} {b} reason=quiet"


def _interruptible_sleep(delay, st):
    """Sleep in <=15s breaths; any event (STOP file, diagnosis/goals sig
    change, failed-units change, drawer growth) cuts the sleep short."""
    deadline = time.time() + delay
    while True:
        remaining = deadline - time.time()
        if remaining <= 0:
            return "elapsed"
        if os.path.exists(STOP):
            return "stop"
        if (_sig(SD_JSON) != st.get("last_sd_sig")
                or _sig(GOALS) != st.get("last_cg_sig")
                or _drawer_pending() != st.get("last_drawer_pending")):
            return "event"
        if _failed_units() != st.get("last_failed_units"):
            return "event"
        time.sleep(min(15, remaining))


def main():
    st = load_state()
    if "--once" in sys.argv:
        one_cycle(st); save_state(st); return
    say(f"=== THOUGHT LOOP ARMED — continuous brain (cal-8): fast gap {FAST_GAP}s, "
        f"idle backoff 60s→{IDLE_MAX}s, cap {MAX_PER_DAY}/day, budget-paced, stop file {STOP} ===")
    inbox("MEDIUM", "thought loop armed — continuous intelligent brain (cal-8)")
    while True:
        try:
            outcome = one_cycle(st) or "unknown"
        except SystemExit as e:
            if e.code in (0, None):
                raise  # STOP file — instant halt, unchanged
            say(f"=== BRAIN CEILING — pacing idles until the UTC day resets: {e} ===")
            inbox("HIGH", f"brain at token ceiling — idling until reset: {e}")
            outcome = "budget_capped"
        except Exception as e:
            say(f"=== CYCLE ERROR (loud, loop survives): {e} ===")
            outcome = "error"
        pace, delay, why = decide_pace(st, outcome)
        say(f"pace={pace} next={int(delay)}s {why}")
        save_state(st)
        woke = _interruptible_sleep(delay, st)
        if woke == "event":
            say("pace=wake — event during sleep, re-checking work now")


if __name__ == "__main__":
    main()
