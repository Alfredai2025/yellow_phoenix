#!/usr/bin/env python3
"""Self-diagnosis — the organism's mirror (2026-12-02, user word: teach Yellow
to fix its own problems; it has the capability, give it the agenda).

Aggregates its own chronic failure patterns into data/self_diagnosis.json:
  - recurring action failures (7d, by action+error signature)
  - failed systemd units
  - immune-system load (vetoes/circuit-breaks = sensors crying wolf)
Ranked by frequency. The brain's idea prompt reads this as PRIORITY fuel;
the autopoiesis report shows it. The organism diagnoses; the organism cures.

fluid-2 (2026-12-03): the json is written ONLY when the problems content
actually changed (scripts/diagnosis_loop.py regenerates on every ledger
change; a no-op rewrite would bump the mtime the brain edge-triggers on).
Check-freshness lives in data/self_diagnosis_lastcheck.json.
"""
import json
import os
import re
import sqlite3
import subprocess
import time
from pathlib import Path

BASE = Path(os.getenv("YP_BASE_DIR", str(Path.home() / "yellow_phoenix")))
DB = BASE / "data" / "yp_autonomic.db"
OUT = BASE / "data" / "self_diagnosis.json"


def q(sql, args=()):
    try:
        con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
        rows = con.execute(sql, args).fetchall()
        con.close()
        return rows
    except Exception:
        return []


def main():
    since = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(time.time() - 7 * 86400))
    problems = []

    # 1) recurring failed actions (the chronic wounds), excluding immune-system
    #    refusals (those are the CURE working, tracked separately below)
    rows = q(
        "SELECT action_type, substr(COALESCE(error,'(no error)'),1,70), COUNT(*) "
        "FROM actions WHERE timestamp >= ? AND success = 0 "
        "AND error NOT LIKE '%exceeded%hour%' AND error NOT LIKE '%lacks evidence%' "
        "AND error NOT LIKE '%wolf-suppressed%' AND error NOT LIKE '%Governor veto%' "
        "GROUP BY action_type, substr(error,1,70) HAVING COUNT(*) >= 20 "
        "ORDER BY COUNT(*) DESC LIMIT 6", (since,))
    for action, err, n in rows:
        problems.append({
            "kind": "recurring_action_failure",
            "what": f"{action}: {err}",
            "count_7d": n,
            "hint": "the action runs and fails repeatedly — fix the action or stop proposing it",
        })

    # 2) sensors crying wolf (immune load = a miscalibrated sensor upstream)
    for action, n in q(
            "SELECT action_type, COUNT(*) FROM actions WHERE timestamp >= ? "
            "AND (error LIKE '%lacks evidence%' OR error LIKE '%wolf-suppressed%' "
            "OR error LIKE '%Governor veto%') GROUP BY action_type "
            "HAVING COUNT(*) >= 50 ORDER BY COUNT(*) DESC LIMIT 4", (since,)):
        problems.append({
            "kind": "sensor_crying_wolf",
            "what": f"{action}: proposed {n}x in 7d, all refused by the immune system",
            "count_7d": n,
            "hint": "the proposing sensor lacks evidence or misreads — attach evidence, add consensus, or recalibrate its threshold",
        })

    # 3) failed systemd units (its own organs crash-looping on timers)
    try:
        out = subprocess.run(["systemctl", "list-units", "--failed", "--no-legend",
                              "--no-pager", "yp-*", "camp-*"], capture_output=True, text=True,
                             timeout=10).stdout
        for line in out.splitlines():
            parts = line.replace("●", " ").split()  # v1.4: systemctl's bullet ate parts[0]
            if parts and parts[0].startswith(("yp-", "camp-")):
                unit = parts[0]
                # v1.3 (teach-mode): attach WHY — the last error-ish journal line,
                # so the brain can design a fix instead of guessing at a name.
                why = ""
                try:
                    j = subprocess.run(
                        ["journalctl", "-u", unit, "-n", "40", "--no-pager"],
                        capture_output=True, text=True, timeout=10).stdout
                    boiler = ("failed to start", "failed with result", "main process exited",
                              "consumed", "stopped", "deactivated", "start request repeated",
                              "start-limit")
                    lines = j.splitlines()
                    # pass 1: the real python-level cause; pass 2: any non-boilerplate fail
                    for keys in (("traceback", "error:", "raise", "exception",
                                  "jsondecode", "runtimeerror", "not clean", "hard fail"),
                                 ("error", "fail")):
                        for jl in reversed(lines):
                            low = jl.lower()
                            msg = jl.split("]: ", 1)[-1]
                            if any(bp in low for bp in boiler):
                                continue
                            if any(k in low for k in keys):
                                why = msg[:130]
                                break
                        if why:
                            break
                except Exception:
                    pass
                # 2026-12-03 (cal-2): resolve the unit's REAL script from its
                # ExecStart — the brain was hallucinating paths from the unit
                # name ('yp-governor' -> 'scripts/yp_governor.py', rejected by
                # the target gate 53x; the real script is vines_governor.py).
                script = ""
                try:
                    ex = subprocess.run(
                        ["systemctl", "show", "-p", "ExecStart", unit, "--value"],
                        capture_output=True, text=True, timeout=10).stdout
                    m = re.search(r"((?:/\S+?|scripts/|yp_autonomic/|command/)\S*?\.py)\b", ex)
                    if m:
                        p = m.group(1)
                        if p.startswith("/"):
                            try:
                                p = str(Path(p).resolve().relative_to(BASE.resolve()))
                            except Exception:
                                pass  # outside the repo — keep the absolute path
                        script = p
                except Exception:
                    pass
                hint = ("the error line says why; fix the script " + script
                        + " (the unit's real ExecStart target) or its exit-code "
                        "semantics (a partial success should not exit non-zero)"
                        if script else
                        "the error line says why; fix the script (scripts/ is yours) "
                        "or its exit-code semantics (a partial success should not "
                        "exit non-zero)")
                problems.append({
                    "kind": "failed_organ",
                    "what": f"{unit} is in failed state" + (f" — last error: {why}" if why else ""),
                    "count_7d": None,
                    "hint": hint,
                })
    except Exception:
        pass

    # 3b) research campaign health (2026-12-14 enterprise): breaker trips, dead-man
    # rescues, and chronic draft/compile failure rate feed the brain's priority agenda.
    try:
        cst = json.load(open(BASE / "data" / "research_campaign" / "state.json"))
        if cst.get("breaker_tripped"):
            problems.append({
                "kind": "campaign_breaker_tripped",
                "what": f"research_campaign breaker tripped: {cst.get('consecutive_infra_errors')} consecutive infra errors",
                "count_7d": int(cst.get("consecutive_infra_errors") or 0),
                "hint": "read `journalctl -u camp-worker -n 50`; fix the infra bug in scripts/research_campaign.py or scripts/rust_sandbox.py",
            })
        if int(cst.get("deadman_wakes") or 0) > 0:
            problems.append({
                "kind": "campaign_deadman_wake",
                "what": f"camp-worker died holding MASTER_OFF {cst['deadman_wakes']}x (last {cst.get('last_deadman_wake_at')})",
                "count_7d": int(cst["deadman_wakes"]),
                "hint": "worker was SIGKILLed/OOM-killed or box rebooted mid-quiet-window; check MemoryMax=4G and RSS in journalctl -u camp-worker",
            })
        ledger_p = BASE / "data" / "research_campaign" / "ledger.jsonl"
        if ledger_p.exists():
            recent = [json.loads(l) for l in ledger_p.read_text().splitlines()[-10:] if l.strip()]
            dfail = sum(1 for r in recent if r.get("campaign_verdict") == "FAIL"
                        and r.get("stage") in ("draft", "compile_retries"))
            if len(recent) >= 8 and dfail >= 7:
                problems.append({
                    "kind": "campaign_chronic_draft_failure",
                    "what": f"research_campaign: {dfail}/{len(recent)} recent rival cards failed at draft/compile",
                    "count_7d": dfail,
                    "hint": "improve verbatim context packing or new-unsafe SIMD policy in scripts/rust_sandbox.py so valid mechanisms can compile",
                })
    except Exception:
        pass

    # 4) the ancestors (2026-12-02 merge, prior-art scan): mutator's chronic
    #    sensor score (soak state) — a sensor living below -5 is a chronic wound
    try:
        soak = json.load(open(BASE / "data" / "enterprise_soak_state.json"))
        for name, sc in (soak.get("sensor_scores") or {}).items():
            try:
                score = sc.get("score") if isinstance(sc, dict) else None
                if score is not None and float(score) < -5:
                    problems.append({
                        "kind": "chronic_sensor_score",
                        "what": f"sensor {name} lives at score {score} (chronic, mutator threshold -5)",
                        "count_7d": None,
                        "hint": "repair or retire this sense — it has been unwell across many cycles",
                    })
            except Exception:
                pass
    except Exception:
        pass

    # 5) governor alignment: per-action veto breakdown (same buckets the
    #    governor vetoes on, so the diagnosis and the veto layer agree)
    for action, n in q(
            "SELECT action_type, COUNT(*) FROM actions WHERE timestamp >= ? "
            "AND error LIKE '%Governor veto%' GROUP BY action_type "
            "ORDER BY COUNT(*) DESC LIMIT 3", (since,)):
        problems.append({
            "kind": "governor_veto_pattern",
            "what": f"{action}: governor issued {n} history-based vetoes in 7d",
            "count_7d": n,
            "hint": "the governor already knows this never works — stop proposing it at the source",
        })

    # 6) trend_monitor resurrection (orphan since 2026-08-11): its diagnose()
    #    returns ranked remediations from trend slopes — wire it as a problem class
    try:
        import sys as _sys
        _sys.path.insert(0, str(BASE))
        from yp_autonomic.trend_monitor import TrendMonitor  # type: ignore
        tm = TrendMonitor()
        tm.backfill_from_history()  # 2026-12-02: feed it real history first
        for item in (tm.diagnose() or [])[:3]:
            if "nominal" in str(item).lower() or "no " in str(item).lower()[:4]:
                continue  # all-clear is not a problem
            problems.append({
                "kind": "trend",
                "what": str(item)[:120],
                "count_7d": None,
                "hint": "trend-derived (trend_monitor.diagnose, rescued from orphanage)",
            })
    except Exception:
        pass  # orphan stays dormant until its data feeds exist — no harm

    # 7) LIVE code self-checks (2026-12-17 Fix B: replaced hardcoded Dec-3 F2/F3 strings,
    #    which kept firing after both were fixed on Dec 3, with actual source verification).
    try:
        pp_src = (BASE / "yp_autonomic" / "immune" / "predictive_preemption.py").read_text()
        if "def _decay_wiring_health_edges" not in pp_src:
            problems.append({
                "kind": "work_order",
                "what": "F2 (live): predictive_preemption.py is missing _decay_wiring_health_edges — stuck 1.0 wiring_health edges can loop",
                "count_7d": None, "hint": "restore _decay_wiring_health_edges in yp_autonomic/immune/predictive_preemption.py",
            })
        if '"database_health": "restart"' in pp_src:
            problems.append({
                "kind": "work_order",
                "what": "Fix-A regression (live): predictive_preemption maps database_health -> restart (sensor is not a systemd unit)",
                "count_7d": None, "hint": "map database_health -> notify in predictive_preemption.py",
            })
        mem_src = (BASE / "yp_autonomic" / "memory.py").read_text()
        ce = mem_src.split("def can_execute", 1)[1].split("def ", 1)[0] if "def can_execute" in mem_src else ""
        if ce and "datetime(" + chr(39) + "now" + chr(39) not in ce:
            problems.append({
                "kind": "work_order",
                "what": "F3 (live): memory.can_execute is not using SQLite datetime(now, ...) cutoffs against CURRENT_TIMESTAMP",
                "count_7d": None, "hint": "use SQLite-side datetime(now, -1 hour) in yp_autonomic/memory.py::can_execute",
            })
        proc_src = (BASE / "yp_autonomic" / "actuators" / "process.py").read_text()
        if '["pkill", "-f", "flask_api.py"]' in proc_src:
            problems.append({
                "kind": "work_order",
                "what": "Fix-A regression (live): process.py still pkills flask_api.py instead of systemctl restart yp-portal.service",
                "count_7d": None, "hint": "restart yp-portal.service via systemctl + verify :5001/health",
            })
    except Exception as _e:
        logger.warning(f"live wiring checks failed: {_e}")

    # 8) Fix C feed (2026-12-17): surface daily self-code compile/import audit errors to the brain
    try:
        audit_p = BASE / "data" / "self_code_audit.json"
        if audit_p.exists():
            ad = json.loads(audit_p.read_text())
            for err in (ad.get("py_errors") or [])[:10]:
                problems.append({
                    "kind": "code_audit",
                    "what": f"Python self-audit: {err.get(file)}:{err.get(line)} — {err.get(error)}",
                    "count_7d": None,
                    "hint": "detected by scripts/self_code_audit.py",
                })
            rerr = (ad.get("rust") or {}).get("errors") or []
            for line in rerr[:5]:
                problems.append({
                    "kind": "code_audit",
                    "what": f"Rust self-audit: {line}",
                    "count_7d": None,
                    "hint": "detected by scripts/self_code_audit.py --with-rust",
                })
    except Exception:
        pass

    problems.sort(key=lambda p: -(p["count_7d"] or 10 ** 6))
    doc = {"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "problems": problems}
    # fluid-2 (2026-12-03): write-if-changed. The brain edge-triggers on the
    # json's (mtime,size) sig; an unchanged mirror must not wake it.
    changed = True
    try:
        changed = json.load(open(OUT)).get("problems") != problems
    except Exception:
        changed = True
    if changed:
        tmp = OUT.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=1))
        os.replace(tmp, OUT)
    try:
        (BASE / "data" / "self_diagnosis_lastcheck.json").write_text(json.dumps(
            {"checked": doc["generated"], "changed": changed,
             "problems": len(problems)}))
    except Exception:
        pass
    print(f"self-diagnosis: {len(problems)} chronic problems -> {OUT}"
          + ("" if changed else " (unchanged — json kept)"))
    for p in problems[:5]:
        print(f"  [{p['kind']}] {p['what']} (x{p['count_7d']})")


if __name__ == "__main__":
    main()
