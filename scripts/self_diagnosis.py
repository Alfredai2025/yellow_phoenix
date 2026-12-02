#!/usr/bin/env python3
"""Self-diagnosis — the organism's mirror (2026-12-02, user word: teach Yellow
to fix its own problems; it has the capability, give it the agenda).

Aggregates its own chronic failure patterns into data/self_diagnosis.json:
  - recurring action failures (7d, by action+error signature)
  - failed systemd units
  - immune-system load (vetoes/circuit-breaks = sensors crying wolf)
Ranked by frequency. The brain's idea prompt reads this as PRIORITY fuel;
the autopoiesis report shows it. The organism diagnoses; the organism cures.
"""
import json
import os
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
                              "--no-pager", "yp-*"], capture_output=True, text=True,
                             timeout=10).stdout
        for line in out.splitlines():
            parts = line.split()
            if parts and parts[0].startswith("yp-"):
                problems.append({
                    "kind": "failed_organ",
                    "what": f"{parts[0]} is in failed state",
                    "count_7d": None,
                    "hint": "read journalctl -u <unit> — fix the script or its exit-code semantics",
                })
    except Exception:
        pass

    problems.sort(key=lambda p: -(p["count_7d"] or 10 ** 6))
    doc = {"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "problems": problems}
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1))
    os.replace(tmp, OUT)
    print(f"self-diagnosis: {len(problems)} chronic problems -> {OUT}")
    for p in problems[:5]:
        print(f"  [{p['kind']}] {p['what']} (x{p['count_7d']})")


if __name__ == "__main__":
    main()
