#!/usr/bin/env python3
"""
yp_learnings_distiller.py — the librarian (2026-11-30, closes the last gap).
memory.py built the learnings table (attempts/successes/success_rate per
sensor:category:action_type pattern) + get_learning() recall — but no writer ever
existed (verified: zero INSERTs in the tree). Hourly, this distills the experience DB
(events JOIN actions, read-only) into learnings rows in the schema's own shape.
Idempotent upsert by pattern_hash. get_learning() starts finding wisdom immediately.
"""
import hashlib
import json
import sqlite3
import time
from pathlib import Path

BASE = Path("/root/yellow_phoenix")
DB = BASE / "data" / "yp_autonomic.db"
LOG = BASE / "logs" / "learnings_distiller.log"


def say(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def main():
    ro = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    ro.row_factory = sqlite3.Row
    rows = ro.execute(
        """
        SELECT e.sensor AS sensor, e.category AS category, a.action_type AS action_type,
               COUNT(*) AS attempts, SUM(CASE WHEN a.success THEN 1 ELSE 0 END) AS successes,
               MAX(a.timestamp) AS last_attempt
        FROM actions a LEFT JOIN events e ON e.id = a.event_id
        WHERE a.action_type IS NOT NULL AND a.action_type != ''
          -- 2026-12-01 fix-chart: gate vetoes ("lacks evidence", denied) are the
          -- immune system WORKING, not action failures — exclude from stats
          AND a.approved_by != 'denied'
          AND (a.error IS NULL OR a.error NOT LIKE '%lacks evidence%')        GROUP BY e.sensor, e.category, a.action_type
        HAVING attempts >= 1
        """
    ).fetchall()
    ro.close()

    rw = sqlite3.connect(str(DB), timeout=30)
    written = 0
    for r in rows:
        sensor = r["sensor"] or "unknown"
        category = r["category"] or "unknown"
        pattern = f"{sensor}:{category}:{r['action_type']}"
        ph = hashlib.sha256(pattern.encode()).hexdigest()[:32]
        rate = (r["successes"] or 0) / r["attempts"] if r["attempts"] else 0.0
        rw.execute(
            "INSERT INTO learnings (pattern_hash, sensor, category, action_type, attempts, successes, success_rate, last_attempt) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(pattern_hash) DO UPDATE SET attempts=excluded.attempts, "
            "successes=excluded.successes, success_rate=excluded.success_rate, last_attempt=excluded.last_attempt",
            (ph, sensor, category, r["action_type"], r["attempts"], r["successes"] or 0, rate, r["last_attempt"]),
        )
        written += 1

    # 2026-12-14 enterprise: distill multi-day rival research campaign verdicts into
    # the SAME learnings table (sensor=research_campaign, category=rival_mechanism).
    ledger = BASE / "data" / "research_campaign" / "ledger.jsonl"
    camp_written = 0
    if ledger.exists():
        agg = {}
        for line in ledger.read_text().splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            name = r.get("card_name")
            if not name or r.get("campaign_verdict") not in ("WIN", "NO-GAIN", "FAIL"):
                continue
            a = agg.setdefault(name, {"attempts": 0, "successes": 0, "last_attempt": ""})
            a["attempts"] += 1
            if r["campaign_verdict"] == "WIN":
                a["successes"] += 1
            a["last_attempt"] = max(a["last_attempt"], r.get("ts", ""))
        for name, a in agg.items():
            pattern = f"research_campaign:rival_mechanism:{name}"
            ph = hashlib.sha256(pattern.encode()).hexdigest()[:32]
            rate = a["successes"] / a["attempts"] if a["attempts"] else 0.0
            rw.execute(
                "INSERT INTO learnings (pattern_hash, sensor, category, action_type, attempts, successes, success_rate, last_attempt) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(pattern_hash) DO UPDATE SET attempts=excluded.attempts, "
                "successes=excluded.successes, success_rate=excluded.success_rate, last_attempt=excluded.last_attempt",
                (ph, "research_campaign", "rival_mechanism", name, a["attempts"], a["successes"], rate, a["last_attempt"]),
            )
            camp_written += 1
    rw.commit()
    total = rw.execute("SELECT COUNT(*) FROM learnings").fetchone()[0]
    rw.close()
    say(f"distilled {written} patterns (+{camp_written} campaign levers); learnings table now holds {total} rows")


if __name__ == "__main__":
    main()
