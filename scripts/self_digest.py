#!/usr/bin/env python3
"""self_digest.py — the return leg (2026-12-01, user word: "wire self-digest").
Renders the organism's own recent experience (growth results, learnings, curiosity
goals, notable repairs) as a text, shelves it via the Reading Room's own manifest,
and feeds it through KnowledgeSeed — experience becomes library.
Daily; idempotent by date-pid; bench-excluded by the room's laws.
"""
import json
import sqlite3
import sys
import time
from pathlib import Path

BASE = Path("/root/yellow_phoenix")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "scripts"))
import closed_loop_reading_room as rm  # noqa: E402

TODAY = time.strftime("%Y-%m-%d")
PID = f"self/{TODAY}"
TEXTS = BASE / "data" / "reading_room" / "texts"


def main() -> int:
    ok, reason = rm.gate()
    if not ok:
        print(f"REFUSED: {reason}")
        return 1
    if any(r["pid"] == PID for r in rm._manifest_read()):
        print(f"{PID} already digested — idempotent skip")
        return 0

    parts = [f"YELLOW AUTOPOIESIS SELF-DIGEST — {TODAY}",
             "The organism's own experience, rendered for its library.", ""]
    try:
        rows = [json.loads(l) for l in (BASE / "data" / "growth_results.jsonl").read_text().splitlines()[-20:]]
        parts.append(f"GROWTH: {len(rows)} recent evolution cycles. Ideas bred and fitness-screened:")
        for r in rows[-5:]:
            for i in r.get("ideas", [])[:2]:
                parts.append(f"- idea: {i.get('idea', {}).get('description', '')[:100]} (risk {i.get('idea', {}).get('risk_score')})")
    except Exception:
        pass
    try:
        db = sqlite3.connect(f"file:{BASE}/data/yp_autonomic.db?mode=ro", uri=True)
        parts.append("\nLEARNINGS (pattern success rates the organism now acts on):")
        for r in db.execute("SELECT sensor, category, action_type, attempts, ROUND(success_rate,2) FROM learnings ORDER BY attempts DESC LIMIT 10"):
            parts.append(f"- {r[0]}:{r[1]} -> {r[2]}: {r[4]} success over {r[3]} attempts")
        db.close()
    except Exception:
        pass
    try:
        goals = [json.loads(l) for l in (BASE / "data" / "curiosity_goals.jsonl").read_text().splitlines()]
        parts.append(f"\nCURIOSITY: {len(goals)} current learning goals; weakest domains:")
        for g in goals[:6]:
            parts.append(f"- {g.get('domain')}: {g.get('description', '')[:90]}")
    except Exception:
        pass

    text = "\n".join(parts)
    TEXTS.mkdir(parents=True, exist_ok=True)
    # 2026-12-03 (cal-6): name the text by the room's own law — the feed
    # looks up texts/<safe_pid(pid)>.txt = self_YYYY-MM-DD.txt. The old
    # self_digest_ name never matched, so every self-digest errored at the
    # next meal ("missing self seed") and the meal scored NOT CLEAN.
    fp = TEXTS / (rm.safe_pid(PID) + ".txt")
    fp.write_text(text)

    import hashlib
    import datetime
    b = fp.read_bytes()
    rm._manifest_append({"pid": PID, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(),
                         "oa_url": "self://autopoiesis", "source": "self",
                         "excluded_from_bench": True,
                         "shelved_at": datetime.datetime.now(datetime.timezone.utc).isoformat()})
    print(f"shelved {PID} ({len(b)} bytes) — the feed will digest it at the next meal")
    return 0


if __name__ == "__main__":
    sys.exit(main())
