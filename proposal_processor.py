#!/usr/bin/env python3
"""
proposal_processor.py — attaches the evolution organ's right hand (2026-11-30).

Runs pending mutation proposals through the organism's OWN judging chain:
  1. Guardian.review_proposal   → auto / queue / reject   (risk verdict)
  2. MetaReview.review          → score / grade / findings (pattern judge)
  3. FrankenClaw.review         → AST gate (only when a real diff exists)

--dry-run (default): read-only. Reports what the judges WOULD decide on the
backlog. No DB writes, no code changes, no applications.
Live mode is deliberately not implemented yet (requires Marc's word + git layer).

Server-side harness; organism files untouched (foundation law).
"""
import sqlite3
import sys
from collections import Counter
from pathlib import Path

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))

from yp_autonomic.replication.guardian import Guardian
from yp_autonomic.meta_review import MetaReview


def main() -> int:
    dry = "--dry-run" in sys.argv or len(sys.argv) == 1
    if not dry:
        print("LIVE MODE NOT BUILT — requires Marc's explicit word (pieces 3-4). Use --dry-run.")
        return 2

    db = sqlite3.connect(str(BASE / "data" / "mutation_proposals.db"))
    db.row_factory = sqlite3.Row
    rows = db.execute(
        "SELECT id, target, mutation_type, description, diff, risk_score, rationale, created_at "
        "FROM proposals WHERE status='pending'"
    ).fetchall()
    print(f"PENDING PROPOSALS: {len(rows)}")
    if not rows:
        return 0

    guardian = Guardian()
    meta = MetaReview()

    g_verdicts, m_grades = Counter(), Counter()
    combo = Counter()
    samples = {}
    for r in rows:
        p = dict(r)
        g = guardian.review_proposal(p)
        m = meta.review(p["mutation_type"], p["target"], p.get("rationale") or "")
        g_verdicts[g] += 1
        m_grades[m["grade"]] += 1
        key = f"guardian={g} meta={m['grade']}({m['score']})"
        combo[key] += 1
        samples.setdefault(key, p)

    print("\n══ GUARDIAN verdicts ══")
    for k, v in g_verdicts.most_common():
        print(f"  {k:<8} {v}")
    print("\n══ METAREVIEW grades ══")
    for k, v in m_grades.most_common():
        print(f"  {k:<4} {v}")
    print("\n══ COMBINED (the three-judge bench, FrankenClaw pending real diffs) ══")
    for k, v in combo.most_common(8):
        print(f"  {v:>6}×  {k}")

    print("\n══ SAMPLES (one per verdict class) ══")
    for k, p in list(samples.items())[:5]:
        print(f"  [{k}]")
        print(f"    id={p['id']}  risk={p['risk_score']}")
        print(f"    target={p['target']}")
        print(f"    desc={p['description'][:90]}")
        print(f"    diff={p['diff'][:90]}")

    stub = sum(1 for r in rows if (r["diff"] or "").startswith("# TODO"))
    print(f"\nTODO-stub diffs: {stub}/{len(rows)}  (FrankenClaw cannot gate a stub — real diffs are piece 3)")
    print("\nDRY RUN COMPLETE — DB untouched, no statuses changed, nothing applied.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
