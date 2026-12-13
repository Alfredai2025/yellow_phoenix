#!/usr/bin/env python3
"""
curriculum.py — the last bridge (2026-12-01, user word: "wire the curriculum").
Turns the curiosity engine's learning goals into Reading Room study queries:
top goals -> pick_from_search (the room's own selector, logged for taste learning)
-> fetch_batch (legal-OA only, capped, exam-sealed, bench-excluded by the room's laws)
-> shelved for the next meal. PROPOSE-AND-FETCH within the room's constitution;
never touches index/bench. Loud failures (P27).
"""
import json
import sys
from pathlib import Path

BASE = Path("/root/yellow_phoenix")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "scripts"))
import closed_loop_reading_room as rm

GOALS = BASE / "data" / "curiosity_goals.jsonl"
TOP_N = 4          # goals studied per curriculum run
PICKS_PER_GOAL = 3  # candidate papers per goal


def domain_query(domain: str, description: str) -> str:
    """Translate an internal domain tag into a searchable query."""
    words = domain.replace("_", " ")
    for pre in ("cortex ", "stem "):
        if words.startswith(pre):
            words = words[len(pre):]
    stop = {"strengthen", "answers", "answer", "low-confidence", "confidence", "queries", "weak"}
    extra = " ".join(w for w in description.lower().split()
                     if len(w) > 4 and w not in stop and w not in words)[:40]
    return (words + " " + extra).strip()[:80]


def main() -> int:
    ok, reason = rm.gate()
    if not ok:
        print(f"REFUSED: {reason}")
        return 1
    if not GOALS.exists():
        print("no curiosity goals yet — nothing to study")
        return 0
    goals = [json.loads(l) for l in GOALS.read_text().splitlines() if l.strip()]
    def _sev(g):
        v = g.get("severity", 0)
        if isinstance(v, (int, float)):
            return float(v)
        return {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}.get(str(v).upper(), 0)
    goals = sorted(goals, key=lambda g: -_sev(g))[:TOP_N]
    print(f"curriculum: studying top {len(goals)} goals")

    shelved_total = 0
    for g in goals:
        q = domain_query(g.get("domain", ""), g.get("description", ""))
        try:
            picks = rm.pick_from_search(q, k=PICKS_PER_GOAL)
        except Exception as e:
            print(f"  search failed for '{q}': {e}")
            continue
        if not picks:
            print(f"  '{q}': no candidates")
            continue
        items = []
        for p in picks:
            pid = str(p.get("pid") or p.get("id") or "")
            # 2026-12-13 fix: pick_from_search returns {pid, idtype, ...}, NOT oa_url.
            # deep_fetch resolves OA locations itself via resolve_oa_location(pid, idtype).
            if pid and not p.get("already_shelved"):
                items.append({"pid": pid, "idtype": p.get("idtype", "arxiv")})
        if not items:
            print(f"  '{q}': {len(picks)} candidates, all already shelved or empty")
            continue
        try:
            res = rm.fetch_batch(items, limit=PICKS_PER_GOAL)
            got = res.get("shelved", res.get("ok", 0)) if isinstance(res, dict) else 0
            shelved_total += got if isinstance(got, int) else 0
            print(f"  '{q}': shelved {got}")
        except Exception as e:
            print(f"  fetch failed for '{q}': {e}")
    print(f"curriculum complete: {shelved_total} new texts shelved for the next meal")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc(file=sys.stderr)
        print("SOFT_UNKNOWN: curriculum run failed", file=sys.stderr)
        sys.exit(0)
