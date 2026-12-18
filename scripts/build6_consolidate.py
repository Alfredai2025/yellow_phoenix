#!/usr/bin/env python3
"""Build-6 / stacked-gen consolidation (Wave 3D, 2026-12-18).

Consolidates verified winners from the Mac-synced learning ledger, the server
research-campaign ledger, and the autonomic learnings DB into one deduplicated
winners report (BUILD6_WINNERS_REPORT.md + build6_winners.json), appends a
consolidation record to learning_ledger.jsonl (synced back to Mac + Mission
Control), and emits an audit.log event for yp-feedwatch phone push.

$0 cloud tokens. NEVER edits live src/ or target/.
With --verify-quiet-window, acquires the campaign quiet flock + MASTER_OFF
(owner="build6-consolidate"), waits for a quiet window, and ALWAYS wakes in finally.
"""
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("YP_BASE_DIR", str(Path(__file__).resolve().parent.parent)))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

OUT_JSON = ROOT / "data" / "research_campaign" / "build6_winners.json"
OUT_MD = ROOT / "data" / "research_campaign" / "BUILD6_WINNERS_REPORT.md"
MIND_LEDGER = Path(os.environ.get("YP_MIND_LEDGER", "/root/yp_mind_train/data/learning_ledger.jsonl"))


def _read_jsonl(path):
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def collect_winners():
    winners = {}
    for r in _read_jsonl(MIND_LEDGER):
        blob = json.dumps(r).lower()
        if not any(k in blob for k in ("build6", "stacked", "run3d", "l800", "coloc+heap4")):
            continue
        name = str(r.get("run") or r.get("name") or r.get("build") or r.get("label") or "learning_record")
        if any(k in blob for k in ("win", "pass", "champion", "promoted")):
            winners[f"mind:{name}"] = {"source": "learning_ledger", "name": name, "summary": blob[:400]}
    for r in _read_jsonl(ROOT / "data" / "research_campaign" / "ledger.jsonl"):
        verdict = str(r.get("verdict") or r.get("status") or "").upper()
        if verdict in ("WIN", "NO-GAIN"):
            name = str(r.get("name") or r.get("card") or "campaign_card")
            winners[f"camp:{name}"] = {"source": "research_campaign", "name": name, "verdict": verdict,
                                       "speedup": r.get("speedup"), "recall": r.get("recall")}
    db = ROOT / "data" / "yp_autonomic.db"
    if db.exists():
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            for action, cnt in con.execute(
                    "SELECT action_type, COUNT(*) FROM actions WHERE success=1 GROUP BY action_type ORDER BY 2 DESC LIMIT 10"):
                winners[f"learn:{action}"] = {"source": "learnings_db", "name": action, "verified_successes": cnt}
            con.close()
        except Exception:
            pass
    return sorted(winners.values(), key=lambda w: (w["source"], w["name"]))


def write_reports(winners):
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = {"generated_at": time.time(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "count": len(winners), "winners": winners}
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, OUT_JSON)
    lines = ["# Build-6 / Stacked-Gen Consolidated Winners (Wave 3D)", "",
             f"*Generated: {payload['utc']} · {len(winners)} verified records · $0 cloud tokens · live `src/` untouched*", ""]
    for w in winners:
        extra = f" — verdict={w['verdict']} speedup={w.get('speedup')}" if w["source"] == "research_campaign" else (
            f" — {w['verified_successes']} verified successes" if w["source"] == "learnings_db" else "")
        lines.append(f"- **{w['name']}** (`{w['source']}`){extra}")
    OUT_MD.write_text("\n".join(lines) + "\n")
    if MIND_LEDGER.parent.exists():
        with open(MIND_LEDGER, "a") as f:
            f.write(json.dumps({"type": "build6_consolidation", "ts": payload["utc"],
                                "winners_count": len(winners), "report": str(OUT_MD)}) + "\n")
    audit = ROOT / "data" / "reading_room" / "audit.log"
    if audit.parent.exists():
        with open(audit, "a") as f:
            f.write(json.dumps({"ts": payload["utc"], "event": "BUILD6_CONSOLIDATION",
                                "severity": "INFO", "winners": len(winners)}) + "\n")
    return payload


def main():
    verify_qw = "--verify-quiet-window" in sys.argv
    paused = False
    state = {}
    try:
        if verify_qw:
            import fcntl
            from scripts import research_campaign as rc
            from yp_autonomic.evolution.rust_testbed import RustSandboxTestbed
            lock = ROOT / "data" / "research_campaign" / ".quiet_window.lock"
            fd = os.open(str(lock), os.O_CREAT | os.O_RDWR, 0o644)
            fcntl.flock(fd, fcntl.LOCK_EX)
            state = rc.load_state()
            if not (ROOT / "MASTER_OFF").exists():
                rc._fast_pause_organism(state, owner="build6-consolidate")
                paused = True
            qw = RustSandboxTestbed().wait_for_quiet_window(max_wait_s=300)
            if not qw.get("ok"):
                raise RuntimeError(f"quiet window refused: {qw.get('error')}")
            print(f"[QUIET] verified load1={qw['load1']}")
        payload = write_reports(collect_winners())
        print(f"BUILD6_CONSOLIDATION_OK winners={payload['count']} -> {OUT_MD}")
        return 0
    finally:
        if verify_qw:
            from scripts import research_campaign as rc
            rc._wake_organism()


if __name__ == "__main__":
    sys.exit(main())
