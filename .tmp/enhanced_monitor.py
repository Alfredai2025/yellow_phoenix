# Copyright (C) 2026 Marc John Sawyer
# SPDX-License-Identifier: AGPL-3.0-or-later

#!/usr/bin/env python3
"""Enhanced 15-min soak monitor (Python version)."""

import os
import re
import sys
import time
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yp_autonomic.trend_monitor import TrendMonitor

LOG_DIR = Path("logs/soak")
BASELINE_PATH = LOG_DIR / "monitor_baseline.json"
DURATION = 900
POLL_INTERVAL = 10
TREND_INTERVAL = 60


def find_log():
    logs = sorted(LOG_DIR.glob("autonomic_*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    return logs[0] if logs else None


def find_soak_pid():
    try:
        pid = int(Path(".pid_yp_autonomic").read_text().strip())
        if os.kill(pid, 0) is None:
            return pid
    except Exception:
        pass
    return None


def count_patterns(path):
    text = path.read_text(errors="ignore") if path.exists() else ""
    lines = text.splitlines()
    return {
        "rag_any": sum(1 for l in lines if "SemanticMemory" in l),
        "rag_cold": sum(1 for l in lines if "RAG cold-start complete" in l),
        "rag_fail": sum(1 for l in lines if "RAG query failed" in l),
        "court_block": sum(1 for l in lines if "COURT BLOCKED" in l),
        "court_restart_block": sum(
            1 for l in lines
            if "COURT BLOCKED" in l and "restart" in l.lower() and "severity" in l.lower()
        ),
        "court_pass": sum(1 for l in lines if "Court validation passed" in l),
        "causal_chain": sum(1 for l in lines if "causal chain" in l),
        "causal_update": sum(1 for l in lines if "Causal update" in l),
        "errors": sum(1 for l in lines if re.search(r"ERROR|Traceback|Exception", l)),
    }


def stability_score(counts, elapsed):
    score = 100
    if counts["rag_fail"] > 0:
        score -= counts["rag_fail"] * 15
    if counts["errors"] > 0:
        score -= counts["errors"] * 25
    other_blocks = counts["court_block"] - counts["court_restart_block"]
    if other_blocks > 3:
        score -= (other_blocks - 3) * 10
    if counts["causal_chain"] == 0 and elapsed > 300:
        score -= 10
    return max(0, score)


def main():
    log_path = find_log()
    pid = find_soak_pid()
    print(f"Monitoring soak PID={pid} log={log_path}")
    if not log_path:
        print("ERROR: no autonomic log found")
        sys.exit(1)
    if pid is None:
        print("ERROR: soak not running")
        sys.exit(1)

    monitor = TrendMonitor(baseline_path=str(BASELINE_PATH))
    start = time.time()
    last_trend = -1
    first_cold = 0
    status_symbol = "✓"

    while True:
        now = time.time()
        elapsed = int(now - start)
        if elapsed >= DURATION:
            break

        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            print(f"\n[{elapsed}s] FATAL: Soak process died!")
            sys.exit(1)

        counts = count_patterns(log_path)
        if counts["rag_cold"] > 0 and first_cold == 0:
            first_cold = elapsed

        score = stability_score(counts, elapsed)
        status_symbol = "✓" if score >= 90 else ("⚠" if score >= 70 else "✗")

        print(
            f"\r[{elapsed:3d}s] RAGcold:{first_cold:3d}s|Err:{counts['errors']}|"
            f"Court:{counts['court_restart_block']}/{counts['court_block']}|"
            f"Causal:{counts['causal_chain']}/{counts['causal_update']}|"
            f"Score:{score}/100 {status_symbol}",
            end="",
            flush=True,
        )

        if elapsed % TREND_INTERVAL == 0 and elapsed > 0 and elapsed != last_trend:
            last_trend = elapsed
            monitor.ingest(
                {
                    "rag_ok": counts["rag_any"],
                    "court_blocks": counts["court_block"],
                    "court_passes": counts["court_pass"],
                    "causal_chains": counts["causal_chain"],
                    "errors": counts["errors"],
                    "stability": score,
                }
            )
            bscore, verdict = monitor.score()
            recs = monitor.diagnose()
            print(f"\n[DIAG] Score:{bscore} Verdict:{verdict}")
            for r in recs[:3]:
                print(f"  → {r}")
            for key in ["rag_ok", "causal_chains", "errors"]:
                slope, direction = monitor.trend(key, 300)
                if direction != "flat":
                    print(f"  📈 {key}: {direction} ({slope:+.2f}/min)")
            c1 = monitor.correlate("rag_ok", "court_blocks", 120)
            c2 = monitor.correlate("causal_chains", "stability", 120)
            if abs(c1) > 0.3:
                print(f"  🔗 RAG↔Court correlation: {c1:.2f}")
            if abs(c2) > 0.3:
                print(f"  🔗 Causal↔Stability correlation: {c2:.2f}")

        time.sleep(POLL_INTERVAL)

    # Final report
    final_counts = count_patterns(log_path)
    final_score = stability_score(final_counts, DURATION)
    print("\n")
    print("=== FINAL 15-MIN INTELLIGENCE REPORT ===")
    print(f"RAG cold-start: {first_cold}s (expect <60s)")
    print(f"RAG failures: {final_counts['rag_fail']} (expect 0)")
    print(f"Court blocks (restart/low-sev): {final_counts['court_restart_block']} (expect >0)")
    print(f"Court blocks (other): {final_counts['court_block'] - final_counts['court_restart_block']} (expect <3)")
    print(f"Causal chains: {final_counts['causal_chain']} (expect >0 after 5min)")
    print(f"Causal updates: {final_counts['causal_update']} (expect >0)")
    print(f"Errors: {final_counts['errors']} (expect 0)")
    print(f"STABILITY SCORE: {final_score}/100")

    monitor.ingest(
        {
            "rag_ok": final_counts["rag_any"],
            "court_blocks": final_counts["court_block"],
            "court_passes": final_counts["court_pass"],
            "causal_chains": final_counts["causal_chain"],
            "errors": final_counts["errors"],
            "stability": final_score,
        }
    )
    bscore, verdict = monitor.score()
    recs = monitor.diagnose()
    print(f"\nTrendMonitor Verdict: {verdict} (Score {bscore})")
    for r in recs[:5]:
        print(f"  → {r}")
    if verdict == "STABLE":
        if monitor.commit_baseline():
            print("Baseline saved for next run.")

    print("")
    if final_score >= 85 and final_counts["errors"] == 0:
        print(">>> VERDICT: STABLE — paste Phase 1 build block")
    elif final_score >= 70 and final_counts["errors"] == 0:
        print(">>> VERDICT: MARGINAL — investigate diagnostics above, then decide")
    else:
        print(">>> VERDICT: UNSTABLE — rollback recommended")
        print("Rollback: git checkout yp_autonomic/agent.py && git checkout yp_autonomic/semantic_memory.py && git checkout yp_autonomic/cortex/causal.py && kill <soak_pid>")

    print("\nLast 10 log lines:")
    lines = log_path.read_text(errors="ignore").splitlines()
    for l in lines[-10:]:
        print(l)


if __name__ == "__main__":
    main()
