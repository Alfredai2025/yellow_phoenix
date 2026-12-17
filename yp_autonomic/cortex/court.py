"""Brain Validation Layer — lightweight court before actuator execution."""

import logging
from dataclasses import dataclass
from typing import Dict, Optional

logger = logging.getLogger("yp.autonomic.court")


def _repeat_breaker(action_type: str, target: str) -> bool:
    """Return True if the latest 5 court-ledger entries for this action/target are failures."""
    try:
        import os as _os
        import sqlite3 as _sq
        _base = _os.environ.get("YP_BASE_DIR") or _os.path.abspath(_os.path.join(
            _os.path.dirname(__file__), "..", ".."))
        _db = _os.path.join(_base, "data", "yp_autonomic.db")
        _con = _sq.connect("file:" + _db + "?mode=ro", uri=True)
        try:
            rows = _con.execute(
                "SELECT error FROM actions WHERE action_type=? AND target=? "
                "ORDER BY timestamp DESC LIMIT 5",
                (action_type, target)).fetchall()
        finally:
            _con.close()
        if len(rows) < 5:
            return False
        return all(r[0] is not None and str(r[0]).strip() != "" for r in rows)
    except Exception:
        return False


@dataclass
class Verdict:
    passed: bool
    reason: str
    confidence: float


class Court:
    """Second-opinion validator for autonomic decisions.

    Lightweight rule-based gate. No heavy inference.
    """

    def __init__(self, enterprise=None):
        self.enterprise = enterprise
        self.challenge_count = 0
        self.block_count = 0

    def validate(self, decision) -> Verdict:
        """Validate a decision before actuator execution."""
        action_type = getattr(decision, "action_type", "unknown")
        target = getattr(decision, "target", "unknown")
        context = getattr(decision, "context", {}) or {}

        # 2026-12-16 Option C (user ruling: "Turn clean_disk auto-run OFF completely — manual cleanup by me + you only"):
        # Hard-block ALL autonomous file-cleanup actions at the Court boundary, regardless of caller
        # (RuleBasedCortex, PredictivePreemption, or direct Decision construction).
        if action_type in ("clean_disk", "clean"):
            self.block_count += 1
            logger.warning(f"[COURT] MANUAL-ONLY BLOCK: {action_type} on {target} denied (Option C: human cleanup only)")
            return Verdict(False, f"Option C manual-only: '{action_type}' blocked (human cleanup only)", 0.0)

        # Repeat breaker: deny if the latest 5 ledger entries for this action/target
        # are all failures — cuts failure loops at the gate.
        if _repeat_breaker(action_type, target):
            logger.warning(f"court: repeat_breaker {target} (n>=5)")
            return Verdict(False, f"court: repeat_breaker {target} (n>=5)", 0.0)

        # Rule 1: Destructive actions need evidence
        destructive = ("restart", "stop", "kill", "delete", "rollback", "patch")
        if action_type in destructive:
            evidence = (
                context.get("rag_context", "")
                or context.get("holographic_context", "")
                or context.get("holographic_resonance", "")
            )
            if not evidence or len(str(evidence)) < 50:
                self.block_count += 1
                # 2026-12-01 wolf-suppression (user word "fix all"): a sense that
                # keeps proposing the same evidence-less destructive action gets
                # suppressed loudly after 3 refusals in 7 days — stop re-litigating.
                try:
                    import os as _os, sqlite3 as _sq, time as _t
                    _base = _os.environ.get("YP_BASE_DIR") or _os.path.abspath(_os.path.join(
                        _os.path.dirname(__file__), "..", ".."))
                    _db = _os.path.join(_base, "data", "yp_autonomic.db")
                    _con = _sq.connect("file:" + _db + "?mode=ro", uri=True)
                    _since = _t.strftime("%Y-%m-%d %H:%M:%S", _t.gmtime(_t.time() - 7 * 86400))
                    _n = _con.execute(
                        "SELECT COUNT(*) FROM actions WHERE action_type=? AND target=? "
                        "AND error LIKE '%lacks evidence%' AND timestamp >= ?",
                        (action_type, target, _since)).fetchone()[0]
                    _con.close()
                    if _n >= 3:
                        logger.warning(f"[COURT] wolf-suppressed: {action_type} on {target} "
                                       f"({_n} evidence-less proposals this week)")
                        return Verdict(False,
                                       f"wolf-suppressed: {action_type} on {target} lacks evidence "
                                       f"repeatedly ({_n}x this week) — sensor must attach evidence",
                                       0.0)
                except Exception:
                    pass
                return Verdict(False, f"Destructive action '{action_type}' lacks evidence", 0.1)

        # Rule 2: HIGH severity needs human approval
        severity = context.get("severity", "LOW")
        if severity == "HIGH" and getattr(decision, "approved_by", "") == "system":
            self.challenge_count += 1
            return Verdict(False, "HIGH severity requires human approval", 0.2)

        # Rule 3: Auto-rewire needs sandbox success
        if action_type in ("auto_rewire", "auto_remediate_patch"):
            sandbox = context.get("sandbox_result", {})
            if not sandbox.get("success"):
                return Verdict(False, f"{action_type} blocked: sandbox failed", 0.1)

        # Default pass
        evidence = (
            context.get("rag_context", "")
            or context.get("holographic_context", "")
            or context.get("holographic_resonance", "")
        )
        sensor = context.get("sensor", "unknown")

        # Rule 1: No blind destructive actions without evidence
        destructive = ("restart", "stop", "kill", "delete", "rollback", "patch")
        if action_type in destructive and not evidence:
            self.block_count += 1
            logger.warning(f"Court BLOCKED: {action_type} on {target} — no evidence")
            return Verdict(
                False,
                f"Destructive action '{action_type}' blocked without RAG evidence",
                0.9,
            )

        # Rule 2: Restart requires CRITICAL severity
        if action_type == "restart" and severity != "CRITICAL":
            self.challenge_count += 1
            logger.warning(f"Court CHALLENGED: restart with severity={severity}")
            return Verdict(
                False,
                f"Restart blocked for non-critical severity ({severity})",
                0.85,
            )

        # Rule 3: Sensor failure threshold (if enterprise linked)
        if self.enterprise and hasattr(self.enterprise, "state"):
            scores = self.enterprise.state.get("sensor_scores", {})
            sensor_data = scores.get(sensor, {})
            failures = sensor_data.get("failures", 0)
            if failures >= 3:
                self.challenge_count += 1
                logger.warning(f"Court CHALLENGED: {sensor} has {failures} failures")
                return Verdict(
                    False,
                    f"Sensor {sensor} has {failures} recent failures",
                    0.8,
                )

        # Rule 4: Low confidence threshold
        confidence = context.get("confidence", 1.0)
        if confidence < 0.5:
            self.challenge_count += 1
            return Verdict(
                False,
                f"Decision confidence too low ({confidence:.2f})",
                0.75,
            )

        # Default: validation passed
        return Verdict(True, "Court validation passed", 0.95)
