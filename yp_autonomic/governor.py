"""
🔮 Yellow Phoenix Safety Governor
Executive oversight: veto/escalate/allow based on 24h failure history.
"""
import time
import logging
from typing import Dict, Any
from datetime import datetime, timedelta

from yp_autonomic.memory import _get_conn

logger = logging.getLogger("yp.autonomic.governor")

_CRITICAL_ACTIONS = {"halt_ingestion", "apply_patch"}


class GovernanceDecision:
    def __init__(self, action_type: str, verdict: str, confidence: float, reasoning: str):
        self.action_type = action_type
        self.verdict = verdict
        self.confidence = confidence
        self.reasoning = reasoning
        self.timestamp = time.time()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_type": self.action_type,
            "verdict": self.verdict,
            "confidence": round(self.confidence, 2),
            "reasoning": self.reasoning,
            "timestamp": datetime.fromtimestamp(self.timestamp).isoformat(),
        }


class SafetyGovernor:
    """Simplified CrystalGovernor for YP."""

    def __init__(self, memory):
        self.memory = memory
        self._veto_count = 0
        self._veto_window_start = time.time()
        self._veto_hourly_limit = 5

    def govern_decision(self, action_type: str, target: str, finding: Dict[str, Any]) -> GovernanceDecision:
        if action_type not in {"kill", "restart", "clean", "halt_ingestion", "heal", "consolidate", "retrain_model", "apply_patch", "auto_remediate_patch"}:
            return GovernanceDecision(action_type, "allow", 0.0, "Action not under governance")

        now = time.time()
        if now - self._veto_window_start >= 3600:
            self._veto_window_start = now
            self._veto_count = 0
        if self._veto_count >= self._veto_hourly_limit:
            return GovernanceDecision(action_type, "allow", 0.0, "Veto rate limit reached — defaulting to allow")

        if action_type in _CRITICAL_ACTIONS:
            return GovernanceDecision(
                action_type, "escalate", 0.95,
                f"Critical action '{action_type}' requires operator approval"
            )

        historical = self._query_history(action_type, target)
        failure_rate = historical.get("failure_rate", 0.0)
        attempts = historical.get("attempts", 0)

        if failure_rate > 0.8 and attempts >= 3:
            self._veto_count += 1
            return GovernanceDecision(
                action_type, "veto", 0.85,
                f"Historical failure rate {failure_rate:.0%} for {action_type} on {target} ({attempts} attempts). Vetoed."
            )

        if attempts > 0 and failure_rate > 0.5:
            return GovernanceDecision(
                action_type, "escalate", 0.7,
                f"Elevated failure rate {failure_rate:.0%} — escalating for review"
            )

        return GovernanceDecision(
            action_type, "allow", 0.7,
            "No adverse historical patterns detected. Governor approves."
        )

    def _query_history(self, action_type: str, target: str) -> Dict[str, Any]:
        try:
            cutoff = (datetime.now() - timedelta(hours=24)).isoformat()
            with _get_conn() as conn:
                rows = conn.execute(
                    "SELECT success, error FROM actions WHERE action_type = ? AND target = ? AND timestamp >= ?",
                    (action_type, target, cutoff),
                ).fetchall()
            if not rows:
                return {"failure_rate": 0.0, "attempts": 0}
            failures = sum(1 for r in rows if not r["success"])
            attempts = len(rows)
            return {
                "failure_rate": failures / attempts,
                "attempts": attempts,
            }
        except Exception as e:
            logger.debug(f"History query failed: {e}")
            return {"failure_rate": 0.0, "attempts": 0}
