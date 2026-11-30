"""
🪞 Yellow Phoenix Meta-Cognitive Review
Rule-based self-reflection before execution.
"""
import time
import logging
from typing import Dict, Any, Tuple
from datetime import datetime, timedelta

from yp_autonomic.memory import _get_conn

logger = logging.getLogger("yp.autonomic.meta_review")

_DANGEROUS_ACTIONS = {"apply_patch", "halt_ingestion", "retrain_model"}


class MetaReview:
    """Reviews decisions for flapping, spam, and known bad patterns."""

    def __init__(self):
        pass

    def review(self, action_type: str, target: str, reasoning: str) -> Dict[str, Any]:
        score = 100
        findings = []
        is_dangerous = action_type in _DANGEROUS_ACTIONS

        flap = self._check_flapping(action_type, target)
        if flap:
            score -= 30
            findings.append(flap)

        spam = self._check_spam(action_type, target)
        if spam:
            score -= 20
            findings.append(spam)

        if is_dangerous and len(reasoning) < 20:
            score -= 25
            findings.append("Dangerous action with insufficient reasoning")

        if action_type in ("heal", "consolidate"):
            last_fail = self._check_last_failure(action_type, target)
            if last_fail:
                score -= 20
                findings.append(last_fail)

        grade = "A" if score >= 90 else "B" if score >= 80 else "C" if score >= 70 else "D" if score >= 60 else "F"
        return {
            "score": max(0, score),
            "grade": grade,
            "findings": findings,
            "dangerous_action": is_dangerous,
        }

    def _check_flapping(self, action_type: str, target: str) -> str:
        try:
            cutoff = (datetime.now() - timedelta(minutes=5)).isoformat()
            with _get_conn() as conn:
                count = conn.execute(
                    "SELECT COUNT(*) FROM actions WHERE action_type = ? AND target = ? AND timestamp > ?",
                    (action_type, target, cutoff),
                ).fetchone()[0]
            if count >= 2:
                return f"Flapping detected: {count} {action_type} actions on {target} in last 5 min"
        except Exception:
            pass
        return ""

    def _check_spam(self, action_type: str, target: str) -> str:
        try:
            cutoff = (datetime.now() - timedelta(hours=1)).isoformat()
            with _get_conn() as conn:
                count = conn.execute(
                    "SELECT COUNT(*) FROM actions WHERE action_type = ? AND target = ? AND timestamp > ?",
                    (action_type, target, cutoff),
                ).fetchone()[0]
            if count >= 3:
                return f"Spam detected: {count} {action_type} actions on {target} in last hour"
        except Exception:
            pass
        return ""

    def _check_last_failure(self, action_type: str, target: str) -> str:
        try:
            with _get_conn() as conn:
                row = conn.execute(
                    "SELECT success, error FROM actions WHERE action_type = ? AND target = ? ORDER BY timestamp DESC LIMIT 1",
                    (action_type, target),
                ).fetchone()
            if row and not row["success"]:
                return f"Last {action_type} on {target} failed: {row['error'][:50]}"
        except Exception:
            pass
        return ""


def meta_review_decision(action_type: str, target: str, reasoning: str, block_threshold: int = 40) -> Tuple[bool, Dict[str, Any]]:
    """Returns (allowed, review_result)."""
    reviewer = MetaReview()
    review = reviewer.review(action_type, target, reasoning)
    score = review["score"]
    is_dangerous = review["dangerous_action"]
    threshold = 60 if is_dangerous else block_threshold

    logger.info(
        f"MetaReview: {action_type} on {target} score={score}/100 (grade={review['grade']}, "
        f"findings={len(review['findings'])}, dangerous={is_dangerous}, threshold={threshold})"
    )

    if score < threshold:
        logger.warning(f"MetaReview BLOCKED {action_type} on {target}: score={score} < {threshold}")
        return False, review

    if score < 70:
        logger.warning(f"MetaReview ALLOWED with WARNINGS: {action_type} on {target} (score={score})")
    return True, review


def grade_action(action: dict, result: dict) -> str:
    """Return a letter grade for an executed action based on MetaReview rules."""
    action_type = action.get("type", "unknown")
    target = action.get("target", "unknown")
    reasoning = result.get("message", "") if result else ""
    review = MetaReview().review(action_type, target, reasoning)
    return review.get("grade", "C")
