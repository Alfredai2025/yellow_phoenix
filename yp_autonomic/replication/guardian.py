
"""Guardian — safety escalation and auto-remediation.

Monitors proposals and applies safe auto-remediations.
Escalates unsafe mutations to human review.
Adapted from red-phoenix SafetyGuardian.
"""
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

@dataclass
class RemediationAction:
    action_type: str
    target: str
    reason: str
    timestamp: datetime = field(default_factory=datetime.utcnow)

class Guardian:
    """Safety gate for mutation proposals."""

    def __init__(self, yp_root: str | None = None):
        self.yp_root = Path(yp_root) if yp_root else Path.home() / "yellow_phoenix"
        self._actions: list[RemediationAction] = []
        self._last_clear = 0.0

    def review_proposal(self, proposal: dict[str, Any]) -> str:
        """Review a mutation proposal. Returns: auto / queue / reject."""
        risk = proposal.get("risk_score", 0.5)
        mutation_type = proposal.get("mutation_type", "unknown")

        # Auto-approve low-risk optimizations
        if risk < 0.25 and mutation_type == "optimize":
            return "auto"

        # Queue medium-risk for human review
        if risk < 0.7:
            return "queue"

        # Reject high-risk architecture changes without token
        token_path = self.yp_root / "data" / "mutation_token.txt"
        if mutation_type == "architecture" and not token_path.exists():
            return "reject"

        return "queue"

    def apply_safe_remediation(self):
        """Apply safe housekeeping actions."""
        actions = []
        now = time.time()

        # Clear stale rate-limit entries every 7 days
        if now - self._last_clear > 604800:
            actions.append(RemediationAction("clear_rate_limits", "prevention", "Weekly cleanup"))
            self._last_clear = now

        # Archive old proposals
        db = self.yp_root / "data" / "mutation_proposals.db"
        if db.exists():
            conn = sqlite3.connect(str(db))
            conn.execute("UPDATE proposals SET status='archived' WHERE status='rejected' AND created_at < ?", (now - 2592000,))
            conn.commit()
            conn.close()

        self._actions.extend(actions)
        return actions

    def health_snapshot(self) -> dict[str, Any]:
        return {
            "timestamp": datetime.utcnow().isoformat(),
            "pending_reviews": 0,
            "last_remediation": self._actions[-1].timestamp.isoformat() if self._actions else None,
        }
