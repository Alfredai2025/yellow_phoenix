"""Cortex-facing self-modification sandbox wrapper (Phase 5)."""
import logging
from pathlib import Path
from typing import Dict, Any, List

logger = logging.getLogger("yp.autonomic.cortex.sandbox")


class SelfModificationSandbox:
    """Approve or reject event-driven code changes based on allowed module paths."""

    def __init__(self, allowed_modules: List[str] = None):
        self.allowed_modules = allowed_modules or []

    def evaluate(self, event: Dict[str, Any]) -> Dict[str, Any]:
        path = event.get("path", "")
        if not path.endswith(".py"):
            return {"approved": False, "reason": "Not a Python file"}
        path_lower = path.lower()
        allowed = any(str(m).lower() in path_lower for m in self.allowed_modules)
        if allowed:
            return {"approved": True, "path": path}
        return {"approved": False, "reason": f"Module not in allowed list: {self.allowed_modules}"}
