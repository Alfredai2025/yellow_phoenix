"""
🔧 Notify Actuator
Log alerts and write to operator notification file.
"""
import os
import time
import logging
from pathlib import Path
from typing import Dict, Any

from yp_autonomic.actuators import Actuator

logger = logging.getLogger("yp.autonomic.actuators.notify")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))


class NotifyActuator(Actuator):
    name = "notify"

    def __init__(self):
        self._inbox_path = BASE_DIR / "data" / "operator_inbox.txt"
        self._inbox_path.parent.mkdir(parents=True, exist_ok=True)
        self._cooldown: Dict[str, float] = {}
        self._COOLDOWN_SECONDS = 3600

    def execute(self, target: str, context: Dict[str, Any]) -> Dict[str, Any]:
        action_type = context.get("action_type", "unknown")
        severity = context.get("severity", "INFO")
        message = context.get("message", f"Notification: {action_type} on {target}")

        prefix = target.split(":")[0].strip() if ":" in target else target
        now = time.time()
        last = self._cooldown.get(prefix, 0)
        if severity != "CRITICAL" and now - last < self._COOLDOWN_SECONDS:
            return {"success": True, "message": "Notification rate-limited (cooldown)", "skipped": True}
        self._cooldown[prefix] = now

        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] [{severity}] {action_type} on {target}: {message}\n"
        try:
            with open(self._inbox_path, "a") as f:
                f.write(line)
        except Exception as e:
            logger.warning(f"Could not write to inbox: {e}")

        log_func = logger.critical if severity == "CRITICAL" else logger.error if severity == "HIGH" else logger.warning if severity == "MEDIUM" else logger.info
        log_func(f"[NOTIFY] {action_type} on {target}: {message}")

        return {
            "success": True,
            "message": f"Notification logged: {action_type} on {target}",
            "inbox": str(self._inbox_path),
            "severity": severity,
        }
