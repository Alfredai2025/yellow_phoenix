"""
Throttle Actuator
Reduces soak sensor frequency when query load is high.
"""
import json
import os
import time
import logging
from pathlib import Path
from typing import Dict, Any

from yp_autonomic.actuators import Actuator

logger = logging.getLogger("yp.autonomic.actuators.throttle")

BASE = Path(os.getenv("YP_BASE_DIR", str(Path.home() / "yellow_phoenix")))

# Sensors that can be safely throttled under load (seconds)
THROTTLEABLE = {
    "module_discovery": 3600,   # 1 hour
    "wiring_health": 300,       # 5 min
    "geometric_health": 300,    # 5 min
    "database_health": 120,     # 2 min
    "growth": 600,              # 10 min
    "improvement": 600,
    "encoder_drift": 300,
}

THROTTLE_WINDOW_SECONDS = 60


class ThrottleActuator(Actuator):
    name = "throttle"

    def execute(self, target: str, context: Dict[str, Any]) -> Dict[str, Any]:
        action_type = context.get("action_type", "unknown")
        if action_type != "throttle":
            return {"success": False, "error": f"Unknown throttle action: {action_type}"}

        config_path = BASE / "data" / "soak_throttle.json"
        config = {
            "throttled_at": time.time(),
            "reason": context.get("message", "high query load"),
            "intervals": THROTTLEABLE,
            "window_seconds": THROTTLE_WINDOW_SECONDS,
        }

        try:
            config_path.write_text(json.dumps(config, indent=2))
            logger.info(f"Soak throttled: {config['reason']}")
            return {
                "success": True,
                "message": f"Soak throttled: {config['reason']}",
                "throttled_sensors": list(THROTTLEABLE.keys()),
            }
        except Exception as e:
            logger.error(f"Failed to write throttle config: {e}")
            return {"success": False, "error": str(e), "escalate": "notify"}
