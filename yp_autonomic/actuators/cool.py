"""Thermal cooling actuator — throttle down to reduce heat."""

import logging
from typing import Dict, Any
from yp_autonomic.actuators import Actuator

logger = logging.getLogger("yp.autonomic.actuators.cool")


class CoolActuator(Actuator):
    """Respond to temperature / thermal_throttle by increasing sleep intervals."""

    def __init__(self):
        self.name = "cool"
        self._original_interval = None

    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        severity = context.get("severity", "MEDIUM")
        reason = context.get("reason", "temperature")
        agent = context.get("agent")
        logger.warning(f"[COOL] Triggered: {reason} (severity={severity})")

        # Increase adaptive sleep
        if agent and hasattr(agent, "adaptive_sleep_sec"):
            self._original_interval = agent.adaptive_sleep_sec
            new_interval = min(agent.adaptive_sleep_sec * 2, 30.0)
            agent.adaptive_sleep_sec = new_interval
            logger.info(f"[COOL] adaptive_sleep_sec: {self._original_interval:.1f}s → {new_interval:.1f}s")

        # Pause non-critical sensors briefly
        if agent and hasattr(agent, "_skip_sensor_cycles"):
            agent._skip_sensor_cycles = max(agent._skip_sensor_cycles, 3)
            logger.info("[COOL] Sensor skip cycles set to 3")

        return {
            "success": True,
            "action": "cool",
            "new_sleep_sec": agent.adaptive_sleep_sec if agent else None,
            "severity": severity,
        }
