"""
🔮 Predictive Preemption — Phase 6A Immune System
Anticipates resource exhaustion and throttles before it happens.
"""
import os
import time
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger("yp.autonomic.immune.preemption")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))
PREEMPTION_STATE_PATH = BASE_DIR / ".phoenix_state" / "preemption_state.json"
PREEMPTION_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)


class PredictivePreemption:
    """Predicts resource exhaustion and pre-emptively throttles."""

    def __init__(self):
        self._sensor_history: Dict[str, list] = {}
        self._window_size = 10

    def start(self):
        logger.info("🔮 PredictivePreemption started")

    def stop(self):
        logger.info("🔮 PredictivePreemption stopped")

    def record_sensor_findings(self, sensor_name: str, count: int):
        """Record sensor output rate for trend analysis."""
        if sensor_name not in self._sensor_history:
            self._sensor_history[sensor_name] = []
        self._sensor_history[sensor_name].append((time.time(), count))
        self._sensor_history[sensor_name] = self._sensor_history[sensor_name][-self._window_size:]

    def predict(self, cpu_percent: float, memory_percent: float, disk_percent: float) -> Optional[Dict[str, Any]]:
        """Predict if resources will exhaust within 10 minutes."""
        level = None
        actions = {}

        if memory_percent > 90:
            level = "critical"
            actions = {
                "extend_sensor_interval_multiplier": 3.0,
                "pause_experience_extractor_seconds": 600,
                "trigger_reflex_cpu_critical": True,
            }
        elif memory_percent > 80:
            level = "heavy"
            actions = {
                "extend_sensor_interval_multiplier": 2.0,
                "pause_experience_extractor_seconds": 300,
            }
        elif cpu_percent > 85 and memory_percent > 75:
            level = "moderate"
            actions = {
                "extend_sensor_interval_multiplier": 1.5,
                "pause_experience_extractor_seconds": 180,
            }

        if level:
            state = {
                "level": level,
                "actions": actions,
                "triggered_at": time.time(),
                "predicted_cpu": cpu_percent,
                "predicted_memory": memory_percent,
                "predicted_disk": disk_percent,
            }
            try:
                tmp = PREEMPTION_STATE_PATH.with_suffix(".tmp")
                tmp.write_text(json.dumps(state))
                tmp.rename(PREEMPTION_STATE_PATH)
                logger.warning(f"🔮 PredictivePreemption [{level}]: {actions}")
                return state
            except Exception as e:
                logger.error(f"Preemption write failed: {e}")
        return None

    def read_and_clear(self) -> Optional[Dict[str, Any]]:
        if not PREEMPTION_STATE_PATH.exists():
            return None
        try:
            state = json.loads(PREEMPTION_STATE_PATH.read_text())
            pause_sec = state.get("actions", {}).get("pause_experience_extractor_seconds", 0)
            if time.time() - state.get("triggered_at", 0) > pause_sec:
                PREEMPTION_STATE_PATH.unlink()
            return state
        except Exception as e:
            logger.debug(f"Preemption read failed: {e}")
            return None
