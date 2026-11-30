"""PredictivePreemption — causal-aware failure prediction for the immune layer."""

import logging
import time
from typing import Dict, List, Optional

logger = logging.getLogger("yp.autonomic.immune.predictive")


class PredictivePreemption:
    """Predict failures before they happen using causal chains and sensor trends."""

    def __init__(self, causal_engine=None, enterprise=None, threshold: float = 0.25):
        self.causal = causal_engine
        self.enterprise = enterprise
        self.threshold = threshold
        self._preempt_history: List[dict] = []
        self._last_readings: Dict[str, dict] = {}

    def ingest(self, sensor_name: str, reading: dict):
        """Store latest reading from a sensor."""
        self._last_readings[sensor_name] = {
            "ts": time.time(),
            "severity": reading.get("severity", "LOW"),
            "message": reading.get("message", ""),
            "category": reading.get("category", "unknown"),
        }

    def predict(self) -> List[dict]:
        """Return list of pre-emptive actions recommended now."""
        actions = []
        now = time.time()

        for sensor_name, reading in self._last_readings.items():
            if now - reading["ts"] > 300:
                continue

            severity = reading["severity"]
            if severity not in ("MEDIUM", "HIGH", "CRITICAL"):
                continue

            # Causal prediction
            if self.causal and hasattr(self.causal, "predict_next"):
                predicted = self.causal.predict_next(sensor_name, min_score=0.15)
                for effect in predicted:
                    effect_name = effect.split()[0] if " " in effect else effect
                    try:
                        score_part = effect[effect.find("(")+1:effect.find(")")] if "(" in effect else "0.0"
                        score = float(score_part.split("=")[1]) if "=" in score_part else 0.0
                    except Exception:
                        score = 0.0

                    if score < self.threshold:
                        continue

                    action_type = self._map_effect_to_action(effect_name)
                    if action_type:
                        actions.append({
                            "type": action_type,
                            "target": effect_name,
                            "reason": f"Predicted {effect_name} from {sensor_name} (score={score:.2f})",
                            "source_sensor": sensor_name,
                            "confidence": min(score + 0.15, 0.95),
                            "reading": reading,
                        })

            # Enterprise failure trend
            if self.enterprise and hasattr(self.enterprise, "state"):
                scores = self.enterprise.state.get("sensor_scores", {})
                sdata = scores.get(sensor_name, {})
                if sdata.get("failures", 0) >= 2:
                    actions.append({
                        "type": "notify",
                        "target": "admin",
                        "reason": f"{sensor_name} has {sdata['failures']} recent failures",
                        "source_sensor": sensor_name,
                        "confidence": 0.65,
                        "reading": reading,
                    })

        # Deduplicate by (type, target)
        seen = set()
        unique = []
        for a in actions:
            key = (a["type"], a["target"])
            if key not in seen:
                seen.add(key)
                unique.append(a)
        return unique

    def _map_effect_to_action(self, effect: str) -> Optional[str]:
        mapping = {
            # Generic causal effects
            "temperature": "cool",
            "thermal_throttle": "cool",
            "memory_pressure": "release_memory",
            "oom_risk": "release_memory",
            "api_timeout": "restart",
            "error_rate": "restart",
            "disk_pressure": "clean_disk",
            # Real sensor names -> direct action
            "service_health": "notify",
            "wiring_health": "restart_bridge",
            "resource_pressure": "release_memory",
            "query_load": "notify",
            "circuit_open": "restart",
            "database_health": "restart",
            "predictor_health": "notify",
            "module_discovery": "notify",
            "growth_engine": "notify",
            "experiment_actuator": "notify",
        }
        return mapping.get(effect)

    def record(self, action: dict, success: bool):
        self._preempt_history.append({
            "ts": time.time(),
            "action": action,
            "success": success,
        })
        logger.info(f"Pre-empt record: {action['type']} on {action['target']} = {'OK' if success else 'FAIL'}")

    def stats(self) -> dict:
        total = len(self._preempt_history)
        if total == 0:
            return {"total": 0, "success_rate": 0.0}
        ok = sum(1 for h in self._preempt_history if h["success"])
        return {"total": total, "success_rate": ok / total}


# Compatibility alias for importers that want a distinct new predictor.
CausalPredictivePreemption = PredictivePreemption
