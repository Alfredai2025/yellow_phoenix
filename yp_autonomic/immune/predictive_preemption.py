"""PredictivePreemption — causal-aware failure prediction for the immune layer."""

import logging
import os
import time
from typing import Dict, List, Optional

logger = logging.getLogger("yp.autonomic.immune.predictive")


class PredictivePreemption:
    """Predict failures before they happen using causal chains and sensor trends."""

    def __init__(self, causal_engine=None, enterprise=None, threshold: float = 0.25,
                 wiring_decay_threshold: int = 5, enable_wiring_decay: bool = True):
        self.causal = causal_engine
        self.enterprise = enterprise
        self.threshold = threshold
        self.wiring_decay_threshold = wiring_decay_threshold
        self.enable_wiring_decay = enable_wiring_decay
        self._preempt_history: List[dict] = []
        self._last_readings: Dict[str, dict] = {}
        self._wiring_stuck_counts: Dict[str, int] = {}
        # 2026-12-17 anti-spam (user "go on 1-3"): a stuck failures>=2 state used to emit
        # `notify/admin` EVERY 10s cycle (142 circuit-blocks/day). Alert on crossing / +step / cooldown.
        self._failure_alert_state: Dict[str, tuple] = {}
        self.failure_alert_cooldown_s = float(os.environ.get("YP_PREEMPT_ALERT_COOLDOWN_S", "21600"))
        self.failure_alert_step = int(os.environ.get("YP_PREEMPT_ALERT_STEP", "5"))

    def ingest(self, sensor_name: str, reading: dict):
        """Store latest reading from a sensor."""
        self._last_readings[sensor_name] = {
            "ts": time.time(),
            "severity": reading.get("severity", "LOW"),
            "message": reading.get("message", ""),
            "category": reading.get("category", "unknown"),
        }

    def _decay_wiring_health_edges(self):
        """Decay wiring_health causal links stuck at score 1.00 with no misses.

        DynamicCausalEngine stores CausalLink objects in `.links` (never `.edges`).
        Outcome-based: halve accumulated hits so score relaxes toward 0.5 unless
        fresh confirmations arrive, instead of snapping confidence to 0.
        """
        links = getattr(self.causal, "links", None) if self.causal else None
        if not isinstance(links, dict):
            return
        for key, link in links.items():
            effect = getattr(link, "effect_sensor", "")
            if "wiring_health" not in effect:
                continue
            if link.score() == 1.0 and link.hits > 0:
                count = self._wiring_stuck_counts.get(key, 0) + 1
                self._wiring_stuck_counts[key] = count
                if count >= self.wiring_decay_threshold:
                    link.hits = max(1, link.hits // 2)
                    link.misses += 1
                    logger.warning(
                        "Decayed wiring_health link %s (score 1.0 for %d checks) -> %.2f",
                        key, count, link.score(),
                    )
                    self._wiring_stuck_counts[key] = 0
            else:
                self._wiring_stuck_counts[key] = 0

    def predict(self) -> List[dict]:
        """Return list of pre-emptive actions recommended now."""
        if self.enable_wiring_decay:
            self._decay_wiring_health_edges()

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
                    # Fix A: never propose  on a sensor/effect name that is not a real service.
                    _RESTARTABLE = ("flask_api:5001", "api_down", "api_unresponsive", "yp_engine")
                    if action_type == "restart" and effect_name not in _RESTARTABLE and not (effect_name.startswith("yp-") and effect_name.endswith(".service")):
                        action_type = "notify"
                    if action_type:
                        actions.append({
                            "type": action_type,
                            "target": effect_name,
                            "reason": f"Predicted {effect_name} from {sensor_name} (score={score:.2f})",
                            "source_sensor": sensor_name,
                            "category": reading.get("category") or "preempt",
                            "confidence": min(score + 0.15, 0.95),
                            "reading": reading,
                        })

            # Enterprise failure trend (edge-triggered + cooldown, never every 10s cycle)
            if self.enterprise and hasattr(self.enterprise, "state"):
                scores = self.enterprise.state.get("sensor_scores", {})
                sdata = scores.get(sensor_name, {})
                fails = int(sdata.get("failures", 0) or 0)
                if fails >= 2:
                    last_f, last_ts = self._failure_alert_state.get(sensor_name, (0, 0.0))
                    if fails >= last_f + self.failure_alert_step or now - last_ts >= self.failure_alert_cooldown_s:
                        self._failure_alert_state[sensor_name] = (fails, now)
                        actions.append({
                            "type": "notify",
                            "target": "admin",
                            "reason": f"{sensor_name} has {fails} recent failures",
                            "source_sensor": sensor_name,
                            "category": reading.get("category") or "failure_trend",
                            "confidence": 0.65,
                            "reading": reading,
                        })
                elif fails < 2:
                    self._failure_alert_state.pop(sensor_name, None)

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
            "disk_pressure": "notify",
            # Real sensor names -> direct action
            "service_health": "notify",
            "wiring_health": "restart_bridge",
            "resource_pressure": "release_memory",
            "query_load": "notify",
            "circuit_open": "restart",
            "database_health": "notify",
            "predictor_health": "notify",
            "module_discovery": "notify",
            "growth_engine": "notify",
            "experiment_actuator": "notify",
        }
        return mapping.get(effect)

    def record(self, action: dict, success: bool, outcome: Optional[str] = None):
        """Record a 3-outcome preemption result: VERIFIED_OK / EXECUTED_FAIL / BRAKE_BLOCKED."""
        if outcome is None:
            outcome = "VERIFIED_OK" if success else "EXECUTED_FAIL"
        self._preempt_history.append({
            "ts": time.time(),
            "action": action,
            "success": bool(success) if outcome != "BRAKE_BLOCKED" else None,
            "outcome": outcome,
        })
        logger.info(f"Pre-empt record: {action['type']} on {action['target']} = {outcome}")

    def stats(self) -> dict:
        total = len(self._preempt_history)
        executed = [h for h in self._preempt_history if h.get("outcome", "VERIFIED_OK" if h.get("success") else "EXECUTED_FAIL") != "BRAKE_BLOCKED"]
        blocked = total - len(executed)
        ok = sum(1 for h in executed if h["success"])
        return {
            "total": total,
            "executed": len(executed),
            "blocked": blocked,
            "success_rate": (ok / len(executed)) if executed else 0.0,
        }


# Compatibility alias for importers that want a distinct new predictor.
CausalPredictivePreemption = PredictivePreemption
