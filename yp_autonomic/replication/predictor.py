
"""Predictor — anticipatory monitoring and pre-warming.

Predicts resource pressure and query degradation before they happen.
Adapted from crystal_core anticipatory loop.
"""
import time
import math
from collections import deque
from pathlib import Path

class Predictor:
    """Predicts future system state from recent trends."""

    def __init__(self, yp_root: str | None = None):
        self.yp_root = Path(yp_root) if yp_root else Path.home() / "yellow_phoenix"
        self._latency_history = deque(maxlen=60)
        self._r1_history = deque(maxlen=60)
        self._thermal_history = deque(maxlen=30)
        self._cycle = 0

    def record_metrics(self, latency_ms: float, r1: float, thermal_state: int):
        now = time.time()
        self._latency_history.append((now, latency_ms))
        self._r1_history.append((now, r1))
        self._thermal_history.append((now, thermal_state))
        self._cycle += 1

    def predict_encoder_drift(self) -> tuple[bool, float]:
        """Predict if encoder is degrading based on R@1 trend."""
        if len(self._r1_history) < 10:
            return False, 0.0
        recent = [v for t, v in list(self._r1_history)[-10:]]
        older = [v for t, v in list(self._r1_history)[:10]]
        recent_avg = sum(recent) / len(recent)
        older_avg = sum(older) / len(older)
        if older_avg > 0 and recent_avg < older_avg * 0.95:
            confidence = min(1.0, (older_avg - recent_avg) / older_avg)
            return True, confidence
        return False, 0.0

    def predict_thermal_rise(self) -> tuple[bool, float]:
        """Predict if thermal state will rise in next 10 minutes."""
        if len(self._thermal_history) < 6:
            return False, 0.0
        recent = [v for t, v in list(self._thermal_history)[-6:]]
        if all(recent[i] <= recent[i+1] for i in range(len(recent)-1)) and recent[-1] >= 1:
            return True, 0.7
        return False, 0.0

    def predict_morning_spike(self) -> bool:
        """Check if current time is pre-spike window."""
        now = time.localtime()
        if now.tm_hour == 8 and now.tm_min >= 50:
            return True
        return False

    def suggest_prewarm(self) -> dict[str, Any]:
        """Return pre-warm suggestion if morning spike predicted."""
        if self.predict_morning_spike():
            return {"action": "prewarm_beacon", "reason": "Morning query spike window", "confidence": 0.8}
        return {}

    def suggest_throttle(self) -> dict[str, Any]:
        """Suggest thermal throttling if rise predicted."""
        rising, conf = self.predict_thermal_rise()
        if rising:
            return {"action": "thermal_throttle", "reason": "Thermal state rising", "confidence": conf}
        return {}

    def suggest_retrain(self) -> dict[str, Any]:
        """Suggest encoder retraining if drift predicted."""
        drift, conf = self.predict_encoder_drift()
        if drift and conf > 0.5:
            return {"action": "retrain_encoder", "reason": "R@1 degrading", "confidence": conf}
        return {}
